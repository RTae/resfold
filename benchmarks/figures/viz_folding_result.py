#!/usr/bin/env python3
"""Visualize a ResFold structure prediction: 2x2 overview figure (PNG + PDF) and interactive 3D HTML viewer.

Reads either a ``resfold run`` output folder (``--run-dir``) or any standalone mmCIF structure (``--cif``),
renders ``fig-fold-overview.png`` / header-free ``fig-fold-overview.pdf`` in ``figures4papers`` style, and writes
a self-contained ``structure_3d.html`` (with 3Dmol.js ribbon support online plus a built-in zero-dependency 3D Cα
canvas fallback offline).
"""

from __future__ import annotations

import argparse
import html
import itertools
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import figstyle as fs  # noqa: E402
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

from benchmarks.accuracy import score_structures  # noqa: E402

# Standard AlphaFold pLDDT color ramp.
PLDDT_BANDS = (
    ("Very high (>= 90)", 90.0, "#0053D6"),
    ("Confident (70-90)", 70.0, "#65CBF3"),
    ("Low (50-70)", 50.0, "#FFDB13"),
    ("Very low (< 50)", -1.0, "#FF7D45"),
)
CHAIN_PALETTE = (
    fs.PALETTE["blue_main"],
    fs.PALETTE["green_4"],
    fs.PALETTE["red_strong"],
    fs.PALETTE["teal"],
    fs.PALETTE["violet"],
    fs.PALETTE["orange"],
    fs.PALETTE["blue_secondary"],
    fs.PALETTE["brown"],
)


def _plddt_color(val: float) -> str:
    for _label, thresh, hex_col in PLDDT_BANDS:
        if val >= thresh:
            return hex_col
    return PLDDT_BANDS[-1][2]


def parse_ca_from_cif(cif_path: Path) -> dict[str, Any]:
    """Parse polymer representative atoms (Cα / C4' / P / fallback), chains, residue IDs, and pLDDT from mmCIF."""
    text = score_structures.read_text(cif_path)
    columns, rows = score_structures.atom_site(text)
    col_idx = {c: k for k, c in enumerate(columns)}

    def _pick(rec: Sequence[str], *names: str, default: str = "") -> str:
        for name in names:
            if name in col_idx:
                val = rec[col_idx[name]]
                if val not in (".", "?", ""):
                    return val
        return default

    atom_prio = {"CA": 0, "C4'": 1, "P": 2}
    res_order: list[tuple[str, str, str]] = []
    res_best: dict[tuple[str, str, str], tuple[int, int, float, float, float, float]] = {}
    per_chain_seq_counter: dict[str, int] = {}
    first_model: str | None = None

    for rec in rows:
        grp = _pick(rec, "group_PDB", default="ATOM")
        comp = _pick(rec, "label_comp_id", "auth_comp_id", default="UNK")
        if grp != "ATOM" and not (grp == "HETATM" and comp == "MSE"):
            continue
        model_num = _pick(rec, "pdbx_PDB_model_num", default="1")
        if first_model is None:
            first_model = model_num
        elif model_num != first_model:
            continue

        atom_id = _pick(rec, "label_atom_id", "auth_atom_id")
        chain = _pick(rec, "auth_asym_id", "label_asym_id", default="A")
        seq_raw = _pick(rec, "auth_seq_id", "label_seq_id", default="")
        if not seq_raw:
            seq_raw = f"COMP:{comp}"
        ins_code = _pick(rec, "pdbx_PDB_ins_code", default="")
        res_key = (chain, seq_raw, ins_code)

        x = float(rec[col_idx["Cartn_x"]])
        y = float(rec[col_idx["Cartn_y"]])
        z = float(rec[col_idx["Cartn_z"]])
        b_raw = _pick(rec, "B_iso_or_equiv", default="50.0")
        bfac = float(b_raw)

        prio = atom_prio.get(atom_id, 3)
        if res_key not in res_best:
            res_order.append(res_key)
            m = re.match(r"-?\d+", seq_raw)
            if m:
                res_num = int(m.group())
            else:
                res_num = per_chain_seq_counter.get(chain, 0) + 1
            per_chain_seq_counter[chain] = per_chain_seq_counter.get(chain, 0) + 1
            res_best[res_key] = (prio, res_num, x, y, z, bfac)
        elif prio < res_best[res_key][0]:
            _old_prio, old_num, _ox, _oy, _oz, _ob = res_best[res_key]
            res_best[res_key] = (prio, old_num, x, y, z, bfac)

    if not res_order:
        raise ValueError(f"no ATOM records parsed from mmCIF file {cif_path}")

    ca_coords = np.array([[res_best[k][2], res_best[k][3], res_best[k][4]] for k in res_order], dtype=np.float32)
    ca_plddt = np.array([res_best[k][5] for k in res_order], dtype=np.float32)
    # Normalize 0..1 pLDDT inputs (e.g. Boltz native files) cleanly into 0..100.
    cif_plddt_scale = 100.0 if (ca_plddt.size > 0 and float(ca_plddt.max()) <= 1.0 + 1e-4) else 1.0
    if cif_plddt_scale != 1.0:
        ca_plddt = ca_plddt * cif_plddt_scale
    ca_chains = np.array([k[0] for k in res_order], dtype=str)
    ca_res_idx = np.array([res_best[k][1] for k in res_order], dtype=np.int32)
    breaks = np.array([k for k in range(1, len(ca_chains)) if ca_chains[k] != ca_chains[k - 1]], dtype=np.int32)

    n_res = int(ca_coords.shape[0])
    dist_stride = max(1, int(math.ceil(n_res / 512.0))) if n_res > 512 else 1
    if dist_stride > 1:
        m_d = n_res // dist_stride
        sub = ca_coords[: m_d * dist_stride].reshape(m_d, dist_stride, 3).mean(axis=1) if m_d > 0 else ca_coords[:1]
    else:
        sub = ca_coords
    diff = sub[:, None, :] - sub[None, :, :]
    dist_map = np.sqrt((diff * diff).sum(axis=-1)).astype(np.float32)

    return {
        "ca_coords": ca_coords,
        "ca_plddt": ca_plddt,
        "ca_chains": ca_chains,
        "ca_res_idx": ca_res_idx,
        "chain_breaks": breaks,
        "cif_plddt_scale": cif_plddt_scale,
        "has_pae": False,
        "pae_map": np.zeros((0, 0), dtype=np.float32),
        "pae_stride": 1,
        "dist_map": dist_map,
        "dist_stride": dist_stride,
    }


def _load_bundle(*, run_dir: Path | None, cif_path: Path | None) -> tuple[dict[str, Any], dict[str, Any], Path]:
    if run_dir is not None:
        if not run_dir.is_dir():
            raise FileNotFoundError(f"--run-dir does not exist: {run_dir}")
        summary_path = run_dir / "run_summary.json"
        summary: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
        top_cif = cif_path or (Path(summary["top_cif"]) if summary.get("top_cif") else (run_dir / "top_model.cif"))
        if not top_cif.is_file():
            cands = sorted(run_dir.glob("**/*_model.cif"))
            if not cands:
                raise FileNotFoundError(f"no model mmCIF found under {run_dir}")
            top_cif = cands[0]
        npz_path = Path(summary["viz_data_npz"]) if summary.get("viz_data_npz") else (run_dir / "viz_data.npz")
        if npz_path.is_file():
            with np.load(npz_path, allow_pickle=False) as d:
                bundle = {
                    "ca_coords": np.asarray(d["ca_coords"], dtype=np.float32),
                    "ca_plddt": np.asarray(d["ca_plddt"], dtype=np.float32),
                    "ca_chains": np.asarray(d["ca_chains"], dtype=str),
                    "ca_res_idx": np.asarray(d["ca_res_idx"], dtype=np.int32),
                    "chain_breaks": np.asarray(d["chain_breaks"], dtype=np.int32),
                    "has_pae": bool(int(d["has_pae"][0])) if "has_pae" in d else False,
                    "pae_map": np.asarray(d["pae_map"], dtype=np.float32) if "pae_map" in d else np.zeros((0, 0), dtype=np.float32),
                    "pae_stride": int(d["pae_stride"][0]) if "pae_stride" in d else 1,
                    "dist_map": np.asarray(d["dist_map"], dtype=np.float32),
                    "dist_stride": int(d["dist_stride"][0]) if "dist_stride" in d else 1,
                }
        else:
            bundle = parse_ca_from_cif(top_cif)
        return summary, bundle, top_cif

    assert cif_path is not None
    if not cif_path.is_file():
        raise FileNotFoundError(f"--cif file does not exist: {cif_path}")
    bundle = parse_ca_from_cif(cif_path)
    summary = {
        "target": cif_path.stem.removesuffix("_model"),
        "model": "structure",
        "arm": "",
        "tokens": int(bundle["ca_coords"].shape[0]),
        "residues": int(bundle["ca_coords"].shape[0]),
        "chains": list(dict.fromkeys(bundle["ca_chains"].tolist())),
        "confidence": {
            "mean_plddt": round(float(bundle["ca_plddt"].mean()), 3) if bundle["ca_plddt"].size else 0.0,
            "pct_plddt_ge_70": round(float((bundle["ca_plddt"] >= 70.0).mean() * 100.0), 2) if bundle["ca_plddt"].size else 0.0,
            "pct_plddt_ge_90": round(float((bundle["ca_plddt"] >= 90.0).mean() * 100.0), 2) if bundle["ca_plddt"].size else 0.0,
        },
    }
    return summary, bundle, cif_path


# ------------------------------------------------------------------ 3D PCA & Kabsch Reference Alignment


def _pca_basis(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(center [3], axes [3, 3])`` with deterministic signs ordering PC1, PC2, PC3."""
    if coords.shape[0] < 3:
        return coords.mean(axis=0), np.eye(3, dtype=np.float32)
    center = coords.mean(axis=0)
    centered = coords - center
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    for k in range(3):
        idx = int(np.argmax(np.abs(vt[k])))
        if vt[k, idx] < 0:
            vt[k] *= -1.0
    if np.linalg.det(vt) < 0:
        vt[2] *= -1.0
    return center.astype(np.float32), vt.T.astype(np.float32)


def _kabsch(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find proper rotation ``R`` and translation ``t`` minimizing ``sum ||mobile @ R + t - target||^2``."""
    mob = np.asarray(mobile, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    mu_m = mob.mean(axis=0)
    mu_t = tgt.mean(axis=0)
    x = mob - mu_m
    y = tgt - mu_t
    cov = x.T @ y
    u, _, vt = np.linalg.svd(cov)
    d = np.linalg.det(u @ vt)
    s_mat = np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0])
    r = u @ s_mat @ vt
    aligned = (mob - mu_m) @ r + mu_t
    return aligned, r, (mu_t - mu_m @ r)


def _first_model_ca(cif_path: Path) -> dict:
    d_lbl = score_structures.polymer_ca(cif_path, "label")
    d_aut = score_structures.polymer_ca(cif_path, "auth")

    def _first(d: dict) -> dict:
        if not d:
            return {}
        m0 = next(iter(d))[0]
        return {k: v for k, v in d.items() if k[0] == m0}

    f_lbl = _first(d_lbl)
    f_aut = _first(d_aut)
    n_lbl = sum(len(v) for v in f_lbl.values())
    n_aut = sum(len(v) for v in f_aut.values())
    return f_aut if n_aut > n_lbl else f_lbl


def _chunked_ca_lddt(pred_dict: dict, ref_dict: dict, chain_map: list[tuple[tuple[str, str], tuple[str, str]]]) -> dict[str, Any]:
    """Chunked exact Cα lDDT matching ``score_structures.lddt`` without allocating ``(N, N, 3)`` arrays."""
    ref_xyz: list[np.ndarray] = []
    pred_xyz: list[np.ndarray] = []
    mismatches = 0
    for pred_key, ref_key in chain_map:
        pred_res = score_structures.resolve(pred_dict, *pred_key) if pred_key else {}
        ref_res = score_structures.resolve(ref_dict, *ref_key) if ref_key else {}
        for ref_num, pred_num in score_structures.matched_numbers(pred_res, ref_res, "align"):
            name, xyz, _ = ref_res[ref_num]
            ref_xyz.append(xyz)
            if pred_num in pred_res:
                pred_xyz.append(pred_res[pred_num][1])
                mismatches += pred_res[pred_num][0] != name
            else:
                pred_xyz.append(np.full(3, np.nan))
    ref_arr = np.asarray(ref_xyz, dtype=np.float64)
    pred_arr = np.asarray(pred_xyz, dtype=np.float64)
    n = len(ref_arr)
    if n < 2:
        return {"lddt": math.nan, "residues": n, "pairs": 0, "mismatches": mismatches, "matched": 0}
    if n <= 3000:
        d_ref = np.linalg.norm(ref_arr[:, None] - ref_arr[None], axis=-1)
        d_pred = np.linalg.norm(pred_arr[:, None] - pred_arr[None], axis=-1)
        considered = (d_ref < score_structures.LDDT_RADIUS) & ~np.eye(n, dtype=bool)
        error = np.abs(d_pred - d_ref)[considered]
        total = int(considered.sum())
        score = float(np.mean([(error < t).sum() / total for t in score_structures.LDDT_THRESHOLDS])) if total else math.nan
    else:
        counts = [0] * len(score_structures.LDDT_THRESHOLDS)
        total = 0
        chunk = 256
        for r0 in range(0, n, chunk):
            r1 = min(n, r0 + chunk)
            d_ref = np.linalg.norm(ref_arr[r0:r1, None, :] - ref_arr[None, :, :], axis=-1)
            d_pred = np.linalg.norm(pred_arr[r0:r1, None, :] - pred_arr[None, :, :], axis=-1)
            mask = d_ref < score_structures.LDDT_RADIUS
            rows_idx = np.arange(r0, r1)[:, None]
            cols_idx = np.arange(n)[None, :]
            mask &= rows_idx != cols_idx
            total += int(mask.sum())
            err = np.abs(d_pred - d_ref)[mask]
            for ti, thr in enumerate(score_structures.LDDT_THRESHOLDS):
                counts[ti] += int((err < thr).sum())
        score = float(np.mean([c / total for c in counts])) if total else math.nan
    matched = int(np.isfinite(pred_arr).all(axis=1).sum())
    return {"lddt": score, "residues": n, "pairs": total, "mismatches": mismatches, "matched": matched}


def _align_reference(pred_cif: Path, ref_cif: Path, pred_ca_all: np.ndarray) -> dict[str, Any] | None:
    """Compute sequence- and symmetry-aware Cα Kabsch superposition, Cα RMSD, and Cα lDDT against mmCIF."""
    pred_dict = _first_model_ca(pred_cif)
    ref_dict = _first_model_ca(ref_cif)
    if not pred_dict or not ref_dict:
        return None

    def _seq_sig(res_dict: dict, ord_keys: Sequence[Any]) -> tuple[str, ...]:
        return tuple(res_dict[n][0] for n in ord_keys)

    p_ord = {k: score_structures.ordered(v) for k, v in pred_dict.items()}
    r_ord = {k: score_structures.ordered(v) for k, v in ref_dict.items()}
    p_sigs = {k: _seq_sig(v, p_ord[k]) for k, v in pred_dict.items()}
    r_sigs = {k: _seq_sig(v, r_ord[k]) for k, v in ref_dict.items()}
    id_cache: dict[tuple[tuple[str, ...], tuple[str, ...]], float] = {}
    idx_pairs_cache: dict[tuple[tuple[str, ...], tuple[str, ...]], list[tuple[int, int]]] = {}

    def _get_identity(pk: tuple[str, str], rk: tuple[str, str]) -> float:
        sp, sr = p_sigs[pk], r_sigs[rk]
        ck = (sp, sr)
        if ck not in id_cache:
            p_res = score_structures.resolve(pred_dict, *pk)
            r_res = score_structures.resolve(ref_dict, *rk)
            pairs = score_structures.align_numbers(p_res, r_res)
            p_pos = {n: i for i, n in enumerate(p_ord[pk])}
            r_pos = {n: i for i, n in enumerate(r_ord[rk])}
            same = sum(p_res[p_num][0] == r_res[r_num][0] for r_num, p_num in pairs)
            id_cache[ck] = same / max(len(r_res), 1)
            idx_pairs_cache[ck] = [(p_pos[p_num], r_pos[r_num]) for r_num, p_num in pairs]
        return id_cache[ck]

    def _matched_coords(pk: tuple[str, str], rk: tuple[str, str]) -> list[tuple[np.ndarray, np.ndarray]]:
        _get_identity(pk, rk)
        p_res = pred_dict[pk]
        r_res = ref_dict[rk]
        po = p_ord[pk]
        ro = r_ord[rk]
        return [(p_res[po[ip]][1], r_res[ro[ir]][1]) for ip, ir in idx_pairs_cache[(p_sigs[pk], r_sigs[rk])]]

    # Rank candidate (pred_chain, ref_chain) pairs by sequence identity (and matching chain label on ties).
    candidates: list[tuple[float, int, tuple[str, str], tuple[str, str]]] = []
    for pk in sorted(pred_dict):
        for rk in sorted(ref_dict):
            ident = _get_identity(pk, rk)
            if ident >= 0.5:
                candidates.append((ident, 1 if pk[1] == rk[1] else 0, pk, rk))
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)

    chain_map: list[tuple[tuple[str, str], tuple[str, str]]] = []
    used_p: set[tuple[str, str]] = set()
    used_r: set[tuple[str, str]] = set()
    for _ident, _same_id, pk, rk in candidates:
        if pk not in used_p and rk not in used_r:
            used_p.add(pk)
            used_r.add(rk)
            chain_map.append((pk, rk))

    if not chain_map:
        return None

    # Refine homomer symmetry permutations (up to 120 total combinations) to minimize full Kabsch RMSD.
    sig_groups: dict[tuple[str, ...], list[int]] = {}
    for idx_m, (pk, _rk) in enumerate(chain_map):
        sig_groups.setdefault(p_sigs[pk], []).append(idx_m)

    equiv_groups = [idxs for idxs in sig_groups.values() if len(idxs) > 1]
    if equiv_groups:
        total_perms = 1
        for g in equiv_groups:
            total_perms *= math.factorial(len(g))
            if total_perms > score_structures.MAX_ASSIGNMENTS:
                break
        if total_perms <= score_structures.MAX_ASSIGNMENTS:
            best_map = list(chain_map)
            best_rmsd = float("inf")
            group_perms = [list(itertools.permutations([chain_map[i][1] for i in g])) for g in equiv_groups]
            for combo in itertools.product(*group_perms):
                trial = list(chain_map)
                valid_combo = True
                for g, r_perm in zip(equiv_groups, combo, strict=True):
                    for slot, rk_new in zip(g, r_perm, strict=True):
                        pk_slot = chain_map[slot][0]
                        if _get_identity(pk_slot, rk_new) < 0.5:
                            valid_combo = False
                            break
                        trial[slot] = (pk_slot, rk_new)
                    if not valid_combo:
                        break
                if not valid_combo:
                    continue
                t_pred: list[np.ndarray] = []
                t_ref: list[np.ndarray] = []
                for pk_s, rk_s in trial:
                    for p_pt, r_pt in _matched_coords(pk_s, rk_s):
                        t_pred.append(p_pt)
                        t_ref.append(r_pt)
                if len(t_pred) < 3:
                    continue
                pa = np.asarray(t_pred, dtype=np.float64)
                ra = np.asarray(t_ref, dtype=np.float64)
                aligned, _, _ = _kabsch(pa, ra)
                rmsd_val = float(np.sqrt(np.mean(np.sum((aligned - ra) ** 2, axis=1))))
                if rmsd_val < best_rmsd:
                    best_rmsd = rmsd_val
                    best_map = trial
            chain_map = best_map

    pred_pts: list[np.ndarray] = []
    ref_pts: list[np.ndarray] = []
    for (pm, pc), (rm, rc) in chain_map:
        for p_pt, r_pt in _matched_coords((pm, pc), (rm, rc)):
            pred_pts.append(p_pt)
            ref_pts.append(r_pt)

    if len(pred_pts) < 3:
        return None
    p_arr = np.asarray(pred_pts, dtype=np.float64)
    r_arr = np.asarray(ref_pts, dtype=np.float64)
    p_aligned_matched, rot, shift = _kabsch(p_arr, r_arr)
    ca_rmsd = float(np.sqrt(np.mean(np.sum((p_aligned_matched - r_arr) ** 2, axis=1))))

    lddt_res = _chunked_ca_lddt(pred_dict, ref_dict, chain_map)

    ref_coords_list: list[np.ndarray] = []
    ref_chains_list: list[str] = []
    for (_m_id, ch_id) in sorted(ref_dict):
        residues = ref_dict[(_m_id, ch_id)]
        for rnum in score_structures.ordered(residues):
            ref_coords_list.append(residues[rnum][1])
            ref_chains_list.append(str(ch_id))

    return {
        "pred_aligned": (pred_ca_all.astype(np.float64) @ rot + shift).astype(np.float32),
        "ref_coords": np.asarray(ref_coords_list, dtype=np.float32),
        "ref_chains": np.asarray(ref_chains_list, dtype=str),
        "ca_rmsd": round(ca_rmsd, 3),
        "ca_lddt": round(float(lddt_res["lddt"]), 4),
        "matched_residues": int(lddt_res["matched"]),
    }


# ------------------------------------------------------------------ Figure Drawing


def _draw_depth_backbone(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    depth: np.ndarray,
    chains: Sequence[str],
    colors: Sequence[Any],
    *,
    linewidth: float = 2.6,
    alpha: float = 0.96,
    zorder: int = 3,
    max_step_dist: float = 6.0,
) -> None:
    """Draw Cα backbone segments back-to-front, breaking across chains, NaNs, and missing loops (> 6 A)."""
    segs = []
    seg_cols = []
    seg_depths = []
    max_d2 = max_step_dist * max_step_dist
    n = len(x)
    for idx in range(n - 1):
        if chains[idx] != chains[idx + 1]:
            continue
        dx = float(x[idx + 1]) - float(x[idx])
        dy = float(y[idx + 1]) - float(y[idx])
        dz = float(depth[idx + 1]) - float(depth[idx])
        d2 = dx * dx + dy * dy + dz * dz
        if not math.isfinite(d2) or d2 > max_d2:
            continue
        segs.append([(x[idx], y[idx]), (x[idx + 1], y[idx + 1])])
        seg_cols.append(colors[idx])
        seg_depths.append(0.5 * (float(depth[idx]) + float(depth[idx + 1])))
    if segs:
        order = np.argsort(seg_depths)
        ordered_segs = [segs[k] for k in order]
        ordered_cols = [seg_cols[k] for k in order]
        lc = LineCollection(
            ordered_segs,
            colors=ordered_cols,
            linewidths=linewidth,
            capstyle="round",
            joinstyle="round",
            alpha=alpha,
            zorder=zorder,
        )
        ax.add_collection(lc)
    else:
        finite = np.isfinite(x) & np.isfinite(y)
        if np.any(finite):
            cols_fin = [colors[k] for k in np.flatnonzero(finite)]
            ax.scatter(x[finite], y[finite], c=cols_fin, s=35, zorder=zorder)


def _format_3d_axes(
    ax,
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    *,
    top_pad_frac: float = 0.34,
    target_aspect: float = 1.60,
) -> None:
    """Set equal-aspect limits matching a fixed subplot box ratio so Panels 1 & 2 align with zero clipping."""
    fin = np.isfinite(x_vals) & np.isfinite(y_vals)
    if np.any(fin):
        xmin, xmax = float(np.min(x_vals[fin])), float(np.max(x_vals[fin]))
        ymin, ymax = float(np.min(y_vals[fin])), float(np.max(y_vals[fin]))
    else:
        xmin, xmax, ymin, ymax = -2.0, 2.0, -2.0, 2.0
    dx_raw = max(4.0, xmax - xmin)
    dy_raw = max(4.0, ymax - ymin)
    x0 = xmin - 0.08 * dx_raw
    x1 = xmax + 0.08 * dx_raw
    y0 = ymin - 0.10 * dy_raw
    y1 = ymax + top_pad_frac * dy_raw

    cur_x = x1 - x0
    cur_y = y1 - y0
    if cur_x / cur_y < target_aspect:
        need_x = cur_y * target_aspect
        cx = 0.5 * (x0 + x1)
        x0, x1 = cx - 0.5 * need_x, cx + 0.5 * need_x
    else:
        need_y = cur_x / target_aspect
        extra_y = need_y - cur_y
        # Put 80% of added height above the structure so legends stay well clear of atoms.
        y0 -= 0.20 * extra_y
        y1 += 0.80 * extra_y

    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_box_aspect(1.0 / target_aspect)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(False)


def _render_overview_figure(
    *,
    summary: Mapping[str, Any],
    bundle: Mapping[str, Any],
    ref_info: Mapping[str, Any] | None,
    title_override: str | None,
    out_dir: Path,
) -> list[Path]:
    fs.apply()
    ca_coords = bundle["ca_coords"]
    ca_plddt = bundle["ca_plddt"]
    ca_chains = bundle["ca_chains"].tolist()
    chain_breaks = bundle["chain_breaks"].tolist()
    unique_chains = list(dict.fromkeys(ca_chains))
    n_res = int(ca_coords.shape[0])

    fig, ((ax_3d, ax_orth), (ax_plddt, ax_pae)) = plt.subplots(2, 2, figsize=(14.4, 10.8))

    # --- Panel 1: 3D PCA projection colored by AlphaFold pLDDT bands ---
    center, basis = _pca_basis(ca_coords)
    proj = (ca_coords - center) @ basis
    plddt_cols = [_plddt_color(float(v)) for v in ca_plddt]
    lw_3d = 2.6 if n_res <= 1200 else (1.8 if n_res <= 6000 else 1.1)
    _draw_depth_backbone(ax_3d, proj[:, 0], proj[:, 1], proj[:, 2], ca_chains, plddt_cols, linewidth=lw_3d)
    _format_3d_axes(ax_3d, proj[:, 0], proj[:, 1], top_pad_frac=0.34)
    ax_3d.legend(
        handles=[
            Line2D([0], [0], color=hex_c, linewidth=3.4, label=lbl)
            for lbl, _thr, hex_c in PLDDT_BANDS
        ],
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=10.5,
        columnspacing=1.2,
        handlelength=1.6,
    )
    ax_3d.set_title("Predicted structure (colored by pLDDT)", pad=8)

    # --- Panel 2: Reference overlay OR Orthogonal chain/spectrum projection ---
    if ref_info is not None:
        r_coords = ref_info["ref_coords"]
        p_aligned = ref_info["pred_aligned"]
        rc, rbasis = _pca_basis(r_coords)
        r_proj = (r_coords - rc) @ rbasis
        p_proj = (p_aligned - rc) @ rbasis
        _draw_depth_backbone(
            ax_orth,
            r_proj[:, 0],
            r_proj[:, 1],
            r_proj[:, 2],
            ref_info["ref_chains"].tolist(),
            [fs.PALETTE["gray"]] * len(r_proj),
            linewidth=lw_3d,
            alpha=0.75,
            zorder=2,
        )
        _draw_depth_backbone(
            ax_orth,
            p_proj[:, 0],
            p_proj[:, 1],
            p_proj[:, 2],
            ca_chains,
            [fs.PALETTE["blue_main"]] * len(p_proj),
            linewidth=max(1.0, lw_3d * 0.85),
            alpha=0.95,
            zorder=4,
        )
        all_x = np.concatenate([r_proj[:, 0], p_proj[:, 0]])
        all_y = np.concatenate([r_proj[:, 1], p_proj[:, 1]])
        _format_3d_axes(ax_orth, all_x, all_y, top_pad_frac=0.28)
        ax_orth.legend(
            handles=[
                Line2D([0], [0], color=fs.PALETTE["blue_main"], lw=3.0, label="ResFold prediction"),
                Line2D([0], [0], color=fs.PALETTE["gray"], lw=3.0, alpha=0.8, label="Experimental reference"),
            ],
            loc="upper center",
            ncol=2,
            frameon=False,
            fontsize=10.5,
        )
        ax_orth.set_title(
            f"Superposed onto reference (Cα RMSD = {ref_info['ca_rmsd']:.2f} Å, lDDT = {ref_info['ca_lddt']:.3f})",
            pad=8,
        )
    elif len(unique_chains) > 1:
        chain_col_map = {c: CHAIN_PALETTE[idx % len(CHAIN_PALETTE)] for idx, c in enumerate(unique_chains)}
        cols_by_chain = [chain_col_map[c] for c in ca_chains]
        _draw_depth_backbone(ax_orth, proj[:, 0], proj[:, 2], -proj[:, 1], ca_chains, cols_by_chain, linewidth=lw_3d)
        _format_3d_axes(ax_orth, proj[:, 0], proj[:, 2], top_pad_frac=0.28)
        shown = unique_chains[:6]
        handles = [Line2D([0], [0], color=chain_col_map[c], lw=3.2, label=f"Chain {c}") for c in shown]
        if len(unique_chains) > 6:
            handles.append(Line2D([0], [0], color="none", label=f"+{len(unique_chains) - 6} chains"))
        ax_orth.legend(handles=handles, loc="upper center", ncol=min(3, len(handles)), frameon=False, fontsize=10.5)
        ax_orth.set_title("Orthogonal view (by chain)", pad=8)
    else:
        cmap_seq = matplotlib.colormaps["viridis"]
        denom = max(1, n_res - 1)
        seq_cols = [cmap_seq(idx / denom) for idx in range(n_res)]
        _draw_depth_backbone(ax_orth, proj[:, 0], proj[:, 2], -proj[:, 1], ca_chains, seq_cols, linewidth=lw_3d)
        _format_3d_axes(ax_orth, proj[:, 0], proj[:, 2], top_pad_frac=0.26)
        ax_orth.text(
            0.04,
            0.96,
            "N-term (purple) -> C-term (yellow)",
            transform=ax_orth.transAxes,
            va="top",
            fontsize=10.5,
            color=fs.MUTED,
        )
        ax_orth.set_title("Orthogonal view (N to C spectrum)", pad=8)

    # --- Panel 3: Per-residue pLDDT confidence ---
    x_res = np.arange(1, n_res + 1, dtype=np.int32)
    fs.light_grid(ax_plddt, "y")
    thresh_trans = blended_transform_factory(ax_plddt.transAxes, ax_plddt.transData)
    for thresh, tlabel in ((90.0, "90"), (70.0, "70"), (50.0, "")):
        ax_plddt.axhline(thresh, color=fs.PALETTE["gray"], linestyle=":", linewidth=1.1, alpha=0.65)
        if tlabel:
            ax_plddt.text(1.015, thresh, tlabel, transform=thresh_trans, va="center", ha="left", fontsize=9.5, color=fs.MUTED)
    lw_line = 2.0 if n_res <= 800 else (1.3 if n_res <= 5000 else 0.9)
    ax_plddt.plot(x_res, ca_plddt, color=fs.PALETTE["blue_main"], linewidth=lw_line, zorder=4)

    # Compute contiguous chain runs directly from ca_chains so non-contiguous IDs never shift labels.
    chain_runs: list[tuple[str, int, int]] = []
    if ca_chains:
        run_start = 0
        for i in range(1, n_res):
            if ca_chains[i] != ca_chains[i - 1]:
                chain_runs.append((ca_chains[run_start], run_start, i))
                run_start = i
        chain_runs.append((ca_chains[run_start], run_start, n_res))

    for brk in chain_breaks:
        ax_plddt.axvline(brk + 0.5, color=fs.PALETTE["dark"], linestyle="--", linewidth=1.0, alpha=0.55)
    if len(chain_runs) > 1:
        for ch, r_start, r_end in chain_runs:
            frac = (r_end - r_start) / max(1, n_res)
            if frac < 0.08:
                continue
            mid = 0.5 * (r_start + r_end) + 0.5
            lbl = f"Chain {ch}" if frac >= 0.14 else ch
            ax_plddt.text(mid, 102.0, lbl, ha="center", va="bottom", fontsize=10.0, color=fs.PALETTE["dark"])

    mean_plddt = float(ca_plddt.mean()) if n_res else 0.0
    pad_x = max(0.6, 0.02 * max(1, n_res))
    ax_plddt.set_xlim(1.0 - pad_x, max(2.0, float(n_res)) + pad_x)
    ax_plddt.set_ylim(0.0, 111.0)
    ax_plddt.set_yticks([0, 25, 50, 70, 90, 100])
    ax_plddt.set_xlabel("Residue index")
    ax_plddt.set_ylabel("pLDDT")
    ax_plddt.set_title(f"Per-residue confidence (mean pLDDT = {mean_plddt:.1f})", pad=8)

    # --- Panel 4: PAE or C-alpha distance map ---
    has_pae = bool(bundle["has_pae"]) and bundle["pae_map"].size > 0
    if has_pae:
        mat = bundle["pae_map"]
        stride = int(bundle["pae_stride"])
        cmap_name, vmin, vmax = "Greens_r", 0.0, 31.75
        cbar_label = "Expected position error (Å)"
        panel4_title = "Predicted aligned error (PAE)"
        x_label_p4, y_label_p4 = "Scored residue", "Aligned residue"
        brk_color = fs.PALETTE["dark"]
    else:
        mat = bundle["dist_map"]
        stride = int(bundle["dist_stride"])
        cmap_name, vmin, vmax = "Blues_r", 0.0, 30.0
        cbar_label = "Cα distance (Å)"
        panel4_title = "Cα contact / distance map"
        x_label_p4, y_label_p4 = "Residue index", "Residue index"
        brk_color = fs.PALETTE["dark"]

    m_size = int(mat.shape[0])
    hi_edge = float(max(1, m_size * max(1, stride))) + 0.5
    im = ax_pae.imshow(
        mat,
        cmap=cmap_name,
        vmin=vmin,
        vmax=vmax,
        origin="upper",
        aspect="equal",
        interpolation="nearest",
        extent=[0.5, hi_edge, hi_edge, 0.5],
    )
    for brk in chain_breaks:
        brk_pos = float(brk) + 0.5
        if 0.5 < brk_pos < hi_edge:
            ax_pae.axhline(brk_pos, color=brk_color, linestyle="--", linewidth=1.0, alpha=0.75)
            ax_pae.axvline(brk_pos, color=brk_color, linestyle="--", linewidth=1.0, alpha=0.75)
    spine_w = float(plt.rcParams.get("axes.linewidth", 2.5))
    for sp in ("left", "bottom"):
        ax_pae.spines[sp].set_visible(True)
        ax_pae.spines[sp].set_linewidth(spine_w)
    for sp in ("top", "right"):
        ax_pae.spines[sp].set_visible(False)

    n_covered = max(1, m_size * max(1, stride))
    ticks = np.unique(np.linspace(1, n_covered, num=min(5, max(1, n_covered)), dtype=int))
    ax_pae.set_xticks(ticks)
    ax_pae.set_yticks(ticks)
    ax_pae.set_xlabel(x_label_p4)
    ax_pae.set_ylabel(y_label_p4)
    ax_pae.set_title(panel4_title, pad=8)
    cbar = fig.colorbar(im, ax=ax_pae, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label, fontsize=11.5)
    cbar.ax.tick_params(labelsize=10.5)

    # --- Header & Footnote ---
    target = str(summary.get("target") or "structure")
    model_str = str(summary.get("model") or "")
    arm_str = str(summary.get("arm") or "")
    gpu_str = str(summary.get("gpu_name") or "")
    wl = summary.get("workload") or {}
    conf = summary.get("confidence") or {}

    more_parts: list[str] = [f"{n_res} residues ({len(unique_chains)} {'chain' if len(unique_chains) == 1 else 'chains'})"]
    if model_str and model_str != "structure":
        more_parts.insert(0, f"{model_str}/{arm_str}" if arm_str else model_str)
    if conf.get("ptm") is not None:
        more_parts.append(f"pTM={conf['ptm']:.3f}")
    if len(unique_chains) > 1 and conf.get("iptm") is not None:
        more_parts.append(f"ipTM={conf['iptm']:.3f}")

    if wl.get("samples") is not None:
        subtitle = fs.settings(
            gpu_str or "CPU",
            int(wl["samples"]),
            int(wl.get("recycles", 0)) + 1,
            wl.get("steps"),
            *more_parts,
        )
    else:
        head_bits = [gpu_str, *more_parts]
        subtitle = ". ".join(b for b in head_bits if b) + "."
    title_text = title_override or f"ResFold structure prediction: {target}"

    mem_gib = (summary.get("memory") or {}).get("peak_allocated_gib")
    wall_s = summary.get("wall_s")
    foot_note = "Colors on panel 1 follow AlphaFold pLDDT thresholds (>=90, 70-90, 50-70, <50)."
    if wall_s is not None or mem_gib is not None:
        extras = []
        if wall_s is not None:
            extras.append(f"wall={float(wall_s):.2f} s")
        if mem_gib is not None:
            extras.append(f"peak allocated={float(mem_gib):.2f} GiB")
        foot_note = f"{foot_note}  Runtime telemetry: {', '.join(extras)}."

    fs.header(fig, title_text, subtitle, top_inches=0.16)
    fs.footnote(fig, foot_note, bottom_inches=0.07)
    fig.subplots_adjust(left=0.065, right=0.955, top=0.875, bottom=0.105, wspace=0.22, hspace=0.30)
    return fs.save(fig, out_dir, "fig-fold-overview")


# ------------------------------------------------------------------ Self-Contained 3D HTML Viewer


def _write_interactive_html(
    *,
    summary: Mapping[str, Any],
    bundle: Mapping[str, Any],
    cif_path: Path,
    ref_info: Mapping[str, Any] | None,
    out_html: Path,
) -> Path:
    cif_text = cif_path.read_text(encoding="utf-8", errors="replace")
    ca_coords = np.asarray(bundle["ca_coords"], dtype=np.float32)
    fin_mask = np.isfinite(ca_coords).all(axis=1)
    center = ca_coords[fin_mask].mean(axis=0) if np.any(fin_mask) else np.zeros(3, dtype=np.float32)
    centered = ca_coords - center

    def _clean_num(val: float, digits: int = 3, default: float = 0.0) -> float:
        f = float(val)
        return round(f, digits) if math.isfinite(f) else default

    n_chains = len(dict.fromkeys(bundle["ca_chains"].tolist()))
    payload = {
        "coords": [[_clean_num(x), _clean_num(y), _clean_num(z)] for x, y, z in centered.tolist()],
        "plddt": [_clean_num(v, 2, 50.0) for v in bundle["ca_plddt"].tolist()],
        "chains": bundle["ca_chains"].tolist(),
        "resIdx": bundle["ca_res_idx"].tolist(),
        "plddtScale": float(bundle.get("cif_plddt_scale", 1.0)),
    }
    conf = summary.get("confidence") or {}
    plddt_vals = bundle["ca_plddt"]
    fin_plddt = plddt_vals[np.isfinite(plddt_vals)]
    mean_plddt = float(fin_plddt.mean()) if fin_plddt.size else 0.0
    model_lbl = str(summary.get("model") or "mmCIF")
    meta_items = [
        f"Target: <b>{html.escape(str(summary.get('target') or cif_path.stem))}</b>",
        f"Model: <b>{html.escape('mmCIF' if model_lbl == 'structure' else model_lbl)}</b>",
        f"Residues: <b>{int(ca_coords.shape[0])}</b> ({n_chains} {'chain' if n_chains == 1 else 'chains'})",
        f"Mean pLDDT: <b>{mean_plddt:.1f}</b>",
    ]
    if conf.get("ptm") is not None:
        meta_items.append(f"pTM: <b>{conf['ptm']:.3f}</b>")
    if n_chains > 1 and conf.get("iptm") is not None:
        meta_items.append(f"ipTM: <b>{conf['iptm']:.3f}</b>")
    if ref_info is not None:
        meta_items.append(f"Cα RMSD: <b>{ref_info['ca_rmsd']:.2f} Å</b> | Cα lDDT: <b>{ref_info['ca_lddt']:.3f}</b>")

    cif_json = json.dumps(cif_text, allow_nan=False).replace("</", "<\\/")
    payload_json = json.dumps(payload, allow_nan=False).replace("</", "<\\/")
    html_text = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ResFold 3D Viewer - {html.escape(str(summary.get('target') or cif_path.stem))}</title>
  <style>
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #e2e8f0; }}
    .bar {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; padding: 10px 16px; background: #1e293b; border-bottom: 1px solid #334155; font-size: 13px; }}
    .meta {{ display: flex; flex-wrap: wrap; gap: 14px; }}
    .controls {{ display: flex; flex-wrap: wrap; gap: 6px; }}
    button {{ background: #334155; color: #f8fafc; border: 1px solid #475569; border-radius: 5px; padding: 5px 10px; cursor: pointer; font-size: 12px; }}
    button.active {{ background: #0f4d92; border-color: #60a5fa; }}
    #stage {{ position: relative; width: 100vw; height: calc(100vh - 52px); background: #ffffff; }}
    #mol-container, #fallback-canvas {{ position: absolute; inset: 0; width: 100%; height: 100%; }}
    #status-note {{ position: absolute; left: 12px; bottom: 10px; background: rgba(15, 23, 42, 0.78); color: #f8fafc; padding: 4px 10px; border-radius: 4px; font-size: 11px; pointer-events: none; }}
    #tooltip {{ position: absolute; display: none; background: rgba(15, 23, 42, 0.9); color: #f8fafc; padding: 4px 8px; border-radius: 4px; font-size: 12px; pointer-events: none; }}
  </style>
</head>
<body>
  <div class="bar">
    <div class="meta">{' &middot; '.join(meta_items)}</div>
    <div class="controls">
      <button id="btn-plddt" class="active" onclick="setColor('plddt')">Color: pLDDT</button>
      <button id="btn-chain" onclick="setColor('chain')">Color: Chain</button>
      <button id="btn-spec" onclick="setColor('spectrum')">Color: Spectrum</button>
      <button id="btn-cartoon" class="active" onclick="setStyleMode('cartoon')">Cartoon</button>
      <button id="btn-stick" onclick="setStyleMode('stick')">Stick</button>
      <button onclick="resetView()">Reset view</button>
    </div>
  </div>
  <div id="stage">
    <div id="mol-container"></div>
    <canvas id="fallback-canvas"></canvas>
    <div id="status-note">Initializing 3D viewer...</div>
    <div id="tooltip"></div>
  </div>
  <script type="application/json" id="cif-data">{cif_json}</script>
  <script type="application/json" id="ca-data">{payload_json}</script>
  <script>
    const cifText = JSON.parse(document.getElementById("cif-data").textContent);
    const caData = JSON.parse(document.getElementById("ca-data").textContent);
    const chainPal = ["#0F4D92", "#2F9E6E", "#B64342", "#42949E", "#9A4D8E", "#E69F00", "#3775BA", "#7F4F24"];
    const uniqueChains = [...new Set(caData.chains)];
    let colorMode = "plddt";
    let styleMode = "cartoon";
    let viewer3d = null;
    let molBScale = caData.plddtScale || 1.0;

    function plddtHex(b) {{
      if (b >= 90) return "#0053D6";
      if (b >= 70) return "#65CBF3";
      if (b >= 50) return "#FFDB13";
      return "#FF7D45";
    }}

    function apply3DMol() {{
      if (!viewer3d) return;
      viewer3d.setStyle({{}}, {{}});
      let colorSpec = {{ colorfunc: (atom) => plddtHex(atom.b * molBScale) }};
      if (colorMode === "chain") colorSpec = {{ colorscheme: "chain" }};
      else if (colorMode === "spectrum") colorSpec = {{ color: "spectrum" }};
      if (styleMode === "stick") {{
        const atoms = viewer3d.selectedAtoms({{}});
        const hasBonds = atoms.some((a) => Array.isArray(a.bonds) && a.bonds.length > 0);
        viewer3d.setStyle({{}}, hasBonds ? {{ stick: {{ radius: 0.16, ...colorSpec }} }} : {{ sphere: {{ scale: 0.35, ...colorSpec }} }});
      }} else {{
        viewer3d.setStyle({{ hetflag: false }}, {{ cartoon: colorSpec }});
        viewer3d.setStyle({{ hetflag: true }}, {{ stick: {{ radius: 0.16, ...colorSpec }} }});
      }}
      viewer3d.render();
    }}

    // Built-in offline C-alpha interactive canvas fallback
    const canvas = document.getElementById("fallback-canvas");
    const ctx = canvas.getContext("2d");
    const tooltip = document.getElementById("tooltip");
    let rotX = 0.25, rotY = -0.35, zoom = 1.0, dragging = false, lx = 0, ly = 0;
    let lastPts = [];

    let maxR3d = 1.0;
    for (const [x, y, z] of caData.coords) {{
      const r = Math.hypot(x, y, z);
      if (Number.isFinite(r) && r > maxR3d) maxR3d = r;
    }}

    function syncCanvasSize() {{
      const dpr = window.devicePixelRatio || 1;
      const cw = Math.max(1, canvas.clientWidth || 800);
      const ch = Math.max(1, canvas.clientHeight || 600);
      const tw = Math.round(cw * dpr), th = Math.round(ch * dpr);
      if (canvas.width !== tw || canvas.height !== th) {{
        canvas.width = tw;
        canvas.height = th;
      }}
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      return [cw, ch];
    }}

    function projectPts(w, h) {{
      const cx = Math.cos(rotX), sx = Math.sin(rotX), cy = Math.cos(rotY), sy = Math.sin(rotY);
      const scale = Math.min(w, h) * 0.42 * zoom / maxR3d;
      const pts = [];
      for (let i = 0; i < caData.coords.length; i++) {{
        const [x, y, z] = caData.coords[i];
        if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
        const x1 = x * cy + z * sy;
        const z1 = -x * sy + z * cy;
        const y2 = y * cx - z1 * sx;
        const z2 = y * sx + z1 * cx;
        pts.push({{ x: x1, y: y2, z: z2, sx: w * 0.5 + x1 * scale, sy: h * 0.5 - y2 * scale, i }});
      }}
      return pts;
    }}

    function colorForIdx(i) {{
      if (colorMode === "plddt") return plddtHex(caData.plddt[i]);
      if (colorMode === "chain") return chainPal[uniqueChains.indexOf(caData.chains[i]) % chainPal.length];
      const t = i / Math.max(1, caData.coords.length - 1);
      return `hsl(${{Math.round(240 * (1 - t))}}, 75%, 45%)`;
    }}

    function drawFallback() {{
      if (viewer3d) return;
      const [w, h] = syncCanvasSize();
      const pts = projectPts(w, h);
      lastPts = pts;
      ctx.clearRect(0, 0, w, h);
      const segs = [];
      for (let k = 0; k < pts.length - 1; k++) {{
        const a = pts[k], b = pts[k + 1];
        if (b.i !== a.i + 1) continue;
        if (caData.chains[a.i] !== caData.chains[b.i]) continue;
        const [ax, ay, az] = caData.coords[a.i];
        const [bx, by, bz] = caData.coords[b.i];
        if (Math.hypot(bx - ax, by - ay, bz - az) > 6.0) continue;
        segs.push({{ a, b, z: 0.5 * (a.z + b.z), col: colorForIdx(a.i) }});
      }}
      if (segs.length > 0) {{
        segs.sort((u, v) => u.z - v.z);
        ctx.lineCap = "round";
        ctx.lineWidth = styleMode === "stick" ? 4.5 : 3.0;
        for (const s of segs) {{
          ctx.strokeStyle = s.col;
          ctx.beginPath();
          ctx.moveTo(s.a.sx, s.a.sy);
          ctx.lineTo(s.b.sx, s.b.sy);
          ctx.stroke();
        }}
      }} else {{
        for (const p of pts) {{
          ctx.fillStyle = colorForIdx(p.i);
          ctx.beginPath();
          ctx.arc(p.sx, p.sy, styleMode === "stick" ? 4.5 : 3.5, 0, Math.PI * 2);
          ctx.fill();
        }}
      }}
    }}

    canvas.addEventListener("mousedown", (e) => {{ dragging = true; lx = e.clientX; ly = e.clientY; tooltip.style.display = "none"; }});
    window.addEventListener("mouseup", () => {{ dragging = false; }});
    window.addEventListener("mousemove", (e) => {{
      if (dragging) {{
        rotY += (e.clientX - lx) * 0.008;
        rotX += (e.clientY - ly) * 0.008;
        lx = e.clientX; ly = e.clientY;
        drawFallback();
      }}
    }});
    canvas.addEventListener("wheel", (e) => {{
      e.preventDefault();
      zoom = Math.min(8.0, Math.max(0.25, zoom * (e.deltaY < 0 ? 1.1 : 0.9)));
      drawFallback();
    }}, {{ passive: false }});
    canvas.addEventListener("mousemove", (e) => {{
      if (viewer3d || dragging) return;
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left, my = e.clientY - rect.top;
      let best = null, bestD = 100;
      for (const p of lastPts) {{
        const d = (p.sx - mx) ** 2 + (p.sy - my) ** 2;
        if (d < bestD) {{ bestD = d; best = p; }}
      }}
      if (best) {{
        tooltip.style.display = "block";
        tooltip.style.left = Math.min(rect.width - 180, Math.max(8, mx + 12)) + "px";
        tooltip.style.top = Math.max(8, my - 24) + "px";
        tooltip.textContent = `Chain ${{caData.chains[best.i]}} res ${{caData.resIdx[best.i]}} | pLDDT ${{caData.plddt[best.i]}}`;
      }} else {{
        tooltip.style.display = "none";
      }}
    }});
    window.addEventListener("resize", drawFallback);

    window.setColor = (m) => {{
      colorMode = m;
      for (const k of ["plddt", "chain", "spec"]) {{
        const btn = document.getElementById("btn-" + k);
        if (btn) btn.classList.toggle("active", (k === "spec" ? "spectrum" : k) === m);
      }}
      apply3DMol();
      drawFallback();
    }};
    window.setStyleMode = (m) => {{
      styleMode = m;
      document.getElementById("btn-cartoon").classList.toggle("active", m === "cartoon");
      document.getElementById("btn-stick").classList.toggle("active", m === "stick");
      apply3DMol();
      drawFallback();
    }};
    window.resetView = () => {{
      if (viewer3d) {{ viewer3d.zoomTo(); viewer3d.render(); }}
      else {{ rotX = 0.25; rotY = -0.35; zoom = 1.0; drawFallback(); }}
    }};

    function init3DMol() {{
      if (typeof $3Dmol === "undefined" || viewer3d) return;
      canvas.style.display = "none";
      viewer3d = $3Dmol.createViewer(document.getElementById("mol-container"), {{ backgroundColor: "white" }});
      viewer3d.addModel(cifText, "cif");
      const atoms = viewer3d.selectedAtoms({{}});
      let bMax = 0.0;
      for (const a of atoms) {{
        if (Number.isFinite(a.b) && a.b > bMax) bMax = a.b;
      }}
      if (bMax > 0.0 && bMax <= 1.0001) molBScale = 100.0;
      apply3DMol();
      viewer3d.zoomTo();
      viewer3d.render();
      document.getElementById("status-note").textContent = "3Dmol.js ribbon view (drag rotate, scroll zoom)";
    }}

    document.getElementById("status-note").textContent = "Offline C-alpha 3D view (drag rotate, scroll zoom)";
    drawFallback();
    if (typeof $3Dmol !== "undefined") init3DMol();
  </script>
  <script async src="https://3Dmol.org/build/3Dmol-min.js" onload="init3DMol()"></script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html_text, encoding="utf-8")
    print(f"wrote {out_html}")
    return out_html


# ------------------------------------------------------------------ CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--run-dir", type=Path, help="Output folder written by `resfold run`")
    src.add_argument("--cif", type=Path, help="Standalone predicted mmCIF file")
    p.add_argument("--reference", type=Path, default=None, help="Optional experimental reference .cif for superposition")
    p.add_argument("--out-dir", type=Path, default=None, help="Destination directory for PNG/PDF/HTML outputs")
    p.add_argument("--title", type=str, default=None, help="Optional header title override")
    p.add_argument("--no-html", action="store_true", help="Skip generating interactive structure_3d.html")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        summary, bundle, top_cif = _load_bundle(run_dir=args.run_dir, cif_path=args.cif)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    ref_path = args.reference
    if ref_path is None and summary.get("reference_cif"):
        cand = Path(summary["reference_cif"])
        if cand.is_file():
            ref_path = cand
    if args.reference is not None and not args.reference.is_file():
        print(f"ERROR: reference mmCIF not found: {args.reference}", file=sys.stderr)
        return 2

    ref_info = _align_reference(top_cif, ref_path, bundle["ca_coords"]) if ref_path is not None else None
    if ref_path is not None and ref_info is None:
        print(
            f"WARNING: could not align reference {ref_path} onto {top_cif} (< 3 matched Cα atoms or low identity)",
            file=sys.stderr,
        )
    out_dir = args.out_dir or ((args.run_dir / "viz") if args.run_dir is not None else (top_cif.parent / "viz"))
    out_dir.mkdir(parents=True, exist_ok=True)

    written = _render_overview_figure(
        summary=summary,
        bundle=bundle,
        ref_info=ref_info,
        title_override=args.title,
        out_dir=out_dir,
    )
    if not args.no_html:
        html_path = _write_interactive_html(
            summary=summary,
            bundle=bundle,
            cif_path=top_cif,
            ref_info=ref_info,
            out_html=out_dir / "structure_3d.html",
        )
        written.append(html_path)

    conf = summary.get("confidence") or {}
    mean_p = conf.get("mean_plddt")
    if mean_p is None and bundle["ca_plddt"].size:
        mean_p = round(float(bundle["ca_plddt"].mean()), 2)
    extra = f" | CA RMSD={ref_info['ca_rmsd']:.2f} A, CA lDDT={ref_info['ca_lddt']:.3f}" if ref_info else ""
    print(
        f"visualized {summary.get('target', top_cif.stem)}: {bundle['ca_coords'].shape[0]} residues, "
        f"mean pLDDT={mean_p}{extra} -> {out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
