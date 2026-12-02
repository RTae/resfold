"""Plot Gate 58 empirical motivation and granularity skew figures for AF3 and Boltz-2.

Reads the three audited Gate 58 JSON files under ``--data-root`` (default ``autoresearch/``) and
writes four 300 dpi PNG + header-free PDF pairs into ``--out-dir`` (default
``autoresearch/figures/``) using the shared ``figstyle.py`` house style:
1. ``fig-gate58-diffusion-selectors-pareto``: AF3 L1 diffusion tile-selector MSE curves and
   matched-bit Pareto frontier at ``t_hat <= 2 A``.
2. ``fig-gate58-scaling-and-noise``: 3D-contact tile share scaling across sequence length ``N``
   (AF3 + Boltz-2) and single-window ``u2_max`` denoising noise sensitivity on AF3 L1.
3. ``fig-gate58-trunk-drift-and-boltz2``: Compounding Pairformer quantization drift across depth
   (AF3 528 blocks + Boltz-2 256 blocks) and Boltz-2 diffusion ``token_bias`` MSE bars.
4. ``fig-gate58-granularity-skew``: Diffusion 384-head vs. 24-block MSE concentration Lorenz curves
   and trunk block update skew with 5-sublayer quantization error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = REPO / "autoresearch"
DEFAULT_OUT_DIR = REPO / "autoresearch" / "figures"

GATE58A1_REL = Path("gate58-motivation-adaptive/gate58a1_trunk_28838.json")
GATE58A2B3_REL = Path("gate58-motivation-adaptive/gate58a2b3_diff_28837.json")
GATE58C_REL = Path("gate58-motivation-adaptive/gate58c_boltz2_28836.json")

STEM_SELECTORS_PARETO = "fig-gate58-diffusion-selectors-pareto"
STEM_SCALING_NOISE = "fig-gate58-scaling-and-noise"
STEM_TRUNK_BOLTZ2 = "fig-gate58-trunk-drift-and-boltz2"
STEM_GRANULARITY_SKEW = "fig-gate58-granularity-skew"

TITLE_SELECTORS_PARETO = "Diffusion tile selectors and bit Pareto"
TITLE_SCALING_NOISE = "3D contact scaling and noise windows"
TITLE_TRUNK_BOLTZ2 = "Trunk quantization drift and Boltz-2 diffusion"
TITLE_GRANULARITY_SKEW = "Head, block, and sublayer sensitivity skew"

# Fixed series colors across all four figures, drawn exclusively from fs.PALETTE.
COLOR_PRIMARY = fs.PALETTE["blue_main"]
COLOR_SECONDARY = fs.PALETTE["blue_secondary"]
COLOR_GREEN = fs.PALETTE["green_4"]
COLOR_TEAL = fs.PALETTE["teal"]
COLOR_RED = fs.PALETTE["red_strong"]
COLOR_RED_LIGHT = fs.PALETTE["red_2"]
COLOR_ORANGE = fs.PALETTE["orange"]
COLOR_BROWN = fs.PALETTE["brown"]
COLOR_PURPLE = fs.PALETTE["purple"]
COLOR_GRAY = fs.PALETTE["gray"]
COLOR_DARK = fs.PALETTE["dark"]
COLOR_RED_TINT = fs.PALETTE["red_1"]

SELECTOR_ORDER = (
    "mag_abs_L",
    "random",
    "seq_diag",
    "geom_3d",
    "geom_3d_x_res",
)

WINDOW_SPEC = (
    ("win_gt32_u2max", ">32"),
    ("win_16_32_u2max", "16-32"),
    ("win_8_16_u2max", "8-16"),
    ("win_2_8_u2max", "2-8"),
    ("win_le2_u2max", "\u22642"),
)

DRIFT_ARM_ORDER = (
    "int4_sub_no_ef",
    "mxfp8_sub_no_ef",
    "mxfp8_i4lo_sub_ef",
)

BOLTZ2_DIFF_ARM_SPEC = (
    ("int2_1x32", "INT2"),
    ("mxfp4_1x32", "MXFP4"),
    ("u2_max_1x32", "u2_max"),
    ("u2_max_int4_mag_matched", "u2_max+INT4\n(LLM |L|)"),
    ("u2_max_int4_rand_matched", "u2_max+INT4\n(Random)"),
    ("u2_max_int4_seq_matched", "u2_max+INT4\n(1D seq)"),
    ("u2_max_int4_3d_r12", "u2_max+INT4\n(3D r12)"),
)

SUBOP_SPEC = (
    ("trimul_out", "TriMul\nout"),
    ("trimul_in", "TriMul\nin"),
    ("triattn_start", "TriAttn\nstart"),
    ("triattn_end", "TriAttn\nend"),
    ("pair_transition", "Pair\ntrans."),
)


def load_json(path: Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _short_gpu_name(raw: str) -> str:
    """Compact an NVIDIA device string to a concise display name."""
    name = raw.strip()
    for prefix in ("NVIDIA GeForce ", "NVIDIA "):
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    for suffix in (" Server Edition",):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break
    return name


def _require_matching_gpu(*docs: tuple[str, dict]) -> str:
    names = {tag: _short_gpu_name(str(doc["gpu_name"])) for tag, doc in docs}
    unique = set(names.values())
    if len(unique) != 1:
        detail = ", ".join(f"{tag}={gpu}" for tag, gpu in names.items())
        raise ValueError(f"GPU mismatch across Gate 58 JSONs: {detail}")
    return next(iter(unique))


def _lorenz_curve(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute descending-ranked cumulative share curve (x_pct, y_pct) starting at (0, 0)."""
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0 or np.any(arr < 0.0) or float(np.sum(arr)) <= 0.0:
        raise ValueError("Lorenz input must be non-empty, non-negative, and have positive sum")
    ordered = np.sort(arr)[::-1]
    cum = np.cumsum(ordered) / float(np.sum(ordered))
    x_pct = np.concatenate(([0.0], (np.arange(1, arr.size + 1, dtype=float) / arr.size) * 100.0))
    y_pct = np.concatenate(([0.0], cum * 100.0))
    return x_pct, y_pct


def extract_selectors_pareto(g58a2: dict) -> dict:
    """Extract AF3 L1 diffusion tile-selector MSE curves and matched-bit Pareto data (t_hat <= 2 A)."""
    gpu_name = _short_gpu_name(str(g58a2["gpu_name"]))
    l1 = g58a2["targets"]["L1"]
    a2 = l1["a2_curves"]
    sc_le2 = a2["selector_curves"]["le2"]
    raw_sel = sc_le2["selectors"]

    missing_sel = [k for k in SELECTOR_ORDER if k not in raw_sel]
    if missing_sel:
        raise ValueError(f"missing selectors in L1 le2 curves: {missing_sel}")

    selectors: dict[str, list[dict]] = {}
    mse_at_25: dict[str, float] = {}
    for key in SELECTOR_ORDER:
        pts = []
        for row in raw_sel[key]:
            t_frac = float(row["target_frac"])
            if t_frac <= 0.50 + 1e-9:
                pts.append({
                    "target_frac": t_frac,
                    "tile_pct": float(row["actual_tile_frac"]) * 100.0,
                    "mse": float(row["mean_attn_mse"]),
                    "peak_mae": float(row["mean_peak_logit_mae"]),
                })
            if abs(t_frac - 0.25) < 1e-6:
                mse_at_25[key] = float(row["mean_attn_mse"])
        if len(pts) < 2:
            raise ValueError(f"selector {key!r} has too few points <= 50%: {len(pts)}")
        selectors[key] = pts

    if set(mse_at_25.keys()) != set(SELECTOR_ORDER):
        raise ValueError(f"missing 25% tile-fraction point for selectors: {sorted(set(SELECTOR_ORDER) - set(mse_at_25))}")

    par = a2["representation_pareto_le2"]
    for req in ("int2_alone", "int4_alone", "u2_max_plus_int4", "mxfp4_plus_int4", "u2_max_plus_bf16"):
        if req not in par or not par[req]:
            raise ValueError(f"missing Pareto series {req!r} in L1 representation_pareto_le2")

    int2_pt = par["int2_alone"][0]
    int4_pt = par["int4_alone"][0]
    mxfp4_zero = [p for p in par["mxfp4_plus_int4"] if abs(float(p["target_frac"])) < 1e-9]
    if not mxfp4_zero:
        raise ValueError("mxfp4_plus_int4 missing target_frac=0.0 standalone point")
    mxfp4_pt = mxfp4_zero[0]

    standalone = {
        "int2": {
            "bits": float(int2_pt["eff_total_bits_low_sigma"]),
            "mse": float(int2_pt["mean_attn_mse"]),
            "peak_mae": float(int2_pt["mean_peak_logit_mae"]),
        },
        "mxfp4": {
            "bits": float(mxfp4_pt["eff_total_bits_low_sigma"]),
            "mse": float(mxfp4_pt["mean_attn_mse"]),
            "peak_mae": float(mxfp4_pt["mean_peak_logit_mae"]),
        },
        "int4": {
            "bits": float(int4_pt["eff_total_bits_low_sigma"]),
            "mse": float(int4_pt["mean_attn_mse"]),
            "peak_mae": float(int4_pt["mean_peak_logit_mae"]),
        },
    }

    pareto_curves: dict[str, list[dict]] = {}
    for key in ("u2_max_plus_int4", "mxfp4_plus_int4", "u2_max_plus_bf16"):
        pts = [
            {
                "target_frac": float(p["target_frac"]),
                "bits": float(p["eff_total_bits_low_sigma"]),
                "mse": float(p["mean_attn_mse"]),
                "peak_mae": float(p["mean_peak_logit_mae"]),
            }
            for p in par[key]
            if float(p["eff_total_bits_low_sigma"]) <= 8.0 + 1e-9 and float(p["mean_attn_mse"]) > 0.0
        ]
        if len(pts) < 2:
            raise ValueError(f"Pareto curve {key!r} has too few points <= 8.0 bpe")
        pareto_curves[key] = pts

    u2_25_pts = [p for p in pareto_curves["u2_max_plus_int4"] if abs(p["target_frac"] - 0.25) < 1e-6]
    if not u2_25_pts:
        raise ValueError("u2_max_plus_int4 missing 25% point")
    u2_25 = u2_25_pts[0]

    return {
        "gpu_name": gpu_name,
        "samples": int(g58a2["num_samples"]),
        "passes": int(g58a2["num_recycles"]) + 1,
        "steps": int(g58a2["num_steps"]),
        "n_valid": int(l1["valid_tokens"]),
        "step": int(sc_le2["step"]),
        "t_hat": float(sc_le2["t_hat"]),
        "selectors": selectors,
        "mse_at_25": mse_at_25,
        "ratios_25": {
            "mag_vs_3dres": mse_at_25["mag_abs_L"] / mse_at_25["geom_3d_x_res"],
            "mag_vs_random": mse_at_25["mag_abs_L"] / mse_at_25["random"],
            "seq_vs_3dres": mse_at_25["seq_diag"] / mse_at_25["geom_3d_x_res"],
        },
        "standalone": standalone,
        "pareto_curves": pareto_curves,
        "u2_25": u2_25,
        "u2_max_peak_mae": max(p["peak_mae"] for p in pareto_curves["u2_max_plus_int4"]),
        "int4_vs_u2_25_x": standalone["int4"]["mse"] / u2_25["mse"],
    }


def extract_scaling_noise(g58a1: dict, g58a2: dict, g58c: dict) -> dict:
    """Extract AF3 + Boltz-2 3D-contact O(1/N) scaling and AF3 L1 single-window noise folds."""
    gpu_name = _require_matching_gpu(("58-A1", g58a1), ("58-A2", g58a2), ("58-C", g58c))

    sc_af3 = g58a1["scaling_o_inv_n"]
    af3_targets = list(sc_af3["targets"])
    af3_n = [int(x) for x in sc_af3["valid_tokens"]]
    af3_r12_pct = [float(x) * 100.0 for x in sc_af3["r12_tile_fracs"]]
    af3_r16_pct = [float(x) * 100.0 for x in sc_af3["r16_tile_fracs"]]
    if not (len(af3_targets) == len(af3_n) == len(af3_r12_pct) == len(af3_r16_pct) >= 3):
        raise ValueError("AF3 scaling_o_inv_n arrays have mismatched or insufficient lengths")

    fit_r12 = {
        "alpha": float(sc_af3["fit_r12"]["alpha"]),
        "coeff": float(sc_af3["fit_r12"]["coeff"]),
        "r2": float(sc_af3["fit_r12"]["r2"]),
    }
    fit_r16 = {
        "alpha": float(sc_af3["fit_r16"]["alpha"]),
        "coeff": float(sc_af3["fit_r16"]["coeff"]),
        "r2": float(sc_af3["fit_r16"]["r2"]),
    }

    sc_b2 = g58c["scaling_o_inv_n"]
    b2_idx = {str(name): i for i, name in enumerate(sc_b2["targets"])}
    boltz2_points = []
    for t_name in ("complex", "smoke_n1024"):
        if t_name not in b2_idx:
            raise ValueError(f"Boltz-2 scaling_o_inv_n missing required target {t_name!r}")
        idx = b2_idx[t_name]
        boltz2_points.append({
            "target": t_name,
            "n": int(sc_b2["valid_tokens"][idx]),
            "r12_pct": float(sc_b2["r12_tile_fracs"][idx]) * 100.0,
            "r16_pct": float(sc_b2["r16_tile_fracs"][idx]) * 100.0,
        })

    l1 = g58a2["targets"]["L1"]
    sw = l1["a2_single_window_folds"]
    b3 = l1["b3_arms"]
    for req in ("control_bf16", "l_u2max_all200_nores"):
        if req not in b3:
            raise ValueError(f"L1 b3_arms missing required arm {req!r}")

    ctrl = b3["control_bf16"]
    all200 = b3["l_u2max_all200_nores"]

    window_rows = []
    for key, label in WINDOW_SPEC:
        if key not in sw:
            raise ValueError(f"L1 a2_single_window_folds missing window {key!r}")
        row = sw[key]
        geom = row["geometry"]
        window_rows.append({
            "key": key,
            "label": label,
            "bond_outliers": int(geom["max_bond_outliers"]),
            "angle_outliers": int(geom["max_angle_outliers"]),
            "rank_conf": float(row["top_ranking_score"]),
            "mean_lddt": float(row["mean_lddt"]),
            "window_hits": int(row["telemetry"]["window_hits"]),
        })

    all200_row = {
        "key": "l_u2max_all200_nores",
        "label": "All 200",
        "bond_outliers": int(all200["geometry"]["max_bond_outliers"]),
        "angle_outliers": int(all200["geometry"]["max_angle_outliers"]),
        "rank_conf": float(all200["top_ranking_score"]),
        "mean_lddt": float(all200["mean_lddt"]),
    }

    b2_smoke_trunk = g58c["targets"]["smoke_n1024"]["clean_bf16_trunk"]
    b2_passes = len(b2_smoke_trunk["pass_trace"])
    if b2_passes <= 0:
        raise ValueError("Boltz-2 smoke_n1024 clean_bf16_trunk pass_trace is empty")

    return {
        "gpu_name": gpu_name,
        "samples": int(g58a2["num_samples"]),
        "passes": int(g58a2["num_recycles"]) + 1,
        "steps": int(g58a2["num_steps"]),
        "b2_passes": b2_passes,
        "b2_steps": int(g58c["num_steps"]),
        "l1_n_valid": int(l1["valid_tokens"]),
        "af3_points": [
            {
                "target": af3_targets[i],
                "n": af3_n[i],
                "r12_pct": af3_r12_pct[i],
                "r16_pct": af3_r16_pct[i],
            }
            for i in range(len(af3_targets))
        ],
        "fit_r12": fit_r12,
        "fit_r16": fit_r16,
        "boltz2_points": boltz2_points,
        "window_rows": window_rows,
        "all200_row": all200_row,
        "ctrl_rank_conf": float(ctrl["top_ranking_score"]),
        "ctrl_bond_outliers": int(ctrl["geometry"]["max_bond_outliers"]),
    }


def _extract_drift_series(drift_arms: dict, pearson_key: str) -> dict:
    out: dict[str, dict] = {}
    for arm in DRIFT_ARM_ORDER:
        if arm not in drift_arms:
            raise ValueError(f"missing trunk drift arm {arm!r}")
        ad = drift_arms[arm]
        trace = ad["block_drift_trace"]
        pass_trace = ad["pass_trace"]
        if not trace or not pass_trace:
            raise ValueError(f"empty block_drift_trace or pass_trace for arm {arm!r}")
        n_blocks = len(trace)
        n_passes = len(pass_trace)
        blk_x = np.array([(int(r["global_block"]) + 1) / n_blocks * 100.0 for r in trace], dtype=float)
        blk_y = np.array([float(r["rel_l2_sampled"]) for r in trace], dtype=float)
        pass_x = np.array([(p + 1) / n_passes * 100.0 for p in range(n_passes)], dtype=float)
        pass_y = np.array([float(pt["exact_pass_drift_rel_l2"]) for pt in pass_trace], dtype=float)
        last_pt = pass_trace[-1]
        out[arm] = {
            "n_blocks": n_blocks,
            "n_passes": n_passes,
            "blk_x": blk_x,
            "blk_y": blk_y,
            "pass_x": np.concatenate(([blk_x[0]], pass_x)),
            "pass_y": np.concatenate(([blk_y[0]], pass_y)),
            "final_exact_drift": float(last_pt["exact_pass_drift_rel_l2"]),
            "final_pearson_r": float(last_pt[pearson_key]),
        }
    return out


def extract_trunk_boltz2(g58a1: dict, g58c: dict) -> dict:
    """Extract AF3 L1 + Boltz-2 trunk drift traces and Boltz-2 diffusion token_bias MSE bars."""
    gpu_name = _require_matching_gpu(("58-A1", g58a1), ("58-C", g58c))

    af3_l1 = g58a1["targets"]["L1"]
    b2_smoke = g58c["targets"]["smoke_n1024"]
    b2_complex = g58c["targets"]["complex"]

    af3_drift = _extract_drift_series(af3_l1["drift_arms"], "final_dgram12_pearson_r")
    b2_drift = _extract_drift_series(b2_smoke["trunk_drift_arms"], "final_distogram_contact_pearson_r")

    boltz2_diff: dict[str, dict] = {}
    for target_key, t_doc in (("complex", b2_complex), ("smoke_n1024", b2_smoke)):
        diff = t_doc["diffusion"]
        lvl2 = diff["diffusion_token_bias_level2"]
        bars = []
        mse_by_key: dict[str, float] = {}
        for arm_key, label in BOLTZ2_DIFF_ARM_SPEC:
            if arm_key not in lvl2:
                raise ValueError(f"Boltz-2 {target_key} diffusion_token_bias_level2 missing {arm_key!r}")
            mse = float(lvl2[arm_key]["mean_attn_mse"])
            if mse <= 0.0:
                raise ValueError(f"non-positive MSE for Boltz-2 {target_key} {arm_key}: {mse}")
            mse_by_key[arm_key] = mse
            bars.append({
                "key": arm_key,
                "label": label,
                "mse": mse,
                "tile_frac": float(lvl2[arm_key]["mean_tile_frac"]),
                "peak_mae": float(lvl2[arm_key]["mean_peak_logit_mae"]),
            })
        boltz2_diff[target_key] = {
            "n_valid": int(t_doc["valid_tokens"]),
            "capture_step": int(diff["capture_step"]),
            "capture_t_hat": float(diff["capture_t_hat"]),
            "r12_tile_frac": float(diff["capture_step_r12_tile_frac"]),
            "bars": bars,
            "mag_over_3d_x": mse_by_key["u2_max_int4_mag_matched"] / mse_by_key["u2_max_int4_3d_r12"],
            "rand_over_3d_x": mse_by_key["u2_max_int4_rand_matched"] / mse_by_key["u2_max_int4_3d_r12"],
            "seq_over_3d_x": mse_by_key["u2_max_int4_seq_matched"] / mse_by_key["u2_max_int4_3d_r12"],
        }

    b2_steps_set = {boltz2_diff[k]["capture_step"] for k in ("complex", "smoke_n1024")}
    if len(b2_steps_set) != 1:
        raise ValueError(f"Boltz-2 diffusion capture_step differs across targets: {b2_steps_set}")

    return {
        "gpu_name": gpu_name,
        "steps": int(g58c["num_steps"]),
        "af3_passes": af3_drift["int4_sub_no_ef"]["n_passes"],
        "af3_blocks": af3_drift["int4_sub_no_ef"]["n_blocks"],
        "b2_passes": b2_drift["int4_sub_no_ef"]["n_passes"],
        "b2_blocks": b2_drift["int4_sub_no_ef"]["n_blocks"],
        "b2_capture_step": boltz2_diff["complex"]["capture_step"],
        "b2_capture_t_hat": boltz2_diff["complex"]["capture_t_hat"],
        "af3_n_valid": int(af3_l1["valid_tokens"]),
        "af3_drift": af3_drift,
        "b2_drift": b2_drift,
        "boltz2_diff": boltz2_diff,
    }


def extract_granularity_skew(g58a1: dict, g58a2: dict, g58c: dict) -> dict:
    """Extract diffusion 384-head/24-block Lorenz curves and trunk block-update + 5-sublayer skew."""
    gpu_name = _require_matching_gpu(("58-A1", g58a1), ("58-A2", g58a2), ("58-C", g58c))

    head_targets = ("7NU0", "R2", "L1")
    head_vectors: dict[str, np.ndarray] = {}
    head_curves: dict[str, dict] = {}
    block_curves: dict[str, dict] = {}

    for t in head_targets:
        a2 = g58a2["targets"][t]["a2_curves"]
        hs = a2["head_sensitivity_384"]
        bs = a2["block_sensitivity_24"]

        h_arr = np.asarray(hs["le2_u2max_per_block_head_mse"], dtype=float).ravel()
        if h_arr.size != int(hs["num_slices"]):
            raise ValueError(f"{t} head_sensitivity_384 count mismatch: {h_arr.size} vs {hs['num_slices']}")
        b_arr = np.asarray(bs["le2_u2max_attn_mse"], dtype=float).ravel()
        if b_arr.size != 24:
            raise ValueError(f"{t} block_sensitivity_24 expected 24 blocks, got {b_arr.size}")

        hx, hy = _lorenz_curve(h_arr)
        bx, by = _lorenz_curve(b_arr)
        head_vectors[t] = h_arr
        head_curves[t] = {
            "x_pct": hx,
            "y_pct": hy,
            "top20_pct": float(hs["top20pct_mse_share"]) * 100.0,
            "top30_pct": float(hs["top30pct_mse_share"]) * 100.0,
            "spearman_rho": float(hs["spearman_r_proxy_vs_head_mse"]),
            "max_over_median": float(hs["max_over_median_mse"]),
        }
        block_curves[t] = {
            "x_pct": bx,
            "y_pct": by,
            "spearman_rho": float(bs["spearman_r_proxy_vs_attn_mse"]),
        }

    # Cross-target top-20% Jaccard and Pearson r across (7NU0, R2, L1).
    k20 = int(round(0.20 * 384))
    top_sets = {t: set(np.argsort(head_vectors[t])[::-1][:k20].tolist()) for t in head_targets}
    pair_jaccards = []
    pair_pearsons = []
    for i, a in enumerate(head_targets):
        for b in head_targets[i + 1:]:
            inter = len(top_sets[a] & top_sets[b])
            union = len(top_sets[a] | top_sets[b])
            pair_jaccards.append(inter / union)
            pair_pearsons.append(float(np.corrcoef(head_vectors[a], head_vectors[b])[0, 1]))

    # Trunk block update skew: AF3 L1 (48), AF3 9rvy (48), Boltz-2 smoke_n1024 (64).
    u_l1 = np.asarray(g58a1["targets"]["L1"]["clean_bf16"]["block_rel_update_mean"], dtype=float)
    u_9rvy = np.asarray(g58a1["targets"]["9rvy"]["clean_bf16"]["block_rel_update_mean"], dtype=float)
    u_b2 = np.asarray(g58c["targets"]["smoke_n1024"]["clean_bf16_trunk"]["block_rel_update_mean"], dtype=float)
    if u_l1.size != 48 or u_9rvy.size != 48:
        raise ValueError(f"expected 48 AF3 trunk blocks, got L1={u_l1.size}, 9rvy={u_9rvy.size}")
    if u_b2.size != 64:
        raise ValueError(f"expected 64 Boltz-2 trunk blocks, got {u_b2.size}")

    af3_block_r = float(np.corrcoef(u_l1, u_9rvy)[0, 1])

    # 5-sublayer INT4 (no EF) quantization error across AF3 L1 and Boltz-2 smoke_n1024.
    sub_af3_raw = g58a1["targets"]["L1"]["drift_arms"]["int4_sub_no_ef"]["subop_quant_rel_l2_mean"]
    sub_b2_raw = g58c["targets"]["smoke_n1024"]["trunk_drift_arms"]["int4_sub_no_ef"]["subop_quant_rel_l2_mean"]
    subop_rows = []
    for key, label in SUBOP_SPEC:
        if key not in sub_af3_raw or key not in sub_b2_raw:
            raise ValueError(f"missing sublayer {key!r} in INT4 subop_quant_rel_l2_mean")
        subop_rows.append({
            "key": key,
            "label": label,
            "af3_l1": float(sub_af3_raw[key]),
            "boltz2_n1024": float(sub_b2_raw[key]),
        })

    af3_tri_mean = float(np.mean([r["af3_l1"] for r in subop_rows[:4]]))
    b2_tri_mean = float(np.mean([r["boltz2_n1024"] for r in subop_rows[:4]]))
    af3_pt_spike_x = subop_rows[4]["af3_l1"] / af3_tri_mean
    b2_pt_spike_x = subop_rows[4]["boltz2_n1024"] / b2_tri_mean

    b2_passes = len(g58c["targets"]["smoke_n1024"]["clean_bf16_trunk"]["pass_trace"])
    if b2_passes <= 0:
        raise ValueError("Boltz-2 smoke_n1024 clean_bf16_trunk pass_trace is empty")

    return {
        "gpu_name": gpu_name,
        "samples": int(g58a2["num_samples"]),
        "passes": int(g58a2["num_recycles"]) + 1,
        "steps": int(g58a2["num_steps"]),
        "b2_passes": b2_passes,
        "head_curves": head_curves,
        "block_curves": block_curves,
        "cross_target_jaccard_20_pct": float(np.mean(pair_jaccards)) * 100.0,
        "cross_target_pearson_min": float(min(pair_pearsons)),
        "cross_target_pearson_max": float(max(pair_pearsons)),
        "head_rho_min": min(head_curves[t]["spearman_rho"] for t in head_targets),
        "head_rho_max": max(head_curves[t]["spearman_rho"] for t in head_targets),
        "block_rho_min": min(block_curves[t]["spearman_rho"] for t in head_targets),
        "block_rho_max": max(block_curves[t]["spearman_rho"] for t in head_targets),
        "trunk_updates": {
            "af3_l1": u_l1,
            "af3_9rvy": u_9rvy,
            "boltz2_n1024": u_b2,
            "l1_spike_x": float(np.max(u_l1) / np.min(u_l1)),
            "rvy_spike_x": float(np.max(u_9rvy) / np.min(u_9rvy)),
            "b2_spike_x": float(np.max(u_b2) / np.min(u_b2)),
            "af3_pearson_r": af3_block_r,
        },
        "subop_rows": subop_rows,
        "af3_pt_spike_x": af3_pt_spike_x,
        "b2_pt_spike_x": b2_pt_spike_x,
    }


def draw_selectors_pareto(data: dict, out_dir: Path) -> list[Path]:
    """Figure 1: AF3 L1 diffusion tile-selector MSE curve and matched-bit Pareto frontier."""
    fig, (ax_sel, ax_par) = plt.subplots(1, 2, figsize=(13.6, 6.2))
    height = fig.get_size_inches()[1]
    fig.subplots_adjust(left=0.075, right=0.985, top=1 - 1.34 / height, bottom=0.135, wspace=0.25)

    subtitle = fs.settings(
        data["gpu_name"],
        data["samples"],
        data["passes"],
        data["steps"],
        f"AF3 L1 (N={data['n_valid']:,}), " + r"$\hat{t} \leq 2$ Å" + f" (step {data['step']})",
    )
    fs.header(fig, TITLE_SELECTORS_PARETO, subtitle)

    # Panel (a): Tile-selector MSE curve (0..50%).
    sel_styles = {
        "mag_abs_L": {"label": "LLM |L| magnitude", "color": COLOR_RED, "ls": "-", "marker": "s", "lw": 2.6, "ms": 7.5},
        "random": {"label": "Random tiles", "color": COLOR_GRAY, "ls": "--", "marker": "D", "lw": 2.2, "ms": 6.8},
        "seq_diag": {"label": "1D sequence diagonal", "color": COLOR_TEAL, "ls": "-.", "marker": "^", "lw": 2.3, "ms": 7.5},
        "geom_3d": {"label": "3D distance", "color": COLOR_SECONDARY, "ls": "--", "marker": "v", "lw": 2.3, "ms": 7.5},
        "geom_3d_x_res": {
            "label": "3D + residual energy",
            "color": COLOR_PRIMARY,
            "ls": "-",
            "marker": "o",
            "lw": 2.8,
            "ms": 8.0,
        },
    }

    print(f"[{STEM_SELECTORS_PARETO}] Panel (a) tile selectors (AF3 L1, t_hat <= 2 A, step {data['step']}):")
    for key in SELECTOR_ORDER:
        pts = data["selectors"][key]
        st = sel_styles[key]
        xs = [p["tile_pct"] for p in pts]
        ys = [p["mse"] for p in pts]
        print(
            f"  {st['label']:22s}: "
            + ", ".join(f"{p['target_frac']*100:.0f}%={p['mse']:.6f}" for p in pts)
        )
        ax_sel.plot(
            xs,
            ys,
            color=st["color"],
            linestyle=st["ls"],
            marker=st["marker"],
            linewidth=st["lw"],
            markersize=st["ms"],
            markeredgecolor="black",
            markeredgewidth=0.9,
            label=st["label"],
            zorder=4 if key == "geom_3d_x_res" else 3,
        )

    m25 = data["mse_at_25"]
    r25 = data["ratios_25"]
    print(
        f"  At 25%: mag_abs_L/geom_3d_x_res = {r25['mag_vs_3dres']:.2f}x, "
        f"mag_abs_L/random = {r25['mag_vs_random']:.2f}x, "
        f"seq_diag/geom_3d_x_res = {r25['seq_vs_3dres']:.2f}x"
    )

    ax_sel.annotate(
        "",
        xy=(25.0, m25["geom_3d_x_res"] * 1.15),
        xytext=(25.0, m25["mag_abs_L"] * 0.88),
        arrowprops={"arrowstyle": "<->", "color": COLOR_RED, "lw": 1.8},
        zorder=5,
    )
    ax_sel.text(
        26.8,
        3.6e-3,
        f"At 25% tiles:\nLLM |L| is {r25['mag_vs_3dres']:.1f}\u00d7 worse\nthan 3D+res\n({r25['mag_vs_random']:.2f}\u00d7 worse than random)",
        fontsize=10.0,
        fontweight="bold",
        color=COLOR_RED,
        ha="left",
        va="center",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.90, "pad": 1.5},
        zorder=6,
    )

    ax_sel.set_yscale("log")
    ax_sel.set_xlim(-1.8, 52.5)
    ax_sel.set_ylim(7.5e-5, 3.6e-2)
    ax_sel.set_xticks([0, 10, 20, 30, 40, 50])
    ax_sel.set_xlabel("Refined 16\u00d716 tiles (%)", fontsize=13.2)
    ax_sel.set_ylabel("Attention output MSE (log scale)", fontsize=13.2)
    ax_sel.set_title(r"(a) Tile-selector MSE curve (AF3 L1, $\hat{t} \leq 2$ Å)", loc="left", pad=10, fontsize=13.5)
    fs.light_grid(ax_sel, axis="y")
    ax_sel.legend(
        loc="lower left",
        fontsize=10.0,
        handlelength=2.1,
        labelspacing=0.35,
        borderaxespad=0.3,
    )

    # Panel (b): Matched-bit Pareto (2.5..8.0 bpe).
    curve_styles = {
        "u2_max_plus_int4": {
            "label": "u2_max + INT4 (3D+res)",
            "color": COLOR_PRIMARY,
            "ls": "-",
            "marker": "o",
            "lw": 2.8,
            "ms": 7.8,
        },
        "u2_max_plus_bf16": {
            "label": "u2_max + BF16 (3D+res)",
            "color": COLOR_SECONDARY,
            "ls": "--",
            "marker": "^",
            "lw": 2.2,
            "ms": 7.2,
        },
        "mxfp4_plus_int4": {
            "label": "MXFP4 + INT4 (0% = MXFP4 alone)",
            "color": COLOR_ORANGE,
            "ls": "-.",
            "marker": "s",
            "lw": 2.3,
            "ms": 7.2,
        },
    }

    print(f"[{STEM_SELECTORS_PARETO}] Panel (b) matched-bit Pareto (2.5..8.0 bpe):")
    for key in ("u2_max_plus_int4", "u2_max_plus_bf16", "mxfp4_plus_int4"):
        pts = data["pareto_curves"][key]
        st = curve_styles[key]
        xs = [p["bits"] for p in pts]
        ys = [p["mse"] for p in pts]
        print(
            f"  {st['label']:24s}: "
            + ", ".join(f"{p['bits']:.2f}b={p['mse']:.6f} (MAE={p['peak_mae']:.2f})" for p in pts)
        )
        ax_par.plot(
            xs,
            ys,
            color=st["color"],
            linestyle=st["ls"],
            marker=st["marker"],
            linewidth=st["lw"],
            markersize=st["ms"],
            markeredgecolor="black",
            markeredgewidth=0.9,
            label=st["label"],
            zorder=4 if key == "u2_max_plus_int4" else 3,
        )

    sa = data["standalone"]
    print(
        f"  Standalone: INT2 ({sa['int2']['bits']:.2f}b)={sa['int2']['mse']:.6f} (MAE={sa['int2']['peak_mae']:.2f}), "
        f"MXFP4 ({sa['mxfp4']['bits']:.2f}b)={sa['mxfp4']['mse']:.6f} (MAE={sa['mxfp4']['peak_mae']:.2f}), "
        f"INT4 ({sa['int4']['bits']:.2f}b)={sa['int4']['mse']:.6f} (MAE={sa['int4']['peak_mae']:.2f})"
    )

    ax_par.scatter(
        [sa["int2"]["bits"]],
        [sa["int2"]["mse"]],
        color=COLOR_RED,
        marker="X",
        s=125,
        edgecolors="black",
        linewidths=1.1,
        label="INT2 alone (2.5b)",
        zorder=5,
    )
    ax_par.scatter(
        [sa["mxfp4"]["bits"]],
        [sa["mxfp4"]["mse"]],
        color=COLOR_ORANGE,
        marker="s",
        s=115,
        edgecolors="black",
        linewidths=1.4,
        zorder=5,
    )
    ax_par.scatter(
        [sa["int4"]["bits"]],
        [sa["int4"]["mse"]],
        color=COLOR_DARK,
        marker="D",
        s=105,
        edgecolors="black",
        linewidths=1.1,
        label="INT4 alone (4.5b)",
        zorder=5,
    )

    # Clean direct annotations with zero overlap against curves or upper-right legend.
    ax_par.annotate(
        f"INT2 (2.5b)\nMAE {sa['int2']['peak_mae']:.2f}",
        xy=(sa["int2"]["bits"], sa["int2"]["mse"]),
        xytext=(2.62, 1.15e-1),
        fontsize=9.6,
        color=COLOR_RED,
        fontweight="bold",
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "color": COLOR_RED, "lw": 1.2, "shrinkA": 2, "shrinkB": 5},
        zorder=6,
    )
    ax_par.annotate(
        f"MXFP4 alone (4.25b)\npeak logit MAE = {sa['mxfp4']['peak_mae']:.2f}",
        xy=(sa["mxfp4"]["bits"], sa["mxfp4"]["mse"]),
        xytext=(3.22, 4.7e-2),
        fontsize=9.6,
        color=COLOR_ORANGE,
        fontweight="bold",
        ha="left",
        va="center",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.92, "pad": 1.0},
        arrowprops={"arrowstyle": "->", "color": COLOR_ORANGE, "lw": 1.4, "shrinkA": 2, "shrinkB": 5},
        zorder=6,
    )
    ax_par.annotate(
        f"INT4 alone (4.5b)\nMAE {sa['int4']['peak_mae']:.2f}",
        xy=(sa["int4"]["bits"], sa["int4"]["mse"]),
        xytext=(5.12, 3.0e-3),
        fontsize=9.6,
        color=COLOR_DARK,
        fontweight="bold",
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "color": COLOR_DARK, "lw": 1.2, "shrinkA": 2, "shrinkB": 5},
        zorder=6,
    )
    u2_25 = data["u2_25"]
    ax_par.annotate(
        f"u2_max + INT4 (25%, {u2_25['bits']:.2f}b)\npeak logit MAE = {data['u2_max_peak_mae']:.2f}\n"
        f"({data['int4_vs_u2_25_x']:.1f}\u00d7 lower MSE than INT4)",
        xy=(u2_25["bits"], u2_25["mse"]),
        xytext=(2.36, 1.40e-4),
        fontsize=9.6,
        color=COLOR_PRIMARY,
        fontweight="bold",
        ha="left",
        va="center",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.92, "pad": 1.2},
        arrowprops={"arrowstyle": "->", "color": COLOR_PRIMARY, "lw": 1.4, "shrinkA": 2, "shrinkB": 5},
        zorder=6,
    )

    ax_par.set_yscale("log")
    ax_par.set_xlim(2.25, 8.15)
    ax_par.set_ylim(5.5e-5, 2.0e-1)
    ax_par.set_xticks([2.5, 3.5, 4.5, 5.5, 6.5, 7.5])
    ax_par.set_xlabel("Effective bits / entry (GPU base + low-\u03c3 PCIe)", fontsize=13.2)
    ax_par.set_ylabel("Attention output MSE (log scale)", fontsize=13.2)
    ax_par.set_title(r"(b) Matched-bit Pareto frontier ($\hat{t} \leq 2$ Å)", loc="left", pad=10, fontsize=13.5)
    fs.light_grid(ax_par, axis="y")
    ax_par.legend(
        loc="upper right",
        fontsize=9.5,
        handlelength=1.9,
        labelspacing=0.32,
        borderaxespad=0.3,
    )

    return fs.save(fig, out_dir, STEM_SELECTORS_PARETO)


def draw_scaling_noise(data: dict, out_dir: Path) -> list[Path]:
    """Figure 2: 3D-contact tile share scaling O(1/N) and L1 single-window noise sensitivity."""
    fig = plt.figure(figsize=(13.6, 6.2))
    height = fig.get_size_inches()[1]
    outer = GridSpec(
        1,
        2,
        figure=fig,
        width_ratios=[1.08, 1.0],
        left=0.075,
        right=0.985,
        top=1 - 1.34 / height,
        bottom=0.135,
        wspace=0.25,
    )
    ax_scale = fig.add_subplot(outer[0, 0])
    inner_right = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 1], height_ratios=[1.08, 1.0], hspace=0.16)
    ax_bond = fig.add_subplot(inner_right[0, 0])
    ax_rank = fig.add_subplot(inner_right[1, 0], sharex=ax_bond)

    subtitle = fs.settings(
        data["gpu_name"],
        None,
        None,
        None,
        f"AF3: {data['passes']} trunk passes, {data['samples']} samples, {data['steps']} steps; "
        f"Boltz-2: {data['b2_passes']} trunk passes, 1 sample, {data['b2_steps']} steps",
    )
    fs.header(fig, TITLE_SCALING_NOISE, subtitle)

    # Panel (a): Log-log 3D-contact tile share vs sequence length N.
    af3_pts = data["af3_points"]
    b2_pts = data["boltz2_points"]
    fit12 = data["fit_r12"]
    fit16 = data["fit_r16"]

    af3_n = np.array([p["n"] for p in af3_pts], dtype=float)
    af3_r12 = np.array([p["r12_pct"] for p in af3_pts], dtype=float)
    af3_r16 = np.array([p["r16_pct"] for p in af3_pts], dtype=float)

    n_fit = np.geomspace(float(af3_n.min()) * 0.90, float(af3_n.max()) * 1.12, 120)
    y_fit12 = 100.0 * fit12["coeff"] * (n_fit ** (-fit12["alpha"]))
    y_fit16 = 100.0 * fit16["coeff"] * (n_fit ** (-fit16["alpha"]))

    print(f"[{STEM_SCALING_NOISE}] Panel (a) 3D-contact scaling:")
    for p in af3_pts:
        print(f"  AF3 {p['target']:6s} (N={p['n']:4d}): r12={p['r12_pct']:.2f}%, r16={p['r16_pct']:.2f}%")
    print(f"  AF3 fit r12: alpha={fit12['alpha']:.3f}, coeff={fit12['coeff']:.3f}, R2={fit12['r2']:.4f}")
    print(f"  AF3 fit r16: alpha={fit16['alpha']:.3f}, coeff={fit16['coeff']:.3f}, R2={fit16['r2']:.4f}")
    for p in b2_pts:
        print(f"  Boltz-2 {p['target']:12s} (N={p['n']:4d}): r12={p['r12_pct']:.2f}%, r16={p['r16_pct']:.2f}%")

    ax_scale.plot(
        n_fit,
        y_fit12,
        color=COLOR_PRIMARY,
        linestyle="-",
        linewidth=2.3,
        label=f"AF3 r=12 \u00c5 fit: $\\propto N^{{-{fit12['alpha']:.3f}}}$",
        zorder=2,
    )
    ax_scale.plot(
        n_fit,
        y_fit16,
        color=COLOR_SECONDARY,
        linestyle="--",
        linewidth=2.1,
        label=f"AF3 r=16 \u00c5 fit: $\\propto N^{{-{fit16['alpha']:.3f}}}$",
        zorder=2,
    )
    ax_scale.scatter(
        af3_n,
        af3_r12,
        color=COLOR_PRIMARY,
        marker="o",
        s=78,
        edgecolors="black",
        linewidths=1.0,
        label="AF3 complexes (r=12 \u00c5)",
        zorder=4,
    )
    ax_scale.scatter(
        af3_n,
        af3_r16,
        color=COLOR_SECONDARY,
        marker="^",
        s=74,
        edgecolors="black",
        linewidths=0.95,
        label="AF3 complexes (r=16 \u00c5)",
        zorder=4,
    )
    ax_scale.scatter(
        [p["n"] for p in b2_pts],
        [p["r12_pct"] for p in b2_pts],
        color=COLOR_ORANGE,
        marker="s",
        s=76,
        edgecolors="black",
        linewidths=1.0,
        label="Boltz-2 (r=12 \u00c5)",
        zorder=5,
    )
    ax_scale.scatter(
        [p["n"] for p in b2_pts],
        [p["r16_pct"] for p in b2_pts],
        color=COLOR_ORANGE,
        marker="^",
        s=70,
        facecolors="white",
        edgecolors=COLOR_ORANGE,
        linewidths=2.0,
        label="Boltz-2 (r=16 \u00c5)",
        zorder=5,
    )

    # Clean direct target labels on r=12 A markers (offsets chosen to avoid every marker and line).
    af3_offsets = {
        "7NU0": (-11, 1, "right"),
        "R2": (-10, -14, "right"),
        "L1": (-10, -14, "right"),
        "7suc": (10, -4, "left"),
        "9rvy": (-10, -12, "right"),
    }
    for p in af3_pts:
        dx, dy, ha = af3_offsets.get(p["target"], (6, -12, "left"))
        ax_scale.annotate(
            f"{p['target']} ({p['n']:,})",
            xy=(p["n"], p["r12_pct"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.9,
            color=COLOR_PRIMARY,
            fontweight="bold",
            ha=ha,
            va="center",
            zorder=6,
        )
    b2_offsets = {
        "complex": (10, -5, "left"),
        "smoke_n1024": (-10, -13, "right"),
    }
    b2_names = {"complex": "Boltz-2 complex (253)", "smoke_n1024": "Boltz-2 (1,024)"}
    for p in b2_pts:
        dx, dy, ha = b2_offsets.get(p["target"], (8, -10, "left"))
        ax_scale.annotate(
            b2_names.get(p["target"], p["target"]),
            xy=(p["n"], p["r12_pct"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.9,
            color=COLOR_BROWN,
            fontweight="bold",
            ha=ha,
            va="center",
            zorder=6,
        )

    ax_scale.set_xscale("log")
    ax_scale.set_yscale("log")
    ax_scale.set_xlim(200, 4900)
    ax_scale.set_ylim(3.0, 105.0)
    ax_scale.xaxis.set_major_locator(FixedLocator([250, 500, 1000, 2000, 4000]))
    ax_scale.xaxis.set_major_formatter(FixedFormatter(["250", "500", "1,000", "2,000", "4,000"]))
    ax_scale.xaxis.set_minor_formatter(NullFormatter())
    ax_scale.yaxis.set_major_locator(FixedLocator([5, 10, 20, 40, 80]))
    ax_scale.yaxis.set_major_formatter(FixedFormatter(["5%", "10%", "20%", "40%", "80%"]))
    ax_scale.yaxis.set_minor_formatter(NullFormatter())
    ax_scale.set_xlabel("Sequence length N (tokens, log scale)", fontsize=13.2)
    ax_scale.set_ylabel("Active 3D-contact 16\u00d716 tiles (%, log scale)", fontsize=13.2)
    ax_scale.set_title("(a) Active 3D-contact tile share scales as O(1/N)", loc="left", pad=10, fontsize=13.5)
    fs.light_grid(ax_scale, axis="y")
    ax_scale.legend(
        loc="lower left",
        fontsize=9.5,
        handlelength=1.8,
        labelspacing=0.28,
        borderaxespad=0.3,
    )

    # Panel (b): Stacked sub-axes for covalent bond outliers (top) and ranking confidence (bottom).
    w_rows = data["window_rows"]
    all200 = data["all200_row"]
    all_rows = [*w_rows, all200]
    xs = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.35])
    divider_x = 4.68

    print(f"[{STEM_SCALING_NOISE}] Panel (b) AF3 L1 single-window u2_max folds (BF16 ctrl rank={data['ctrl_rank_conf']:.4f}):")
    for row in all_rows:
        print(
            f"  {row['label']:8s}: bond_outliers={row['bond_outliers']:3d}, "
            f"angle_outliers={row['angle_outliers']:2d}, rank_conf={row['rank_conf']:.4f}, lddt={row['mean_lddt']:.5f}"
        )

    bar_colors = [COLOR_RED if r["bond_outliers"] > 0 else COLOR_GREEN for r in all_rows]
    ax_bond.bar(
        xs,
        [r["bond_outliers"] for r in all_rows],
        width=0.62,
        color=bar_colors,
        edgecolor="black",
        linewidth=1.3,
        zorder=3,
    )
    for x, r in zip(xs, all_rows):
        bval = r["bond_outliers"]
        ax_bond.text(
            x,
            bval + 7.5,
            str(bval),
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color=COLOR_RED if bval > 0 else COLOR_GREEN,
            zorder=5,
        )
    ax_bond.axvline(divider_x, color=COLOR_GRAY, linestyle=":", linewidth=1.3, zorder=2)
    ax_bond.set_ylim(0, 228)
    ax_bond.set_yticks([0, 50, 100, 150, 200])
    ax_bond.set_ylabel("Max bond\noutliers", fontsize=12.0)
    ax_bond.set_title("(b) Single-window u2_max noise sensitivity (AF3 L1)", loc="left", pad=10, fontsize=13.5)
    ax_bond.tick_params(axis="x", labelbottom=False)
    fs.light_grid(ax_bond, axis="y")
    ax_bond.text(
        1.5,
        155,
        "Zero bond outliers\nin all " + r"$\hat{t} > 2$ Å windows",
        ha="center",
        va="center",
        fontsize=10.0,
        fontweight="bold",
        color=COLOR_GREEN,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 1.2},
    )

    # Bottom sub-panel: ranking confidence across the 5 windows + standalone All 200 marker.
    ax_rank.axhline(
        data["ctrl_rank_conf"],
        color=COLOR_GRAY,
        linestyle="--",
        linewidth=1.5,
        label=f"BF16 control ({data['ctrl_rank_conf']:.4f})",
        zorder=2,
    )
    ax_rank.plot(
        xs[:5],
        [r["rank_conf"] for r in w_rows],
        color=COLOR_PRIMARY,
        linestyle="-",
        marker="o",
        linewidth=2.4,
        markersize=7.8,
        markeredgecolor="black",
        markeredgewidth=0.95,
        label="Single-window u2_max",
        zorder=4,
    )
    ax_rank.scatter(
        [xs[5]],
        [all200["rank_conf"]],
        color=COLOR_RED,
        marker="s",
        s=78,
        edgecolors="black",
        linewidths=1.0,
        label="All-200 u2_max (no res.)",
        zorder=5,
    )
    ax_rank.axvline(divider_x, color=COLOR_GRAY, linestyle=":", linewidth=1.3, zorder=2)

    rank_y_offsets = [12, 12, 12, -15, -14]
    for x, r, dy in zip(xs[:5], w_rows, rank_y_offsets):
        is_dip = r["key"] == "win_2_8_u2max"
        ax_rank.annotate(
            f"{r['rank_conf']:.4f}",
            xy=(x, r["rank_conf"]),
            xytext=(0, dy),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=8.8,
            fontweight="bold" if is_dip else "normal",
            color=COLOR_RED if is_dip else fs.INK,
            zorder=6,
        )
    ax_rank.annotate(
        f"{all200['rank_conf']:.4f}",
        xy=(xs[5], all200["rank_conf"]),
        xytext=(0, 12),
        textcoords="offset points",
        ha="center",
        va="center",
        fontsize=9.0,
        fontweight="bold",
        color=COLOR_RED,
        zorder=6,
    )

    ax_rank.set_xlim(-0.58, 5.95)
    ax_rank.set_ylim(0.678, 0.748)
    ax_rank.set_yticks([0.69, 0.71, 0.73])
    ax_rank.set_xticks(xs)
    ax_rank.set_xticklabels([r["label"] for r in all_rows], fontsize=10.8)
    ax_rank.set_xlabel(r"Quantized denoising window ($\hat{t}$ in Å)", fontsize=12.8)
    ax_rank.set_ylabel("Top ranking\nconfidence", fontsize=12.0)
    fs.light_grid(ax_rank, axis="y")
    ax_rank.legend(
        loc="lower left",
        fontsize=9.5,
        handlelength=1.7,
        labelspacing=0.25,
        borderaxespad=0.25,
    )
    fig.align_ylabels([ax_bond, ax_rank])

    return fs.save(fig, out_dir, STEM_SCALING_NOISE)


def draw_trunk_boltz2(data: dict, out_dir: Path) -> list[Path]:
    """Figure 3: Compounding Pairformer drift (AF3 + Boltz-2) and Boltz-2 diffusion token_bias MSE."""
    fig, (ax_drift, ax_b2) = plt.subplots(1, 2, figsize=(13.6, 6.2), gridspec_kw={"width_ratios": [1.05, 1.0]})
    height = fig.get_size_inches()[1]
    fig.subplots_adjust(left=0.075, right=0.985, top=1 - 1.34 / height, bottom=0.135, wspace=0.25)

    subtitle = fs.settings(
        data["gpu_name"],
        None,
        None,
        None,
        f"AF3 L1 (N={data['af3_n_valid']:,}, {data['af3_passes']} passes, {data['af3_blocks']} blks); "
        f"Boltz-2 ({data['b2_passes']} passes, {data['b2_blocks']} blks; "
        f"diffusion step {data['b2_capture_step']}, " + r"$\hat{t}$" + f" = {data['b2_capture_t_hat']:.3f} \u00c5)",
    )
    fs.header(fig, TITLE_TRUNK_BOLTZ2, subtitle)

    # Panel (a): Compounding quantization drift across normalized trunk depth (0..100%).
    arm_styles = {
        "int4_sub_no_ef": {"label": "INT4 (no EF)", "color": COLOR_RED},
        "mxfp8_sub_no_ef": {"label": "MXFP8 (no EF)", "color": COLOR_ORANGE},
        "mxfp8_i4lo_sub_ef": {"label": "MXFP8 + INT4 (sub EF)", "color": COLOR_PRIMARY},
    }

    print(f"[{STEM_TRUNK_BOLTZ2}] Panel (a) Pairformer trunk drift:")
    for arm in DRIFT_ARM_ORDER:
        col = arm_styles[arm]["color"]
        af3 = data["af3_drift"][arm]
        b2 = data["b2_drift"][arm]
        print(
            f"  {arm_styles[arm]['label']:22s}: AF3 final={af3['final_exact_drift']:.4f} (r={af3['final_pearson_r']:.4f}) | "
            f"Boltz-2 final={b2['final_exact_drift']:.4f} (r={b2['final_pearson_r']:.4f})"
        )
        # Subtle per-block sawtooth trace in the background showing real intra-pass compounding.
        ax_drift.plot(af3["blk_x"], af3["blk_y"], color=col, linestyle="-", linewidth=0.80, alpha=0.16, zorder=2)
        ax_drift.plot(b2["blk_x"], b2["blk_y"], color=col, linestyle="--", linewidth=0.85, alpha=0.18, zorder=2)

        # Bold pass-end exact drift trajectory (solid AF3 11 passes, dashed Boltz-2 4 passes).
        ax_drift.plot(
            af3["pass_x"],
            af3["pass_y"],
            color=col,
            linestyle="-",
            marker="o",
            linewidth=2.5,
            markersize=5.6,
            markeredgecolor="black",
            markeredgewidth=0.7,
            zorder=4,
        )
        ax_drift.plot(
            b2["pass_x"],
            b2["pass_y"],
            color=col,
            linestyle="--",
            marker="s",
            linewidth=2.3,
            markersize=6.0,
            markeredgecolor="black",
            markeredgewidth=0.7,
            zorder=4,
        )

    ax_drift.axhline(0.10, color=COLOR_GRAY, linestyle=":", linewidth=1.3, zorder=1)
    af3_ef = data["af3_drift"]["mxfp8_i4lo_sub_ef"]
    b2_ef = data["b2_drift"]["mxfp8_i4lo_sub_ef"]
    ax_drift.annotate(
        f"MXFP8 + INT4 (sub EF): <0.10 final drift\n"
        f"contact r = {af3_ef['final_pearson_r']:.4f} (AF3) / {b2_ef['final_pearson_r']:.4f} (Boltz-2)",
        xy=(88.0, af3_ef["final_exact_drift"]),
        xytext=(21.0, 0.25),
        fontsize=9.5,
        fontweight="bold",
        color=COLOR_PRIMARY,
        ha="left",
        va="center",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.94, "pad": 1.4},
        arrowprops={"arrowstyle": "->", "color": COLOR_PRIMARY, "lw": 1.3, "shrinkA": 2, "shrinkB": 5},
        zorder=6,
    )

    ax_drift.set_xlim(-2.0, 103.5)
    ax_drift.set_ylim(0.0, 2.52)
    ax_drift.set_xticks([0, 20, 40, 60, 80, 100])
    ax_drift.set_yticks([0.0, 0.4, 0.8, 1.2, 1.6, 2.0])
    ax_drift.set_xlabel("Normalized trunk depth (% of total blocks)", fontsize=13.0)
    ax_drift.set_ylabel(r"Relative $L_2$ drift $\|Z_q - Z_{\mathrm{bf16}}\| / \|Z_{\mathrm{bf16}}\|$", fontsize=12.4)
    ax_drift.set_title("(a) Compounding pair-grid drift vs. Pairformer depth", loc="left", pad=10, fontsize=13.5)
    fs.light_grid(ax_drift, axis="y")

    drift_handles = [
        Line2D([0], [0], color=COLOR_RED, lw=2.5, label="INT4 (no EF)"),
        Line2D([0], [0], color=COLOR_ORANGE, lw=2.5, label="MXFP8 (no EF)"),
        Line2D([0], [0], color=COLOR_PRIMARY, lw=2.5, label="MXFP8 + INT4 (sub EF)"),
        Line2D([0], [0], color=fs.INK, lw=2.3, ls="-", marker="o", ms=5.5, label="AF3 L1 (528 blks)"),
        Line2D([0], [0], color=fs.INK, lw=2.3, ls="--", marker="s", ms=5.5, label="Boltz-2 N=1,024 (256 blks)"),
    ]
    ax_drift.legend(
        handles=drift_handles,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.99),
        ncol=2,
        fontsize=9.3,
        handlelength=1.9,
        columnspacing=1.0,
        labelspacing=0.28,
    )

    # Panel (b): Boltz-2 diffusion token_bias MSE grouped log-scale bars (7 bars per target).
    bar_colors = {
        "int2_1x32": COLOR_RED,
        "mxfp4_1x32": COLOR_ORANGE,
        "u2_max_1x32": COLOR_SECONDARY,
        "u2_max_int4_mag_matched": COLOR_RED_LIGHT,
        "u2_max_int4_rand_matched": COLOR_GRAY,
        "u2_max_int4_seq_matched": COLOR_TEAL,
        "u2_max_int4_3d_r12": COLOR_PRIMARY,
    }
    short_labels = {
        "int2_1x32": "INT2",
        "mxfp4_1x32": "MXFP4",
        "u2_max_1x32": "u2_max",
        "u2_max_int4_mag_matched": "LLM |L| (matched)",
        "u2_max_int4_rand_matched": "Random (matched)",
        "u2_max_int4_seq_matched": "u2_max + INT4 (1D seq)",
        "u2_max_int4_3d_r12": "u2_max + INT4 (3D r12)",
    }

    cluster_centers = np.array([0.0, 1.48])
    n_arms = len(BOLTZ2_DIFF_ARM_SPEC)
    bar_w = 0.148
    offsets = (np.arange(n_arms) - (n_arms - 1) / 2.0) * (bar_w * 1.08)
    target_order = ("complex", "smoke_n1024")

    print(f"[{STEM_TRUNK_BOLTZ2}] Panel (b) Boltz-2 diffusion token_bias MSE:")
    for c_idx, t_key in enumerate(target_order):
        td = data["boltz2_diff"][t_key]
        print(
            f"  {t_key:12s} (N={td['n_valid']:4d}, r12={td['r12_tile_frac']*100:.1f}%): "
            f"LLM|L|/3D={td['mag_over_3d_x']:.2f}x, rand/3D={td['rand_over_3d_x']:.2f}x, "
            f"seq/3D={td['seq_over_3d_x']:.2f}x"
        )
        cx = cluster_centers[c_idx]
        xs_c = cx + offsets
        for a_idx, bar in enumerate(td["bars"]):
            print(f"    {bar['key']:28s}: mse={bar['mse']:.8f} (frac={bar['tile_frac']:.4f})")
            ax_b2.bar(
                xs_c[a_idx],
                bar["mse"],
                width=bar_w,
                color=bar_colors[bar["key"]],
                edgecolor="black",
                linewidth=1.15,
                zorder=3,
            )

        # Callout arrow to 3D r12 bar (idx 6) comparing against LLM |L| bar (idx 3).
        y_mag = td["bars"][3]["mse"]
        y_3d = td["bars"][6]["mse"]
        ax_b2.annotate(
            f"{td['mag_over_3d_x']:.1f}\u00d7 drop\nvs LLM |L|",
            xy=(xs_c[6], y_3d * 1.25),
            xytext=(xs_c[6] - 0.08, y_mag * 2.5 if c_idx == 0 else y_mag * 2.4),
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=COLOR_PRIMARY,
            arrowprops={"arrowstyle": "->", "color": COLOR_PRIMARY, "lw": 1.4, "shrinkA": 2, "shrinkB": 3},
            zorder=6,
        )

    ax_b2.set_yscale("log")
    ax_b2.set_xlim(-0.72, 2.22)
    ax_b2.set_ylim(2.5e-5, 6.2e-1)
    ax_b2.set_yticks([1e-4, 1e-3, 1e-2, 1e-1])
    ax_b2.set_xticks(cluster_centers)
    ax_b2.set_xticklabels(
        [
            f"Complex (N={data['boltz2_diff']['complex']['n_valid']})\n"
            f"({data['boltz2_diff']['complex']['r12_tile_frac']*100:.1f}% r12 tiles)",
            f"Synthetic (N={data['boltz2_diff']['smoke_n1024']['n_valid']:,})\n"
            f"({data['boltz2_diff']['smoke_n1024']['r12_tile_frac']*100:.1f}% r12 tiles)",
        ],
        fontsize=11.0,
    )
    ax_b2.set_ylabel("Attention output MSE (log scale)", fontsize=13.0)
    ax_b2.set_title("(b) Boltz-2 diffusion token_bias MSE", loc="left", pad=10, fontsize=13.5)
    fs.light_grid(ax_b2, axis="y")

    b2_handles = [
        Patch(facecolor=bar_colors[k], edgecolor="black", lw=1.1, label=short_labels[k])
        for k, _ in BOLTZ2_DIFF_ARM_SPEC
    ]
    ax_b2.legend(
        handles=b2_handles,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.99),
        ncol=2,
        fontsize=9.1,
        handlelength=1.25,
        columnspacing=0.95,
        labelspacing=0.22,
    )

    return fs.save(fig, out_dir, STEM_TRUNK_BOLTZ2)


def draw_granularity_skew(data: dict, out_dir: Path) -> list[Path]:
    """Figure 4: Diffusion 384-head Lorenz skew and trunk 48-block update + 5-sublayer error."""
    fig = plt.figure(figsize=(13.6, 6.4))
    height = fig.get_size_inches()[1]
    outer = GridSpec(
        1,
        2,
        figure=fig,
        width_ratios=[1.05, 1.0],
        left=0.075,
        right=0.985,
        top=1 - 1.34 / height,
        bottom=0.130,
        wspace=0.25,
    )
    ax_lor = fig.add_subplot(outer[0, 0])
    inner_right = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 1], height_ratios=[1.08, 1.0], hspace=0.44)
    ax_blk = fig.add_subplot(inner_right[0, 0])
    ax_sub = fig.add_subplot(inner_right[1, 0])

    subtitle = fs.settings(
        data["gpu_name"],
        None,
        None,
        None,
        f"AF3: {data['passes']} passes, {data['samples']} samples, {data['steps']} steps (7NU0, R2, L1, 9rvy); "
        f"Boltz-2: {data['b2_passes']} passes (N=1,024)",
    )
    fs.header(fig, TITLE_GRANULARITY_SKEW, subtitle)

    # Panel (a): Diffusion 384-head vs 24-block MSE concentration Lorenz curves.
    ax_lor.plot([0, 100], [0, 100], color=COLOR_GRAY, linestyle=":", linewidth=1.4, label="Uniform (no skew)", zorder=1)

    head_styles = {
        "L1": {"label": "384 heads: L1 (N=1,872)", "color": COLOR_PRIMARY, "ls": "-", "lw": 2.8},
        "R2": {"label": "384 heads: R2 (N=1,012)", "color": COLOR_SECONDARY, "ls": "--", "lw": 2.1},
        "7NU0": {"label": "384 heads: 7NU0 (N=918)", "color": COLOR_TEAL, "ls": "-.", "lw": 2.0},
    }
    print(f"[{STEM_GRANULARITY_SKEW}] Panel (a) 384-head vs 24-block Lorenz:")
    for t in ("L1", "R2", "7NU0"):
        hc = data["head_curves"][t]
        bc = data["block_curves"][t]
        st = head_styles[t]
        print(
            f"  {t:4s}: head top20={hc['top20_pct']:.2f}%, top30={hc['top30_pct']:.2f}%, "
            f"rho_head={hc['spearman_rho']:.4f} | rho_blk24={bc['spearman_rho']:.4f}"
        )
        ax_lor.plot(hc["x_pct"], hc["y_pct"], color=st["color"], linestyle=st["ls"], linewidth=st["lw"], label=st["label"], zorder=4)

    # 24-block Lorenz curve for contrast (L1 bold + 7NU0/R2 light).
    for t in ("7NU0", "R2"):
        bc = data["block_curves"][t]
        ax_lor.plot(bc["x_pct"], bc["y_pct"], color=COLOR_ORANGE, linestyle="--", linewidth=1.2, alpha=0.45, zorder=2)
    bc_l1 = data["block_curves"]["L1"]
    ax_lor.plot(
        bc_l1["x_pct"],
        bc_l1["y_pct"],
        color=COLOR_ORANGE,
        linestyle="-",
        linewidth=2.3,
        marker="s",
        markersize=4.5,
        markevery=3,
        markeredgecolor="black",
        markeredgewidth=0.7,
        label="24 blocks (L1; 7NU0/R2 overlap)",
        zorder=3,
    )

    l1_hc = data["head_curves"]["L1"]
    print(
        f"  Cross-target head J@20%={data['cross_target_jaccard_20_pct']:.2f}%, "
        f"Pearson r={data['cross_target_pearson_min']:.4f}-{data['cross_target_pearson_max']:.4f}; "
        f"Spearman rho: heads={data['head_rho_min']:.2f}-{data['head_rho_max']:.2f}, "
        f"blocks={data['block_rho_min']:.2f}-{data['block_rho_max']:.2f}"
    )

    ax_lor.scatter(
        [20.0, 30.0],
        [l1_hc["top20_pct"], l1_hc["top30_pct"]],
        color=COLOR_PRIMARY,
        s=75,
        edgecolors="black",
        linewidths=1.0,
        zorder=5,
    )
    ax_lor.annotate(
        f"Top 20% heads = {l1_hc['top20_pct']:.1f}% MSE\n"
        f"Top 30% heads = {l1_hc['top30_pct']:.1f}% MSE\n"
        f"Cross-target J@20% = {data['cross_target_jaccard_20_pct']:.1f}% (r = {data['cross_target_pearson_min']:.2f})",
        xy=(20.0, l1_hc["top20_pct"]),
        xytext=(37.0, 62.0),
        fontsize=9.5,
        fontweight="bold",
        color=COLOR_PRIMARY,
        ha="left",
        va="center",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.96, "pad": 1.6},
        arrowprops={"arrowstyle": "->", "color": COLOR_PRIMARY, "lw": 1.4, "shrinkA": 2, "shrinkB": 5},
        zorder=6,
    )
    ax_lor.text(
        52.0,
        37.5,
        f"Online proxy Spearman \u03c1:\n"
        f"  384 heads: {data['head_rho_min']:.2f}\u2013{data['head_rho_max']:.2f}\n"
        f"  24 blocks: {data['block_rho_min']:.2f}\u2013{data['block_rho_max']:.2f}",
        fontsize=9.5,
        color=fs.INK,
        ha="left",
        va="center",
        bbox={"facecolor": "white", "edgecolor": COLOR_GRAY, "linewidth": 0.9, "pad": 3.0},
        zorder=6,
    )

    ax_lor.set_xlim(0, 102)
    ax_lor.set_ylim(0, 104)
    ax_lor.set_xticks([0, 20, 40, 60, 80, 100])
    ax_lor.set_yticks([0, 20, 40, 60, 80, 100])
    ax_lor.set_xlabel("Top ranked slices (%)", fontsize=13.0)
    ax_lor.set_ylabel("Cumulative attention MSE share (%)", fontsize=13.0)
    ax_lor.set_title("(a) Diffusion 384-head vs. 24-block MSE concentration", loc="left", pad=10, fontsize=13.5)
    fs.light_grid(ax_lor, axis="y")
    ax_lor.legend(
        loc="lower right",
        fontsize=9.2,
        handlelength=1.9,
        labelspacing=0.24,
        borderaxespad=0.3,
    )

    # Panel (b) top: Trunk 48-block update skew (AF3 L1 + 9rvy, plus Boltz-2 64 blocks mapped to 0..47).
    tu = data["trunk_updates"]
    x_af3 = np.arange(48, dtype=float)
    x_b2 = np.linspace(0.0, 47.0, 64)

    print(
        f"[{STEM_GRANULARITY_SKEW}] Panel (b) trunk block update skew: "
        f"L1 max/min={tu['l1_spike_x']:.2f}x (b47={tu['af3_l1'][-1]:.4f}), "
        f"9rvy max/min={tu['rvy_spike_x']:.2f}x (b47={tu['af3_9rvy'][-1]:.4f}), "
        f"Boltz-2 max/min={tu['b2_spike_x']:.2f}x (b63={tu['boltz2_n1024'][-1]:.4f}), "
        f"AF3 L1-9rvy r={tu['af3_pearson_r']:.5f}"
    )

    ax_blk.plot(x_af3, tu["af3_9rvy"], color=COLOR_PURPLE, linestyle="-", linewidth=2.1, label=f"AF3 9rvy ({tu['rvy_spike_x']:.0f}\u00d7)", zorder=3)
    ax_blk.plot(x_af3, tu["af3_l1"], color=COLOR_PRIMARY, linestyle="-", linewidth=2.5, label=f"AF3 L1 ({tu['l1_spike_x']:.0f}\u00d7)", zorder=4)
    ax_blk.plot(
        x_b2,
        tu["boltz2_n1024"],
        color=COLOR_ORANGE,
        linestyle="--",
        linewidth=2.0,
        label=f"Boltz-2 64b ({tu['b2_spike_x']:.0f}\u00d7)",
        zorder=3,
    )
    ax_blk.annotate(
        f"Block 47: {tu['l1_spike_x']:.0f}\u00d7\u2013{tu['rvy_spike_x']:.0f}\u00d7 max/min spike\n"
        f"(AF3 cross-target r = {tu['af3_pearson_r']:.4f})",
        xy=(47.0, float(tu["af3_l1"][-1])),
        xytext=(18.5, 2.55),
        fontsize=9.5,
        fontweight="bold",
        color=COLOR_PRIMARY,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "color": COLOR_PRIMARY, "lw": 1.3, "shrinkA": 2, "shrinkB": 4},
        zorder=6,
    )
    ax_blk.set_xlim(-0.8, 48.2)
    ax_blk.set_ylim(0.0, 3.65)
    ax_blk.set_xticks([0, 12, 24, 36, 47])
    ax_blk.set_yticks([0.0, 1.0, 2.0, 3.0])
    ax_blk.set_xlabel("Pairformer block index (AF3 0\u201347; Boltz-2 0\u201363 scaled)", fontsize=11.0)
    ax_blk.set_ylabel("Mean rel.\nupdate norm", fontsize=11.5)
    ax_blk.set_title("(b) Trunk block update skew and 5-sublayer INT4 error", loc="left", pad=8, fontsize=13.5)
    fs.light_grid(ax_blk, axis="y")
    ax_blk.legend(loc="upper left", fontsize=9.2, handlelength=1.7, labelspacing=0.22, borderaxespad=0.25)

    # Panel (b) bottom: 5-sublayer INT4 (no EF) quantization error (AF3 L1 vs Boltz-2 N=1,024).
    sub_rows = data["subop_rows"]
    sx = np.arange(len(sub_rows), dtype=float)
    w = 0.36
    print(
        f"[{STEM_GRANULARITY_SKEW}] Panel (b) 5-sublayer INT4 error "
        f"(pair_transition spike: AF3={data['af3_pt_spike_x']:.2f}x, Boltz-2={data['b2_pt_spike_x']:.2f}x):"
    )
    for r in sub_rows:
        print(f"  {r['key']:16s}: AF3 L1={r['af3_l1']:.5f}, Boltz-2 N=1024={r['boltz2_n1024']:.5f}")

    ax_sub.axvspan(3.52, 4.48, color=COLOR_RED_TINT, alpha=0.50, zorder=1)
    ax_sub.bar(
        sx - w / 2.0,
        [r["af3_l1"] for r in sub_rows],
        width=w * 0.92,
        color=COLOR_PRIMARY,
        edgecolor="black",
        linewidth=1.15,
        zorder=3,
    )
    ax_sub.bar(
        sx + w / 2.0,
        [r["boltz2_n1024"] for r in sub_rows],
        width=w * 0.92,
        color=fs.tint(COLOR_ORANGE, 0.72),
        edgecolor="black",
        linewidth=1.15,
        hatch="///",
        zorder=3,
    )
    ax_sub.annotate(
        f"{data['b2_pt_spike_x']:.1f}\u00d7\u2013{data['af3_pt_spike_x']:.1f}\u00d7 spike\nvs. triangle ops",
        xy=(4.0 - w / 2.0, sub_rows[4]["af3_l1"]),
        xytext=(2.35, 0.105),
        fontsize=9.5,
        fontweight="bold",
        color=COLOR_RED,
        ha="center",
        va="center",
        arrowprops={"arrowstyle": "->", "color": COLOR_RED, "lw": 1.3, "shrinkA": 2, "shrinkB": 4},
        zorder=6,
    )

    ax_sub.set_xlim(-0.55, 4.55)
    ax_sub.set_ylim(0.0, 0.135)
    ax_sub.set_yticks([0.0, 0.05, 0.10])
    ax_sub.set_xticks(sx)
    ax_sub.set_xticklabels([r["label"] for r in sub_rows], fontsize=10.2)
    ax_sub.set_ylabel("Sublayer rel.\nL2 error", fontsize=11.5)
    fs.light_grid(ax_sub, axis="y")

    sub_handles = [
        Patch(facecolor=COLOR_PRIMARY, edgecolor="black", lw=1.1, label="AF3 L1 (INT4 no EF)"),
        Patch(facecolor=fs.tint(COLOR_ORANGE, 0.72), edgecolor="black", lw=1.1, hatch="///", label="Boltz-2 N=1,024 (INT4 no EF)"),
    ]
    ax_sub.legend(loc="upper left", handles=sub_handles, fontsize=9.1, handlelength=1.4, labelspacing=0.22, borderaxespad=0.2)
    fig.align_ylabels([ax_blk, ax_sub])

    return fs.save(fig, out_dir, STEM_GRANULARITY_SKEW)


def render_all(data_root: Path, out_dir: Path) -> list[Path]:
    """Load the three audited Gate 58 JSONs under ``data_root`` and write all four PNG + PDF pairs."""
    root = Path(data_root)
    g58a1 = load_json(root / GATE58A1_REL)
    g58a2 = load_json(root / GATE58A2B3_REL)
    g58c = load_json(root / GATE58C_REL)

    fs.apply()
    paths: list[Path] = []
    paths.extend(draw_selectors_pareto(extract_selectors_pareto(g58a2), out_dir))
    paths.extend(draw_scaling_noise(extract_scaling_noise(g58a1, g58a2, g58c), out_dir))
    paths.extend(draw_trunk_boltz2(extract_trunk_boltz2(g58a1, g58c), out_dir))
    paths.extend(draw_granularity_skew(extract_granularity_skew(g58a1, g58a2, g58c), out_dir))
    return paths


def main(argv: list[str] | None = None) -> list[Path]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="directory containing gate58-motivation-adaptive JSON files (default: %(default)s)",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="output directory for PNG and header-free PDF files (default: %(default)s)",
    )
    args = ap.parse_args(argv)
    return render_all(args.data_root, args.out_dir)


if __name__ == "__main__":
    main()
