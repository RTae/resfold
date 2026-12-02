"""Plot AF3 pair-table 2D outlier heatmaps and LLM quantization baselines.

Reads the audited pair Z/L anatomy + baseline JSON (default
``autoresearch/gate59-outlier-anatomy/pair_zl_outlier_29249.json``) and the
contiguous 2D slice JSON (default
``autoresearch/gate59-outlier-anatomy/pair_zl_surfaces_29320.json``), and writes
two 300 dpi PNG + header-free PDF pairs using ``figstyle.py``:

1. ``fig-pair-zl-outlier-surfaces``: 1x2 2D heatmaps for Trunk Z ``|Z|``
   (64 pair cols x 128 channels, log-scaled) and Diffusion L signed logits
   (64x64 local+global contact contrast, diverging around 0).
2. ``fig-pair-zl-outlier-baselines``: 1x2 bar charts comparing standard LLM
   quantization baselines against split-mantissa on Trunk Z (528-block L1 drift)
   and Diffusion L (step 180 L1 attention MSE).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import figstyle as fs  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm, TwoSlopeNorm  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUTLIER_JSON = REPO / "autoresearch" / "gate59-outlier-anatomy" / "pair_zl_outlier_29249.json"
DEFAULT_SURFACES_JSON = REPO / "autoresearch" / "gate59-outlier-anatomy" / "pair_zl_surfaces_29320.json"
DEFAULT_SURFACES_OPTION_B_JSON = REPO / "autoresearch" / "gate59-outlier-anatomy" / "pair_zl_surfaces_29336.json"
DEFAULT_OUT_DIR = REPO / "autoresearch" / "gate59-outlier-anatomy"

STEM_TRUNK_OUTLIERS = "fig-af3-trunk-outliers"
STEM_DIFFUSION_OUTLIERS = "fig-af3-diffusion-outliers"
STEM_SURFACES = "fig-pair-zl-outlier-surfaces"
STEM_BASELINES = "fig-pair-zl-outlier-baselines"
STEM_OPTION_A = "fig-pair-zl-outlier-optionA"
STEM_OPTION_B = "fig-pair-zl-outlier-optionB"

TITLE_TRUNK_OUTLIERS = "AlphaFold 3 Trunk Outliers"
TITLE_DIFFUSION_OUTLIERS = "AlphaFold 3 Diffusion Outliers"
TITLE_SURFACES = "2D outlier maps of AF3 pair tables"
TITLE_BASELINES = "LLM Quantization Test on AlphaFold 3"

# Fixed series colors drawn exclusively from fs.PALETTE.
COLOR_OURS = fs.PALETTE["blue_main"]
COLOR_OURS_ALT = fs.PALETTE["blue_secondary"]
COLOR_RED = fs.PALETTE["red_strong"]
COLOR_ORANGE = fs.PALETTE["orange"]
COLOR_GRAY = fs.PALETTE["gray"]
COLOR_DARK = fs.PALETTE["dark"]
COLOR_NEUTRAL = fs.PALETTE["neutral"]

TRUNK_DRIFT_BAR_SPEC: tuple[tuple[str, str, str], ...] = (
    ("int4_plain", "Plain", "int4"),
    ("int4_per_channel", "KIVI\nper-ch", "int4"),
    ("int4_hadamard", "QuaRot\nHad.", "int4"),
    ("int4_sparse_abs_5pct", "Sparse\n5%", "int4"),
    ("mxfp8_plain", "Plain", "mxfp8"),
    ("mxfp8_per_channel", "KIVI\nper-ch", "mxfp8"),
    ("mxfp8_hadamard", "QuaRot\nHad.", "mxfp8"),
    ("mxfp8_sparse_abs_1pct", "Sparse\n1%", "mxfp8"),
    ("mxfp8_sparse_abs_5pct", "Sparse\n5%", "mxfp8"),
    ("mxfp8_int4_ef", "MXFP8 GPU +\nINT4 CPU", "ours"),
)

DIFFUSION_BAR_SPEC: tuple[tuple[str, str, str], ...] = (
    ("int4_plain", "Plain", "int4"),
    ("int4_hadamard_32", "QuaRot\nHad.", "int4"),
    ("mxfp4_plain", "Plain", "mxfp4"),
    ("mxfp4_hadamard_32", "QuaRot\nHad.", "mxfp4"),
    ("mxfp4_sparse_abs_1pct", "Sparse\n1% |L|", "mxfp4"),
    ("mxfp4_sparse_abs_5pct", "Sparse\n5% |L|", "mxfp4"),
    ("u2_max_plain", "Plain", "bit2"),
    ("u2_max_sparse_abs_1pct", "Sparse\n1% |L|", "bit2"),
    ("u2_max_sparse_abs_5pct", "Sparse\n5% |L|", "bit2"),
    ("u2_max_3d_int4_15pct", "15% 3D", "ours"),
    ("u2_max_3d_int4_25pct", "25% 3D", "ours"),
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


def _require_finite_array(
    values: object,
    name: str,
    *,
    ndim: int = 1,
    expected_shape: tuple[int, ...] | None = None,
    non_negative: bool = False,
    positive: bool = False,
) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != ndim or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty {ndim}D array, got shape {arr.shape}")
    if expected_shape is not None and arr.shape != expected_shape:
        raise ValueError(f"{name} expected shape {expected_shape}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    if positive and np.any(arr <= 0.0):
        raise ValueError(f"{name} contains non-positive values")
    if non_negative and np.any(arr < 0.0):
        raise ValueError(f"{name} contains negative values")
    return arr


def _require_finite_scalar(value: object, name: str, *, positive: bool = False) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} is non-finite: {value!r}")
    if positive and val <= 0.0:
        raise ValueError(f"{name} must be positive, got {val}")
    return val


def extract_surfaces_data(outlier_doc: dict, surfaces_doc: dict, target: str = "L1") -> dict:
    """Extract and validate 3D surface arrays plus cross-checked anatomy statistics."""
    if "gpu_name" not in outlier_doc or "gpu_name" not in surfaces_doc:
        raise ValueError("missing top-level gpu_name")
    gpu_outlier = _short_gpu_name(str(outlier_doc["gpu_name"]))
    gpu_surfaces = _short_gpu_name(str(surfaces_doc["gpu_name"]))
    if gpu_outlier != gpu_surfaces:
        raise ValueError(f"GPU mismatch between outlier ({gpu_outlier}) and surfaces ({gpu_surfaces}) JSONs")

    o_targets = outlier_doc.get("targets")
    s_targets = surfaces_doc.get("targets")
    if not isinstance(o_targets, dict) or target not in o_targets:
        raise ValueError(f"missing target {target!r} in outlier JSON")
    if not isinstance(s_targets, dict) or target not in s_targets:
        raise ValueError(f"missing target {target!r} in surfaces JSON")

    ot = o_targets[target]
    st = s_targets[target]

    n_valid_o = int(ot["valid_tokens"])
    n_valid_s = int(st["valid_tokens"])
    if n_valid_o != n_valid_s:
        raise ValueError(f"valid_tokens mismatch for {target}: outlier={n_valid_o}, surfaces={n_valid_s}")

    # Cross-check snapshot pass/block and within-channel spike ratio from outlier JSON.
    part_a_z = ot.get("part_a_trunk_z")
    if not isinstance(part_a_z, dict) or "snapshots" not in part_a_z or "p10_b47" not in part_a_z["snapshots"]:
        raise ValueError(f"{target} outlier JSON missing part_a_trunk_z.snapshots.p10_b47")
    snap = part_a_z["snapshots"]["p10_b47"]
    snap_pass = int(snap["pass"])
    snap_block = int(snap["block"])
    total_blocks = (snap_pass + 1) * (snap_block + 1)
    within_med = _require_finite_scalar(snap["within_ch_max_over_p50_med"], "within_ch_max_over_p50_med", positive=True)
    within_max = _require_finite_scalar(snap["within_ch_max_over_p50_max"], "within_ch_max_over_p50_max", positive=True)

    # Panel (a): Trunk Z contiguous 64x128 |Z| slice.
    z_surfaces = st.get("z_surfaces")
    if not isinstance(z_surfaces, dict) or "z_mid_local_64x128" not in z_surfaces:
        raise ValueError(f"{target} surfaces JSON missing z_surfaces.z_mid_local_64x128")
    n_channels = int(z_surfaces["n_channels"])
    zm = z_surfaces["z_mid_local_64x128"]
    row_idx = int(zm["row_idx"])
    col_indices = _require_finite_array(zm["col_indices"], "z_mid_local_64x128.col_indices", ndim=1)
    col_indices_int = np.asarray(col_indices, dtype=int)
    abs_z = _require_finite_array(
        zm["abs_z"],
        "z_mid_local_64x128.abs_z",
        ndim=2,
        expected_shape=(col_indices_int.size, n_channels),
        non_negative=True,
    )
    z_slice_max = float(np.max(abs_z))
    z_slice_med = float(np.median(abs_z))
    if z_slice_max <= 0.0:
        raise ValueError("z_mid_local_64x128.abs_z max must be positive")
    peak_row_pos, peak_ch = np.unravel_index(int(np.argmax(abs_z)), abs_z.shape)
    z_peak_col = int(col_indices_int[peak_row_pos])
    diag_matches = np.where(col_indices_int == row_idx)[0]
    diag_row_pos = int(diag_matches[0]) if diag_matches.size > 0 else int(peak_row_pos)

    # Cross-check diffusion step, t_hat, and outlier detector audit from outlier JSON.
    part_a_l = ot.get("part_a_diffusion_l")
    if not isinstance(part_a_l, dict):
        raise ValueError(f"{target} outlier JSON missing part_a_diffusion_l")
    diff_step_o = int(part_a_l["step"])
    diff_t_hat_o = _require_finite_scalar(part_a_l["t_hat"], "outlier.part_a_diffusion_l.t_hat", positive=True)
    diff_step_s = int(st["step"])
    diff_t_hat_s = _require_finite_scalar(st["t_hat"], "surfaces.t_hat", positive=True)
    if diff_step_o != diff_step_s or abs(diff_t_hat_o - diff_t_hat_s) > 1e-4:
        raise ValueError(
            f"diffusion step/t_hat mismatch: outlier=({diff_step_o}, {diff_t_hat_o}), "
            f"surfaces=({diff_step_s}, {diff_t_hat_s})"
        )

    audit_groups = (part_a_l.get("abs_l_outlier_detector_audit") or {}).get("groups")
    if not isinstance(audit_groups, dict):
        raise ValueError(f"{target} outlier JSON missing abs_l_outlier_detector_audit.groups")
    for req_grp in ("top_1pct_abs_L", "contact_12A"):
        if req_grp not in audit_groups:
            raise ValueError(f"abs_l_outlier_detector_audit.groups missing {req_grp!r}")
    top1 = audit_groups["top_1pct_abs_L"]
    ct_grp = audit_groups["contact_12A"]
    top1_neg_pct = _require_finite_scalar(top1["frac_negative"], "top1.frac_negative") * 100.0
    top1_dist_pct = _require_finite_scalar(top1["frac_distant_gt12A"], "top1.frac_distant_gt12A") * 100.0
    contact_pair_pct = _require_finite_scalar(ct_grp["elem_frac"], "contact.elem_frac", positive=True) * 100.0
    contact_mass_pct = _require_finite_scalar(ct_grp["share_of_total_softmax_mass"], "contact.mass") * 100.0

    # Panel (b): Diffusion L contact-contrast wide 64x64 signed L surface.
    l_surfaces = st.get("l_surfaces")
    if not isinstance(l_surfaces, dict) or "head_contact_contrast" not in l_surfaces:
        raise ValueError(f"{target} surfaces JSON missing l_surfaces.head_contact_contrast")
    hcc = l_surfaces["head_contact_contrast"]
    if "wide_64x64" not in hcc:
        raise ValueError(f"{target} head_contact_contrast missing wide_64x64")
    wide = hcc["wide_64x64"]
    local_count = int(wide["local_count"])
    global_count = int(wide["global_count"])
    total_side = local_count + global_count
    signed_l = _require_finite_array(
        wide["signed_l"],
        "head_contact_contrast.wide_64x64.signed_l",
        ndim=2,
        expected_shape=(total_side, total_side),
    )
    l_min = float(np.min(signed_l))
    l_max = float(np.max(signed_l))
    if not (l_min < 0.0 < l_max):
        raise ValueError(f"signed_l must span negative and positive values, got [{l_min}, {l_max}]")
    peak_l_q, peak_l_k = np.unravel_index(int(np.argmax(signed_l)), signed_l.shape)

    return {
        "target": target,
        "gpu_name": gpu_surfaces,
        "n_valid": n_valid_s,
        "snap_pass": snap_pass,
        "snap_block": snap_block,
        "total_blocks": total_blocks,
        "diff_step": diff_step_s,
        "diff_t_hat": diff_t_hat_s,
        "z_surface": {
            "abs_z": abs_z,
            "row_idx": row_idx,
            "col_indices": col_indices_int,
            "diag_row_pos": diag_row_pos,
            "n_channels": n_channels,
            "slice_max": z_slice_max,
            "slice_med": z_slice_med,
            "peak_col": z_peak_col,
            "peak_ch": int(peak_ch),
            "within_med": within_med,
            "within_max": within_max,
        },
        "l_surface": {
            "signed_l": signed_l,
            "block_idx": int(hcc["block_idx"]),
            "head_idx": int(hcc["head_idx"]),
            "local_count": local_count,
            "global_count": global_count,
            "l_min": l_min,
            "l_max": l_max,
            "peak_q": int(peak_l_q),
            "peak_k": int(peak_l_k),
            "contact_pair_pct": contact_pair_pct,
            "contact_mass_pct": contact_mass_pct,
            "top1_neg_pct": top1_neg_pct,
            "top1_dist_pct": top1_dist_pct,
        },
    }


def extract_baselines_data(outlier_doc: dict, target: str = "L1") -> dict:
    """Extract and validate Trunk Z drift and Diffusion L MSE LLM baselines."""
    if "gpu_name" not in outlier_doc:
        raise ValueError("missing top-level gpu_name")
    gpu_name = _short_gpu_name(str(outlier_doc["gpu_name"]))
    targets = outlier_doc.get("targets")
    if not isinstance(targets, dict) or target not in targets:
        raise ValueError(f"missing target {target!r} in JSON")

    t_doc = targets[target]
    n_valid = int(t_doc["valid_tokens"])
    passes = int(outlier_doc["num_recycles"]) + 1
    if passes <= 0:
        raise ValueError(f"invalid trunk pass count: {passes}")

    # Trunk Z 528-block drift baselines.
    part_b_z = t_doc.get("part_b_trunk_z_drift")
    if not isinstance(part_b_z, dict):
        raise ValueError(f"{target} missing part_b_trunk_z_drift")

    trunk_bars: list[dict] = []
    trunk_by_key: dict[str, dict] = {}
    total_blocks_set: set[int] = set()
    for key, label, family in TRUNK_DRIFT_BAR_SPEC:
        if key not in part_b_z:
            raise ValueError(f"{target} part_b_trunk_z_drift missing arm {key!r}")
        row = part_b_z[key]
        drift = _require_finite_scalar(row["final_drift_rel_l2"], f"{key}.final_drift_rel_l2", positive=True)
        pearson_r = _require_finite_scalar(row["final_dgram12_pearson_r"], f"{key}.final_dgram12_pearson_r")
        jaccard = _require_finite_scalar(row["final_dgram12_pair_jaccard"], f"{key}.final_dgram12_pair_jaccard")
        pass_trace = row.get("pass_trace") or []
        blk_trace = row.get("block_drift_trace") or []
        if len(pass_trace) != passes:
            raise ValueError(f"{key} pass_trace length {len(pass_trace)} != expected passes {passes}")
        if not blk_trace:
            raise ValueError(f"{key} missing block_drift_trace")
        total_blocks_set.add(int(blk_trace[-1]["global_block"]) + 1)
        entry = {
            "key": key,
            "label": label,
            "family": family,
            "drift": drift,
            "pearson_r": pearson_r,
            "jaccard": jaccard,
        }
        trunk_bars.append(entry)
        trunk_by_key[key] = entry

    if len(total_blocks_set) != 1:
        raise ValueError(f"inconsistent trunk total_blocks across arms: {sorted(total_blocks_set)}")
    total_blocks = next(iter(total_blocks_set))

    # Diffusion L baselines at step 180.
    part_b_l = t_doc.get("part_b_diffusion_l")
    if not isinstance(part_b_l, dict) or "baselines" not in part_b_l:
        raise ValueError(f"{target} missing part_b_diffusion_l.baselines")
    diff_step = int(part_b_l["step"])
    diff_t_hat = _require_finite_scalar(part_b_l["t_hat"], "part_b_diffusion_l.t_hat", positive=True)

    part_a_l = t_doc.get("part_a_diffusion_l")
    if isinstance(part_a_l, dict):
        a_step = int(part_a_l["step"])
        a_t_hat = _require_finite_scalar(part_a_l["t_hat"], "part_a_diffusion_l.t_hat", positive=True)
        if a_step != diff_step or abs(a_t_hat - diff_t_hat) > 1e-4:
            raise ValueError(
                f"diffusion step/t_hat mismatch between part_a ({a_step}, {a_t_hat}) and part_b ({diff_step}, {diff_t_hat})"
            )

    baselines = part_b_l["baselines"]
    diff_bars: list[dict] = []
    diff_by_key: dict[str, dict] = {}
    for key, label, family in DIFFUSION_BAR_SPEC:
        if key not in baselines:
            raise ValueError(f"{target} part_b_diffusion_l.baselines missing {key!r}")
        row = baselines[key]
        mse = _require_finite_scalar(row["mean_attn_mse"], f"{key}.mean_attn_mse", positive=True)
        peak_mae = _require_finite_scalar(row["mean_peak_logit_mae"], f"{key}.mean_peak_logit_mae")
        keep_frac = _require_finite_scalar(row["mean_keep_frac"], f"{key}.mean_keep_frac")
        entry = {
            "key": key,
            "label": label,
            "family": family,
            "mse": mse,
            "peak_mae": peak_mae,
            "keep_frac": keep_frac,
        }
        diff_bars.append(entry)
        diff_by_key[key] = entry

    quarot_vs_int4_x = diff_by_key["int4_hadamard_32"]["mse"] / diff_by_key["int4_plain"]["mse"]
    sparse_ratios = [
        row["mse"] / diff_by_key["u2_max_3d_int4_25pct"]["mse"]
        for row in diff_bars
        if "_sparse_abs_" in row["key"]
    ]
    sparse_min_vs_ours25_x = min(sparse_ratios)
    sparse_max_vs_ours25_x = max(sparse_ratios)
    ours_max_peak_mae = max(
        diff_by_key["u2_max_3d_int4_15pct"]["peak_mae"],
        diff_by_key["u2_max_3d_int4_25pct"]["peak_mae"],
    )

    return {
        "target": target,
        "gpu_name": gpu_name,
        "n_valid": n_valid,
        "passes": passes,
        "total_blocks": total_blocks,
        "diff_step": diff_step,
        "diff_t_hat": diff_t_hat,
        "trunk": {
            "bars": trunk_bars,
            "by_key": trunk_by_key,
        },
        "diffusion": {
            "bars": diff_bars,
            "by_key": diff_by_key,
            "quarot_vs_int4_x": quarot_vs_int4_x,
            "sparse_min_vs_ours25_x": sparse_min_vs_ours25_x,
            "sparse_max_vs_ours25_x": sparse_max_vs_ours25_x,
            "ours_max_peak_mae": ours_max_peak_mae,
        },
    }


def _style_heatmap_axes(ax) -> None:
    """Apply crisp 4-sided 1.3 pt borders for 2D heatmap panels."""
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.3)
        spine.set_edgecolor("black")
    ax.tick_params(axis="both", labelsize=10.5, width=1.3, length=4.5)


def build_surfaces_figure(data: dict) -> tuple[plt.Figure, dict[str, plt.Axes]]:
    """Build Figure 1: 1x2 2D outlier heatmaps for Trunk Z |Z| and Diffusion signed L."""
    fs.apply()

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.6, 6.2))
    height = fig.get_size_inches()[1]
    fig.subplots_adjust(
        left=0.095,
        right=0.955,
        top=1 - 1.24 / height,
        bottom=0.225,
        wspace=0.28,
    )

    zs = data["z_surface"]
    ls = data["l_surface"]

    subtitle = fs.settings(
        data["gpu_name"],
        None,
        None,
        None,
        f"AF3 {data['target']} (N={data['n_valid']:,}), pass {data['snap_pass']} block {data['snap_block']} "
        f"(row {zs['row_idx']}) and diffusion step {data['diff_step']} "
        + r"($\hat{t} = $"
        + f"{data['diff_t_hat']:.2f} \u00c5)",
    )
    fs.header(fig, TITLE_SURFACES, subtitle)

    # ------------------------------------------------------------------
    # Panel (a): Trunk |Z| 2D heatmap (64 pair cols x 128 channels, log norm).
    # ------------------------------------------------------------------
    abs_z = zs["abs_z"]
    cols = zs["col_indices"]
    n_rows, n_ch = abs_z.shape
    diag_pos = zs["diag_row_pos"]

    print(
        f"[{STEM_SURFACES}] Panel (a) trunk Z 2D map (row {zs['row_idx']}, cols {cols[0]}-{cols[-1]}): "
        f"shape={abs_z.shape}, slice_max={zs['slice_max']:.1f} (at col={zs['peak_col']}, ch={zs['peak_ch']}), "
        f"slice_med={zs['slice_med']:.2f}, within_ch_max/p50={zs['within_med']:.1f}x-{zs['within_max']:.1f}x"
    )

    base_cmap_a = plt.get_cmap("RdYlBu_r")
    cmap_a = base_cmap_a.with_extremes(bad=base_cmap_a(0.0), under=base_cmap_a(0.0))

    im_a = ax_a.imshow(
        abs_z,
        aspect="auto",
        origin="upper",
        cmap=cmap_a,
        norm=LogNorm(vmin=1.0, vmax=zs["slice_max"]),
        interpolation="nearest",
    )
    _style_heatmap_axes(ax_a)

    ax_a.set_xticks([0, 32, 64, 96, n_ch - 1])
    y_tick_pos = [0, n_rows // 4, diag_pos, (3 * n_rows) // 4, n_rows - 1]
    y_tick_lbls = [
        f"{int(cols[pos])}\n(diag)" if pos == diag_pos else str(int(cols[pos]))
        for pos in y_tick_pos
    ]
    ax_a.set_yticks(y_tick_pos)
    ax_a.set_yticklabels(y_tick_lbls)
    for tick_lbl, pos in zip(ax_a.get_yticklabels(), y_tick_pos):
        if pos == diag_pos:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(COLOR_RED)

    ax_a.set_xlabel(f"Channel (0\u2013{n_ch - 1})", fontsize=11.5)
    ax_a.set_ylabel(f"Pair col j (row {zs['row_idx']}, cols {cols[0]}\u2013{cols[-1]})", fontsize=11.0, labelpad=6)
    ax_a.set_title(
        f"(a) Trunk Z |Z| map (row {zs['row_idx']}, cols {cols[0]}\u2013{cols[-1]})",
        loc="left",
        pad=10,
        fontsize=12.4,
    )

    ann_a = ax_a.annotate(
        f"Horizontal 3D-contact wall (j={zs['row_idx']}, max {zs['slice_max']:,.0f} vs med {zs['slice_med']:.1f})\n"
        f"Spans all {n_ch} channels (90\u00b0 rotated from LLM vertical stripes)",
        xy=(n_ch * 0.50, float(diag_pos) + 1.0),
        xytext=(n_ch * 0.50, float(n_rows) * 0.80),
        fontsize=8.6,
        fontweight="bold",
        color=COLOR_RED,
        ha="center",
        va="center",
        bbox={"facecolor": "white", "edgecolor": COLOR_RED, "linewidth": 0.9, "alpha": 0.94, "pad": 2.4},
        arrowprops={"arrowstyle": "->", "color": COLOR_RED, "lw": 1.6, "shrinkA": 2, "shrinkB": 3},
        zorder=6,
    )
    ann_a.arrow_patch.set_path_effects([pe.withStroke(linewidth=3.2, foreground="white")])

    cbar_a = fig.colorbar(im_a, ax=ax_a, fraction=0.048, pad=0.025)
    cbar_a_ticks = [t for t in (1, 10, 100, 1000, 3000) if t <= zs["slice_max"]]
    cbar_a.set_ticks(cbar_a_ticks)
    cbar_a.set_ticklabels([str(t) for t in cbar_a_ticks])
    cbar_a.ax.minorticks_off()
    cbar_a.ax.tick_params(labelsize=9.8, width=1.1, length=3.5)
    cbar_a.set_label("|Z|", fontsize=11.0, labelpad=4)
    cbar_a.outline.set_linewidth(1.1)

    ax_a.text(
        0.50,
        -0.215,
        f"Trunk Z: horizontal contact bands (all {n_ch} ch)",
        transform=ax_a.transAxes,
        fontsize=10.6,
        fontweight="bold",
        color="black",
        ha="center",
        va="top",
    )
    ax_a.text(
        0.50,
        -0.285,
        f"Cannot migrate (i,j) into W; per-pair 4b still drifts over {data['total_blocks']} writes",
        transform=ax_a.transAxes,
        fontsize=9.5,
        fontweight="bold",
        color=COLOR_RED,
        ha="center",
        va="top",
    )

    # ------------------------------------------------------------------
    # Panel (b): Diffusion signed L 2D heatmap (64x64 local + global).
    # ------------------------------------------------------------------
    signed_l = ls["signed_l"]
    side = signed_l.shape[0]
    local_n = ls["local_count"]
    div_lim = max(21.0, float(math.ceil(max(abs(ls["l_min"]), abs(ls["l_max"])))))
    l_norm = TwoSlopeNorm(vmin=-div_lim, vcenter=0.0, vmax=div_lim)

    print(
        f"[{STEM_SURFACES}] Panel (b) diffusion L 2D map (b{ls['block_idx']}h{ls['head_idx']}, "
        f"{local_n} local + {ls['global_count']} global): shape={signed_l.shape}, "
        f"min={ls['l_min']:.2f}, max={ls['l_max']:.2f}, "
        f"contacts_mass={ls['contact_mass_pct']:.1f}%, "
        f"top1_abs_L=({ls['top1_neg_pct']:.1f}% neg, {ls['top1_dist_pct']:.1f}% distant)"
    )

    im_b = ax_b.imshow(
        signed_l,
        aspect="auto",
        origin="upper",
        cmap="RdBu_r",
        norm=l_norm,
        interpolation="nearest",
    )
    _style_heatmap_axes(ax_b)

    split_pos = float(local_n) - 0.5
    ax_b.axvline(split_pos, color=COLOR_DARK, ls="--", lw=1.35, zorder=4)
    ax_b.axhline(split_pos, color=COLOR_DARK, ls="--", lw=1.35, zorder=4)

    ticks_b = [0, local_n // 2 - 1, local_n - 1, local_n + ls["global_count"] // 2 - 1, side - 1]
    ax_b.set_xticks(ticks_b)
    ax_b.set_yticks(ticks_b)
    ax_b.set_xlabel(
        f"Key token (0\u2013{local_n - 1} local | {local_n}\u2013{side - 1} global)",
        fontsize=11.0,
    )
    ax_b.set_ylabel(
        f"Query token (0\u2013{local_n - 1} local | {local_n}\u2013{side - 1} global)",
        fontsize=11.0,
    )
    ax_b.set_title(
        f"(b) Diffusion L signed map (b{ls['block_idx']}h{ls['head_idx']}, {local_n} local + {ls['global_count']} global)",
        loc="left",
        pad=10,
        fontsize=12.4,
    )

    ann_b = ax_b.annotate(
        f"3D contacts ({ls['l_max']:+.1f}):\n{ls['contact_mass_pct']:.1f}% softmax mass",
        xy=(float(ls["peak_k"]) + 1.5, float(ls["peak_q"])),
        xytext=(float(local_n) + ls["global_count"] * 0.50, float(local_n) * 0.36),
        fontsize=8.6,
        fontweight="bold",
        color=COLOR_RED,
        ha="center",
        va="center",
        bbox={"facecolor": "white", "edgecolor": COLOR_RED, "linewidth": 0.9, "alpha": 0.95, "pad": 2.3},
        arrowprops={"arrowstyle": "->", "color": COLOR_RED, "lw": 1.6, "shrinkA": 2, "shrinkB": 3},
        zorder=6,
    )
    ann_b.arrow_patch.set_path_effects([pe.withStroke(linewidth=3.2, foreground="white")])

    l_min_str = f"\u2212{abs(ls['l_min']):.1f}"
    ax_b.text(
        float(local_n) * 0.50,
        float(local_n) + ls["global_count"] * 0.74,
        f"Distant ({l_min_str}): exp \u2248 0,\nyet {ls['top1_neg_pct']:.1f}% of top |L|",
        fontsize=8.6,
        fontweight="bold",
        color=COLOR_OURS,
        ha="center",
        va="center",
        bbox={"facecolor": "white", "edgecolor": COLOR_OURS, "linewidth": 0.9, "alpha": 0.95, "pad": 2.3},
        zorder=6,
    )

    cbar_b = fig.colorbar(im_b, ax=ax_b, fraction=0.048, pad=0.025)
    cbar_b_ticks = [-20, -10, 0, 10, 20]
    cbar_b.set_ticks(cbar_b_ticks)
    cbar_b.set_ticklabels(["\u221220", "\u221210", "0", "+10", "+20"])
    cbar_b.ax.tick_params(labelsize=9.8, width=1.1, length=3.5)
    cbar_b.set_label("Signed L", fontsize=11.0, labelpad=4)
    cbar_b.outline.set_linewidth(1.1)

    ax_b.text(
        0.50,
        -0.215,
        "Diffusion L: positive peaks vs negative zeros",
        transform=ax_b.transAxes,
        fontsize=10.6,
        fontweight="bold",
        color="black",
        ha="center",
        va="top",
    )
    ax_b.text(
        0.50,
        -0.285,
        f"Not channel outliers: |L| protects useless {l_min_str} zeros, misses {ls['l_max']:+.1f} peaks",
        transform=ax_b.transAxes,
        fontsize=9.5,
        fontweight="bold",
        color=COLOR_RED,
        ha="center",
        va="top",
    )

    return fig, {"a": ax_a, "b": ax_b}


def _fmt_drift_label(val: float) -> str:
    return f"{val:.3f}" if val < 0.1 else f"{val:.2f}"


def _fmt_mse_label(val: float) -> str:
    return f"{val:.5f}" if val < 0.002 else f"{val:.4f}"


def build_baselines_figure(data: dict) -> tuple[plt.Figure, dict[str, plt.Axes]]:
    """Build 1x2 bar chart comparing LLM quantization baselines on Trunk Z and Diffusion L."""
    fs.apply()

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14.2, 5.5))
    height = fig.get_size_inches()[1]
    fig.subplots_adjust(
        left=0.068,
        right=0.985,
        top=1 - 1.24 / height,
        bottom=0.205,
        wspace=0.21,
    )

    subtitle = fs.settings(
        data["gpu_name"],
        None,
        None,
        None,
        f"AF3 {data['target']} (N={data['n_valid']:,}), {data['passes']} trunk passes "
        f"({data['total_blocks']} blocks) and diffusion step {data['diff_step']} "
        + r"($\hat{t} = $"
        + f"{data['diff_t_hat']:.2f} \u00c5)",
    )
    fs.header(fig, TITLE_BASELINES, subtitle)

    # ------------------------------------------------------------------
    # Panel (a): Trunk Z 528-block LLM baselines (L1 final relative L2 drift).
    # ------------------------------------------------------------------
    tr = data["trunk"]
    b_bars = tr["bars"]
    b_by_key = tr["by_key"]

    b_positions = np.array([0.0, 1.0, 2.0, 3.0, 4.35, 5.35, 6.35, 7.35, 8.35, 9.85], dtype=float)
    b_family_colors = {
        "int4": COLOR_RED,
        "mxfp8": COLOR_ORANGE,
        "ours": COLOR_OURS,
    }
    b_heights = [row["drift"] for row in b_bars]
    b_colors = [b_family_colors[row["family"]] for row in b_bars]

    print(f"[{STEM_BASELINES}] Panel (a) trunk Z {data['total_blocks']}-block drift ({data['target']}):")
    for row in b_bars:
        print(
            f"  {row['key']:24s}: drift={row['drift']:.5f}, r={row['pearson_r']:.5f}, "
            f"jaccard={row['jaccard']:.5f}"
        )

    ax_a.bar(
        b_positions,
        b_heights,
        width=0.72,
        color=b_colors,
        edgecolor="black",
        linewidth=1.15,
        zorder=3,
    )

    for xpos, row in zip(b_positions, b_bars):
        is_ours = row["family"] == "ours"
        ax_a.text(
            xpos,
            row["drift"] * 1.15,
            _fmt_drift_label(row["drift"]),
            fontsize=8.6 if not is_ours else 9.0,
            fontweight="bold" if is_ours or row["key"] == "int4_per_channel" else "normal",
            color=COLOR_OURS if is_ours else (COLOR_RED if row["key"] == "int4_per_channel" else fs.INK),
            ha="center",
            va="bottom",
            zorder=5,
        )

    kivi_drift = b_by_key["int4_per_channel"]["drift"]
    sp1_drift = b_by_key["mxfp8_sparse_abs_1pct"]["drift"]
    plain_mxfp8_drift = b_by_key["mxfp8_plain"]["drift"]
    ours_z = b_by_key["mxfp8_int4_ef"]

    ax_a.annotate(
        f"KIVI explodes ({kivi_drift:.2f});\n1% sparse gives 0 gain ({sp1_drift:.2f} vs {plain_mxfp8_drift:.2f})",
        xy=(1.36, kivi_drift * 0.92),
        xytext=(2.55, 5.2),
        fontsize=8.9,
        fontweight="bold",
        color=COLOR_RED,
        ha="left",
        va="center",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.90, "pad": 1.3},
        arrowprops={"arrowstyle": "->", "color": COLOR_RED, "lw": 1.3, "shrinkA": 2, "shrinkB": 4},
        zorder=6,
    )

    ax_a.annotate(
        f"Ours: {ours_z['drift']:.3f} (r = {ours_z['pearson_r']:.4f})",
        xy=(9.85, ours_z["drift"] * 1.95),
        xytext=(10.35, 1.38),
        fontsize=9.1,
        fontweight="bold",
        color=COLOR_OURS,
        ha="right",
        va="center",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.90, "pad": 1.3},
        arrowprops={"arrowstyle": "->", "color": COLOR_OURS, "lw": 1.4, "shrinkA": 2, "shrinkB": 4},
        zorder=6,
    )

    ax_a.set_yscale("log")
    ax_a.set_xlim(-0.65, 10.85)
    ax_a.set_ylim(0.055, 22.0)
    ax_a.set_xticks(b_positions)
    ax_a.set_xticklabels([row["label"] for row in b_bars], fontsize=7.9)
    ax_a.tick_params(axis="y", labelsize=11.0)
    ax_a.set_xlabel("Quantization scheme (grouped by base format)", fontsize=11.8)
    ax_a.set_ylabel("Final relative L2 drift (log scale)", fontsize=11.8)
    ax_a.set_title(
        f"(a) Trunk Z: {data['total_blocks']}-block error (lower is better)",
        loc="left",
        pad=10,
        fontsize=12.4,
    )
    fs.light_grid(ax_a, axis="y")

    a_handles = [
        Patch(facecolor=COLOR_RED, edgecolor="black", lw=1.0, label="INT4 LLM baselines"),
        Patch(facecolor=COLOR_ORANGE, edgecolor="black", lw=1.0, label="MXFP8 LLM baselines"),
        Patch(facecolor=COLOR_OURS, edgecolor="black", lw=1.0, label="MXFP8 GPU + INT4 CPU"),
    ]
    ax_a.legend(
        handles=a_handles,
        loc="upper right",
        ncol=1,
        fontsize=8.5,
        handlelength=1.4,
        labelspacing=0.22,
        borderaxespad=0.25,
    )

    # ------------------------------------------------------------------
    # Panel (b): Diffusion L LLM baselines at step 180 (grouped by base format).
    # ------------------------------------------------------------------
    df = data["diffusion"]
    d_bars = df["bars"]
    d_by_key = df["by_key"]

    d_positions = np.array(
        [0.0, 1.0, 2.40, 3.40, 4.40, 5.40, 6.80, 7.80, 8.80, 10.20, 11.20],
        dtype=float,
    )
    d_family_colors = {
        "int4": COLOR_RED,
        "mxfp4": COLOR_ORANGE,
        "bit2": COLOR_GRAY,
        "ours": COLOR_OURS,
    }
    d_heights = [row["mse"] for row in d_bars]
    d_colors = [d_family_colors[row["family"]] for row in d_bars]

    print(
        f"[{STEM_BASELINES}] Panel (b) diffusion L baselines (step {data['diff_step']}, {data['target']}): "
        f"QuaRot_INT4/INT4_plain={df['quarot_vs_int4_x']:.2f}x, "
        f"sparse_abs_vs_Ours25={df['sparse_min_vs_ours25_x']:.2f}x-{df['sparse_max_vs_ours25_x']:.2f}x, "
        f"Ours_peak_MAE={df['ours_max_peak_mae']:.3f}"
    )
    for row in d_bars:
        print(
            f"  {row['key']:24s}: mse={row['mse']:.8f}, peak_mae={row['peak_mae']:.5f}, "
            f"keep={row['keep_frac']:.5f}"
        )

    ax_b.bar(
        d_positions,
        d_heights,
        width=0.72,
        color=d_colors,
        edgecolor="black",
        linewidth=1.15,
        zorder=3,
    )

    for xpos, row in zip(d_positions, d_bars):
        is_ours = row["family"] == "ours"
        is_quarot_i4 = row["key"] == "int4_hadamard_32"
        ax_b.text(
            xpos,
            row["mse"] * 1.15,
            _fmt_mse_label(row["mse"]),
            fontsize=7.6 if not (is_ours or is_quarot_i4) else 7.9,
            fontweight="bold" if is_ours or is_quarot_i4 else "normal",
            color=COLOR_OURS if is_ours else (COLOR_RED if is_quarot_i4 else fs.INK),
            ha="center",
            va="bottom",
            zorder=5,
        )

    ax_b.annotate(
        f"QuaRot INT4: {df['quarot_vs_int4_x']:.1f}\u00d7 worse\nthan plain INT4",
        xy=(1.0, d_by_key["int4_hadamard_32"]["mse"] * 1.78),
        xytext=(0.10, 7.6e-2),
        fontsize=8.6,
        fontweight="bold",
        color=COLOR_RED,
        ha="left",
        va="center",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.92, "pad": 1.3},
        arrowprops={"arrowstyle": "->", "color": COLOR_RED, "lw": 1.35, "shrinkA": 2, "shrinkB": 3},
        zorder=6,
    )

    ax_b.annotate(
        f"2-bit GPU + INT4 CPU (25% 3D):\n"
        f"{df['sparse_min_vs_ours25_x']:.1f}\u00d7\u2013{df['sparse_max_vs_ours25_x']:.1f}\u00d7 better than 1\u20135% |L|\n"
        f"(peak error = {df['ours_max_peak_mae']:.3f})",
        xy=(11.20, d_by_key["u2_max_3d_int4_25pct"]["mse"] * 2.05),
        xytext=(11.65, 2.3e-2),
        fontsize=8.0,
        fontweight="bold",
        color=COLOR_OURS,
        ha="right",
        va="center",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.92, "pad": 1.3},
        arrowprops={"arrowstyle": "->", "color": COLOR_OURS, "lw": 1.4, "shrinkA": 2, "shrinkB": 4, "relpos": (0.90, 0.0)},
        zorder=6,
    )

    ax_b.set_yscale("log")
    ax_b.set_xlim(-0.65, 11.85)
    ax_b.set_ylim(2.2e-4, 1.65e-1)
    ax_b.set_xticks(d_positions)
    ax_b.set_xticklabels([row["label"] for row in d_bars], fontsize=7.8)
    ax_b.tick_params(axis="y", labelsize=11.0)
    ax_b.set_xlabel("Quantization scheme (grouped by base format)", fontsize=11.8)
    ax_b.set_ylabel("Attention output MSE (log scale)", fontsize=11.8)
    ax_b.set_title(
        f"(b) Diffusion L: attention error at step {data['diff_step']} (lower is better)",
        loc="left",
        pad=10,
        fontsize=12.4,
    )
    fs.light_grid(ax_b, axis="y")

    b_handles = [
        Patch(facecolor=COLOR_RED, edgecolor="black", lw=1.0, label="INT4 baselines"),
        Patch(facecolor=COLOR_ORANGE, edgecolor="black", lw=1.0, label="MXFP4 baselines"),
        Patch(facecolor=COLOR_GRAY, edgecolor="black", lw=1.0, label="2-bit baselines"),
        Patch(facecolor=COLOR_OURS, edgecolor="black", lw=1.0, label="2-bit GPU + INT4 CPU (3D)"),
    ]
    ax_b.legend(
        handles=b_handles,
        loc="upper right",
        ncol=2,
        fontsize=8.0,
        handlelength=1.3,
        columnspacing=0.9,
        labelspacing=0.22,
        borderaxespad=0.25,
    )

    return fig, {"a": ax_a, "b": ax_b}


def extract_option_a_data(outlier_doc: dict, surfaces_doc: dict, target: str = "L1") -> dict:
    """Extend surfaces data with Option A's top channel-max and right row-max 1D marginals."""
    data = extract_surfaces_data(outlier_doc, surfaces_doc, target=target)
    snap = outlier_doc["targets"][target]["part_a_trunk_z"]["snapshots"]["p10_b47"]
    n_ch = data["z_surface"]["n_channels"]
    ch_amax = _require_finite_array(
        snap["ch_amax"],
        "p10_b47.ch_amax",
        ndim=1,
        expected_shape=(n_ch,),
        positive=True,
    )
    ch_amax_med = float(np.median(ch_amax))
    ch_amax_max = float(np.max(ch_amax))
    frac_ch_gt_6x_med_pct = float(np.mean(ch_amax > 6.0 * ch_amax_med)) * 100.0

    abs_z = data["z_surface"]["abs_z"]
    row_max_z = np.max(abs_z, axis=1)
    diag_pos = data["z_surface"]["diag_row_pos"]
    non_diag_mask = np.ones(row_max_z.size, dtype=bool)
    non_diag_mask[diag_pos] = False
    non_diag_med = float(np.median(row_max_z[non_diag_mask]))

    data["marginals"] = {
        "ch_amax": ch_amax,
        "ch_amax_med": ch_amax_med,
        "ch_amax_max": ch_amax_max,
        "ch_amax_max_over_med": ch_amax_max / ch_amax_med,
        "frac_ch_gt_6x_med_pct": frac_ch_gt_6x_med_pct,
        "row_max_z": row_max_z,
        "non_diag_med": non_diag_med,
    }
    return data


def build_option_a_figure(data: dict) -> tuple[plt.Figure, dict[str, plt.Axes]]:
    """Build Option A: Trunk |Z| 2D map with top channel-max and right row-max marginals beside Diffusion L map."""
    fs.apply()

    fig = plt.figure(figsize=(14.4, 6.4))
    height = fig.get_size_inches()[1]
    gs = GridSpec(
        1,
        2,
        figure=fig,
        width_ratios=[1.30, 1.00],
        left=0.082,
        right=0.952,
        top=1 - 1.24 / height,
        bottom=0.205,
        wspace=0.26,
    )

    gs_left = gs[0, 0].subgridspec(
        2,
        5,
        height_ratios=[0.28, 1.00],
        width_ratios=[1.00, 0.045, 0.23, 0.065, 0.048],
        hspace=0.10,
        wspace=0.0,
    )
    ax_top = fig.add_subplot(gs_left[0, 0])
    ax_a = fig.add_subplot(gs_left[1, 0])
    ax_right = fig.add_subplot(gs_left[1, 2])
    ax_cbar_a = fig.add_subplot(gs_left[1, 4])

    gs_right = gs[0, 1].subgridspec(
        1,
        3,
        width_ratios=[1.00, 0.035, 0.052],
        wspace=0.0,
    )
    ax_b = fig.add_subplot(gs_right[0, 0])
    ax_cbar_b = fig.add_subplot(gs_right[0, 2])

    zs = data["z_surface"]
    ls = data["l_surface"]
    mg = data["marginals"]

    subtitle = fs.settings(
        data["gpu_name"],
        None,
        None,
        None,
        f"AF3 {data['target']} (N={data['n_valid']:,}), pass {data['snap_pass']} block {data['snap_block']} "
        f"(row {zs['row_idx']}) and diffusion step {data['diff_step']} "
        + r"($\hat{t} = $"
        + f"{data['diff_t_hat']:.2f} \u00c5)",
    )
    fs.header(fig, TITLE_SURFACES, subtitle)

    # ------------------------------------------------------------------
    # Panel (a) top marginal: Global max |Z| per channel (0..127).
    # ------------------------------------------------------------------
    abs_z = zs["abs_z"]
    cols = zs["col_indices"]
    n_rows, n_ch = abs_z.shape
    diag_pos = zs["diag_row_pos"]
    ch_x = np.arange(n_ch, dtype=float)
    ch_amax = mg["ch_amax"]

    print(
        f"[{STEM_OPTION_A}] Panel (a) Option A trunk Z (row {zs['row_idx']}, cols {cols[0]}-{cols[-1]}): "
        f"ch_amax med={mg['ch_amax_med']:.1f}, max={mg['ch_amax_max']:.1f} ({mg['ch_amax_max_over_med']:.2f}x, "
        f">{6}x={mg['frac_ch_gt_6x_med_pct']:.1f}%); row_max diag={zs['slice_max']:.1f} vs non_diag_med={mg['non_diag_med']:.1f}"
    )

    ax_top.bar(
        ch_x,
        ch_amax,
        width=0.92,
        color=COLOR_OURS_ALT,
        edgecolor="none",
        zorder=3,
    )
    ax_top.axhline(mg["ch_amax_med"], color=COLOR_RED, ls="--", lw=1.35, zorder=4)
    ax_top.set_xlim(-0.5, n_ch - 0.5)
    ax_top.set_ylim(0.0, mg["ch_amax_max"] * 1.28)
    ax_top.set_xticks([0, 32, 64, 96, n_ch - 1])
    ax_top.set_xticklabels([])
    ax_top.set_yticks([0, 2000, 4000])
    ax_top.set_yticklabels(["0", "2k", "4k"], fontsize=8.8)
    ax_top.tick_params(axis="x", length=0)
    ax_top.tick_params(axis="y", width=1.2, length=3.5)
    ax_top.spines["left"].set_linewidth(1.3)
    ax_top.spines["bottom"].set_linewidth(1.3)
    ax_top.set_ylabel("max |Z|", fontsize=9.2, labelpad=3)
    ax_top.text(
        0.02,
        0.92,
        f"Global max |Z| per ch ({mg['frac_ch_gt_6x_med_pct']:.0f}% > 6\u00d7 med: no LLM channel wall)",
        transform=ax_top.transAxes,
        fontsize=8.3,
        fontweight="bold",
        color=fs.INK,
        ha="left",
        va="top",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.0},
        zorder=5,
    )
    ax_top.text(
        0.99,
        0.92,
        f"med {mg['ch_amax_med']:.0f}",
        transform=ax_top.transAxes,
        fontsize=8.2,
        fontweight="bold",
        color=COLOR_RED,
        ha="right",
        va="top",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.90, "pad": 1.0},
        zorder=5,
    )
    ax_top.set_title(
        f"(a) Trunk Z |Z| map (row {zs['row_idx']}, cols {cols[0]}\u2013{cols[-1]})",
        loc="left",
        pad=10,
        fontsize=12.4,
    )

    # ------------------------------------------------------------------
    # Panel (a) center: Trunk |Z| 2D heatmap (64x128, log norm).
    # ------------------------------------------------------------------
    base_cmap_a = plt.get_cmap("RdYlBu_r")
    cmap_a = base_cmap_a.with_extremes(bad=base_cmap_a(0.0), under=base_cmap_a(0.0))

    im_a = ax_a.imshow(
        abs_z,
        aspect="auto",
        origin="upper",
        cmap=cmap_a,
        norm=LogNorm(vmin=1.0, vmax=zs["slice_max"]),
        interpolation="nearest",
    )
    _style_heatmap_axes(ax_a)

    ax_a.set_xticks([0, 32, 64, 96, n_ch - 1])
    y_tick_pos = [0, n_rows // 4, diag_pos, (3 * n_rows) // 4, n_rows - 1]
    y_tick_lbls = [
        f"{int(cols[pos])}\n(diag)" if pos == diag_pos else str(int(cols[pos]))
        for pos in y_tick_pos
    ]
    ax_a.set_yticks(y_tick_pos)
    ax_a.set_yticklabels(y_tick_lbls)
    for tick_lbl, pos in zip(ax_a.get_yticklabels(), y_tick_pos):
        if pos == diag_pos:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(COLOR_RED)

    ax_a.set_xlabel(f"Channel (0\u2013{n_ch - 1})", fontsize=11.5)
    ax_a.set_ylabel(f"Pair col j (row {zs['row_idx']}, cols {cols[0]}\u2013{cols[-1]})", fontsize=10.8, labelpad=5)

    # ------------------------------------------------------------------
    # Panel (a) right marginal: Row max across j = 904..967.
    # ------------------------------------------------------------------
    row_max_z = mg["row_max_z"]
    row_y = np.arange(n_rows, dtype=float)
    row_colors = [COLOR_RED if i == diag_pos else COLOR_GRAY for i in range(n_rows)]

    ax_right.barh(
        row_y,
        row_max_z,
        height=0.92,
        color=row_colors,
        edgecolor="none",
        zorder=3,
    )
    ax_right.set_ylim(n_rows - 0.5, -0.5)
    ax_right.set_xlim(0.0, zs["slice_max"] * 1.12)
    ax_right.set_yticks(y_tick_pos)
    ax_right.set_yticklabels([])
    ax_right.tick_params(axis="y", length=0)
    ax_right.set_xticks([1500, 3000])
    ax_right.set_xticklabels(["1.5k", "3k"], fontsize=8.8)
    ax_right.tick_params(axis="x", width=1.2, length=3.5)
    ax_right.spines["left"].set_linewidth(1.3)
    ax_right.spines["bottom"].set_linewidth(1.3)
    ax_right.set_xlabel("Row max", fontsize=9.2, labelpad=5)
    ax_right.set_title(
        f"Row max\n(diag {zs['slice_max']:,.0f})",
        loc="center",
        pad=6,
        fontsize=9.2,
        fontweight="bold",
        color=COLOR_RED,
    )
    ax_right.annotate(
        f"{zs['slice_max']:,.0f}",
        xy=(zs["slice_max"], float(diag_pos)),
        xytext=(zs["slice_max"] * 0.62, float(diag_pos) - 9.5),
        fontsize=8.4,
        fontweight="bold",
        color=COLOR_RED,
        ha="center",
        va="center",
        arrowprops={"arrowstyle": "->", "color": COLOR_RED, "lw": 1.2, "shrinkA": 1, "shrinkB": 2},
        zorder=5,
    )

    cbar_a = fig.colorbar(im_a, cax=ax_cbar_a)
    cbar_a_ticks = [t for t in (1, 10, 100, 1000, 3000) if t <= zs["slice_max"]]
    cbar_a.set_ticks(cbar_a_ticks)
    cbar_a.set_ticklabels([str(t) for t in cbar_a_ticks])
    cbar_a.ax.minorticks_off()
    cbar_a.ax.tick_params(labelsize=9.4, width=1.1, length=3.5)
    cbar_a.set_label("|Z|", fontsize=10.8, labelpad=3)
    cbar_a.outline.set_linewidth(1.1)

    # Center Panel (a) footer below the full [heatmap + right marginal] block.
    pos_a = ax_a.get_position()
    pos_r = ax_right.get_position()
    left_center_x = 0.5 * (pos_a.x0 + pos_r.x1)
    fig.text(
        left_center_x,
        0.095,
        f"Trunk Z: diagonal i == j spike across all {n_ch} ch",
        fontsize=10.6,
        fontweight="bold",
        color="black",
        ha="center",
        va="top",
    )
    fig.text(
        left_center_x,
        0.052,
        f"Neither channel nor token-outlier 4b survives {data['total_blocks']} in-place writes",
        fontsize=9.5,
        fontweight="bold",
        color=COLOR_RED,
        ha="center",
        va="top",
    )

    # ------------------------------------------------------------------
    # Panel (b): Diffusion signed L 2D heatmap (64x64 local + global).
    # ------------------------------------------------------------------
    signed_l = ls["signed_l"]
    side = signed_l.shape[0]
    local_n = ls["local_count"]
    div_lim = max(21.0, float(math.ceil(max(abs(ls["l_min"]), abs(ls["l_max"])))))
    l_norm = TwoSlopeNorm(vmin=-div_lim, vcenter=0.0, vmax=div_lim)

    im_b = ax_b.imshow(
        signed_l,
        aspect="auto",
        origin="upper",
        cmap="RdBu_r",
        norm=l_norm,
        interpolation="nearest",
    )
    _style_heatmap_axes(ax_b)

    split_pos = float(local_n) - 0.5
    ax_b.axvline(split_pos, color=COLOR_DARK, ls="--", lw=1.35, zorder=4)
    ax_b.axhline(split_pos, color=COLOR_DARK, ls="--", lw=1.35, zorder=4)

    ticks_b = [0, local_n // 2 - 1, local_n - 1, local_n + ls["global_count"] // 2 - 1, side - 1]
    ax_b.set_xticks(ticks_b)
    ax_b.set_yticks(ticks_b)
    ax_b.set_xlabel(
        f"Key token (0\u2013{local_n - 1} local | {local_n}\u2013{side - 1} global)",
        fontsize=11.0,
    )
    ax_b.set_ylabel(
        f"Query token (0\u2013{local_n - 1} local | {local_n}\u2013{side - 1} global)",
        fontsize=11.0,
    )
    ax_b.set_title(
        f"(b) Diffusion L signed map (b{ls['block_idx']}h{ls['head_idx']}, {local_n} local + {ls['global_count']} global)",
        loc="left",
        pad=10,
        fontsize=12.4,
    )

    ann_b = ax_b.annotate(
        f"3D contacts ({ls['l_max']:+.1f}):\n{ls['contact_mass_pct']:.1f}% softmax mass",
        xy=(float(ls["peak_k"]) + 1.5, float(ls["peak_q"])),
        xytext=(float(local_n) + ls["global_count"] * 0.50, float(local_n) * 0.36),
        fontsize=8.6,
        fontweight="bold",
        color=COLOR_RED,
        ha="center",
        va="center",
        bbox={"facecolor": "white", "edgecolor": COLOR_RED, "linewidth": 0.9, "alpha": 0.95, "pad": 2.3},
        arrowprops={"arrowstyle": "->", "color": COLOR_RED, "lw": 1.6, "shrinkA": 2, "shrinkB": 3},
        zorder=6,
    )
    ann_b.arrow_patch.set_path_effects([pe.withStroke(linewidth=3.2, foreground="white")])

    l_min_str = f"\u2212{abs(ls['l_min']):.1f}"
    ax_b.text(
        float(local_n) * 0.50,
        float(local_n) + ls["global_count"] * 0.74,
        f"Distant ({l_min_str}): exp \u2248 0,\nyet {ls['top1_neg_pct']:.1f}% of top |L|",
        fontsize=8.6,
        fontweight="bold",
        color=COLOR_OURS,
        ha="center",
        va="center",
        bbox={"facecolor": "white", "edgecolor": COLOR_OURS, "linewidth": 0.9, "alpha": 0.95, "pad": 2.3},
        zorder=6,
    )

    cbar_b = fig.colorbar(im_b, cax=ax_cbar_b)
    cbar_b.set_ticks([-20, -10, 0, 10, 20])
    cbar_b.set_ticklabels(["\u221220", "\u221210", "0", "+10", "+20"])
    cbar_b.ax.tick_params(labelsize=9.6, width=1.1, length=3.5)
    cbar_b.set_label("Signed L", fontsize=10.8, labelpad=4)
    cbar_b.outline.set_linewidth(1.1)

    pos_b = ax_b.get_position()
    right_center_x = 0.5 * (pos_b.x0 + pos_b.x1)
    fig.text(
        right_center_x,
        0.095,
        "Diffusion L: positive peaks vs negative zeros",
        fontsize=10.6,
        fontweight="bold",
        color="black",
        ha="center",
        va="top",
    )
    fig.text(
        right_center_x,
        0.052,
        f"Not channel outliers: |L| protects useless {l_min_str} zeros, misses {ls['l_max']:+.1f} peaks",
        fontsize=9.5,
        fontweight="bold",
        color=COLOR_RED,
        ha="center",
        va="top",
    )

    return fig, {
        "a": ax_a,
        "a_top": ax_top,
        "a_right": ax_right,
        "b": ax_b,
    }


def render_option_a(
    outlier_json: Path,
    surfaces_json: Path,
    out_dir: Path,
    target: str = "L1",
) -> list[Path]:
    """Load both audited JSONs and write Option A (2D heatmaps + Trunk Z 1D marginals) PNG."""
    outlier_doc = load_json(outlier_json)
    surfaces_doc = load_json(surfaces_json)
    data = extract_option_a_data(outlier_doc, surfaces_doc, target=target)
    fig, _ = build_option_a_figure(data)
    return fs.save(fig, out_dir, STEM_OPTION_A, pdf=False)


def extract_option_b_data(outlier_doc: dict, surfaces_doc: dict, target: str = "L1") -> dict:
    """Extract Option B data: matched 64x64 (i, j) Trunk Z max_c |Z| + top channel-max marginal + Diffusion L."""
    data = extract_option_a_data(outlier_doc, surfaces_doc, target=target)
    st = surfaces_doc["targets"][target]
    z_surfaces = st.get("z_surfaces") or {}
    if "z_ij_wide_64x64" not in z_surfaces:
        raise ValueError(f"{target} surfaces JSON missing z_surfaces.z_ij_wide_64x64")
    zij = z_surfaces["z_ij_wide_64x64"]

    ls = data["l_surface"]
    side = ls["local_count"] + ls["global_count"]
    max_abs_z = _require_finite_array(
        zij["max_abs_z"],
        "z_ij_wide_64x64.max_abs_z",
        ndim=2,
        expected_shape=(side, side),
        positive=True,
    )
    z_toks = [int(x) for x in _require_finite_array(zij["token_indices"], "z_ij_wide_64x64.token_indices", ndim=1, expected_shape=(side,))]
    l_wide = st["l_surfaces"]["head_contact_contrast"]["wide_64x64"]
    if "token_indices" in l_wide:
        l_toks = [int(x) for x in l_wide["token_indices"]]
        if z_toks != l_toks:
            raise ValueError("token_indices mismatch between z_ij_wide_64x64 and l_surfaces wide_64x64")

    diag_vals = np.diag(max_abs_z)
    off_mask = ~np.eye(side, dtype=bool)
    off_vals = max_abs_z[off_mask]
    peak_i, peak_j = np.unravel_index(int(np.argmax(max_abs_z)), max_abs_z.shape)

    rms_z = _require_finite_array(
        zij["rms_z"],
        "z_ij_wide_64x64.rms_z",
        ndim=2,
        expected_shape=(side, side),
        positive=True,
    )
    rms_diag_med = float(np.median(np.diag(rms_z)))
    rms_off_med = float(np.median(rms_z[off_mask]))
    rms_diag_vs_off_x = rms_diag_med / rms_off_med

    data["z_ij"] = {
        "max_abs_z": max_abs_z,
        "rms_z": rms_z,
        "token_indices": z_toks,
        "local_count": ls["local_count"],
        "global_count": ls["global_count"],
        "min_val": float(np.min(max_abs_z)),
        "max_val": float(np.max(max_abs_z)),
        "diag_min": float(np.min(diag_vals)),
        "diag_med": float(np.median(diag_vals)),
        "diag_max": float(np.max(diag_vals)),
        "off_diag_med": float(np.median(off_vals)),
        "off_diag_max": float(np.max(off_vals)),
        "rms_diag_med": rms_diag_med,
        "rms_off_med": rms_off_med,
        "rms_diag_vs_off_x": rms_diag_vs_off_x,
        "peak_i": int(peak_i),
        "peak_j": int(peak_j),
    }
    return data


def build_trunk_outliers_figure(data: dict) -> tuple[plt.Figure, dict[str, plt.Axes]]:
    """Build standalone slide-ready Figure A: AlphaFold 3 Trunk Outliers (Option B layout)."""
    fs.apply()

    fig = plt.figure(figsize=(9.6, 6.7))
    height = fig.get_size_inches()[1]
    gs = GridSpec(
        2,
        3,
        figure=fig,
        height_ratios=[0.24, 1.00],
        width_ratios=[1.00, 0.032, 0.048],
        left=0.105,
        right=0.895,
        top=1 - 1.06 / height,
        bottom=0.165,
        hspace=0.09,
        wspace=0.0,
    )
    ax_top = fig.add_subplot(gs[0, 0])
    ax_map = fig.add_subplot(gs[1, 0])
    ax_cbar = fig.add_subplot(gs[1, 2])

    zij = data["z_ij"]
    mg = data["marginals"]
    side = zij["max_abs_z"].shape[0]
    local_n = zij["local_count"]
    global_n = zij["global_count"]
    n_ch = data["z_surface"]["n_channels"]

    subtitle = fs.settings(
        data["gpu_name"],
        None,
        None,
        None,
        f"AF3 {data['target']} (N={data['n_valid']:,}), pass {data['snap_pass']} block {data['snap_block']} "
        f"({side}\u00d7{side} token pairs, {n_ch} channels)",
    )
    fs.header(fig, TITLE_TRUNK_OUTLIERS, subtitle)

    ch_x = np.arange(n_ch, dtype=float)
    ch_amax = mg["ch_amax"]

    print(
        f"[{STEM_TRUNK_OUTLIERS}] Trunk Z {side}x{side} (i,j), {n_ch} ch: "
        f"ch_amax med={mg['ch_amax_med']:.1f}, max={mg['ch_amax_max']:.1f} (>6x={mg['frac_ch_gt_6x_med_pct']:.1f}%); "
        f"diag med={zij['diag_med']:.1f}, max={zij['diag_max']:.1f} vs off_diag med={zij['off_diag_med']:.1f} "
        f"(rms_ratio={zij['rms_diag_vs_off_x']:.2f}x)"
    )

    # Top strip: per-channel max |Z| proving no fixed LLM channel wall.
    ax_top.bar(ch_x, ch_amax, width=0.92, color=COLOR_OURS_ALT, edgecolor="none", zorder=3)
    ax_top.axhline(mg["ch_amax_med"], color=COLOR_RED, ls="--", lw=1.4, zorder=4)
    ax_top.set_xlim(-0.5, n_ch - 0.5)
    ax_top.set_ylim(0.0, mg["ch_amax_max"] * 1.32)
    ax_top.set_xticks([])
    ax_top.set_yticks([0, 2000, 4000])
    ax_top.set_yticklabels(["0", "2k", "4k"], fontsize=9.2)
    ax_top.tick_params(axis="y", width=1.2, length=3.8)
    ax_top.spines["left"].set_linewidth(1.3)
    ax_top.spines["bottom"].set_linewidth(1.3)
    ax_top.set_ylabel("ch max", fontsize=9.5, labelpad=4)
    ax_top.text(
        0.015,
        0.94,
        f"Max |Z| per channel ({mg['frac_ch_gt_6x_med_pct']:.0f}% > 6\u00d7 median: no fixed LLM channel wall)",
        transform=ax_top.transAxes,
        fontsize=9.2,
        fontweight="bold",
        color=fs.INK,
        ha="left",
        va="top",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 1.0},
        zorder=5,
    )
    ax_top.text(
        0.985,
        0.94,
        f"med {mg['ch_amax_med']:.0f}",
        transform=ax_top.transAxes,
        fontsize=9.0,
        fontweight="bold",
        color=COLOR_RED,
        ha="right",
        va="top",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.90, "pad": 1.0},
        zorder=5,
    )

    # Main 64x64 (i, j) log-scaled heatmap.
    max_abs_z = zij["max_abs_z"]
    vmin_a = min(30.0, max(1.0, zij["min_val"]))
    base_cmap_a = plt.get_cmap("RdYlBu_r")
    cmap_a = base_cmap_a.with_extremes(bad=base_cmap_a(0.0), under=base_cmap_a(0.0))

    im_a = ax_map.imshow(
        max_abs_z,
        aspect="auto",
        origin="upper",
        cmap=cmap_a,
        norm=LogNorm(vmin=vmin_a, vmax=zij["max_val"]),
        interpolation="nearest",
    )
    _style_heatmap_axes(ax_map)

    split_pos = float(local_n) - 0.5
    ax_map.axvline(split_pos, color=COLOR_DARK, ls="--", lw=1.4, zorder=4)
    ax_map.axhline(split_pos, color=COLOR_DARK, ls="--", lw=1.4, zorder=4)

    ticks_ij = [0, local_n // 2 - 1, local_n - 1, local_n + global_n // 2 - 1, side - 1]
    ax_map.set_xticks(ticks_ij)
    ax_map.set_yticks(ticks_ij)
    ax_map.set_xlabel(
        f"Pair token j (0\u2013{local_n - 1} local | {local_n}\u2013{side - 1} global)",
        fontsize=11.8,
        labelpad=5,
    )
    ax_map.set_ylabel(
        f"Pair token i (0\u2013{local_n - 1} local | {local_n}\u2013{side - 1} global)",
        fontsize=11.8,
        labelpad=5,
    )

    diag_anchor = float(local_n // 2)
    ann_a = ax_map.annotate(
        f"Self-pair diagonal (i == j):\n"
        f"med {zij['diag_med']:,.0f}, max {zij['diag_max']:,.0f}\n"
        f"vs {zij['off_diag_med']:.0f} off-diagonal ({zij['rms_diag_vs_off_x']:.0f}\u00d7 RMS gap)",
        xy=(diag_anchor + 1.0, diag_anchor),
        xytext=(float(local_n) + global_n * 0.50, float(local_n) * 0.44),
        fontsize=9.4,
        fontweight="bold",
        color=COLOR_RED,
        ha="center",
        va="center",
        bbox={"facecolor": "white", "edgecolor": COLOR_RED, "linewidth": 1.0, "alpha": 0.96, "pad": 2.8},
        arrowprops={"arrowstyle": "->", "color": COLOR_RED, "lw": 1.8, "shrinkA": 2, "shrinkB": 3},
        zorder=6,
    )
    ann_a.arrow_patch.set_path_effects([pe.withStroke(linewidth=3.4, foreground="white")])

    cbar = fig.colorbar(im_a, cax=ax_cbar)
    cbar_ticks = [t for t in (30, 100, 300, 1000, 4000) if vmin_a <= t <= zij["max_val"]]
    cbar.set_ticks(cbar_ticks)
    cbar.set_ticklabels([str(t) for t in cbar_ticks])
    cbar.ax.minorticks_off()
    cbar.ax.tick_params(labelsize=10.2, width=1.1, length=3.8)
    cbar.set_label(r"$\mathrm{max}_c |Z[i, j, :]|$", fontsize=11.5, labelpad=6)
    cbar.outline.set_linewidth(1.1)

    pos_map = ax_map.get_position()
    fig.text(
        0.5 * (pos_map.x0 + pos_map.x1),
        0.045,
        f"Diagonal i == j spikes span all {n_ch} channels: LLM channel tricks fail across {data['total_blocks']} updates",
        fontsize=10.6,
        fontweight="bold",
        color=COLOR_RED,
        ha="center",
        va="bottom",
    )

    return fig, {"top": ax_top, "map": ax_map}


def build_diffusion_outliers_figure(data: dict) -> tuple[plt.Figure, dict[str, plt.Axes]]:
    """Build standalone slide-ready Figure B: AlphaFold 3 Diffusion Outliers."""
    fs.apply()

    fig = plt.figure(figsize=(9.6, 6.7))
    height = fig.get_size_inches()[1]
    gs = GridSpec(
        1,
        3,
        figure=fig,
        width_ratios=[1.00, 0.032, 0.048],
        left=0.105,
        right=0.895,
        top=1 - 1.06 / height,
        bottom=0.165,
        wspace=0.0,
    )
    ax_map = fig.add_subplot(gs[0, 0])
    ax_cbar = fig.add_subplot(gs[0, 2])

    ls = data["l_surface"]
    signed_l = ls["signed_l"]
    side = signed_l.shape[0]
    local_n = ls["local_count"]
    global_n = ls["global_count"]
    sym_lim = float(max(abs(ls["l_min"]), abs(ls["l_max"])))
    l_norm = TwoSlopeNorm(vmin=-sym_lim, vcenter=0.0, vmax=sym_lim)

    subtitle = fs.settings(
        data["gpu_name"],
        None,
        None,
        None,
        f"AF3 {data['target']} (N={data['n_valid']:,}), diffusion step {data['diff_step']} "
        + r"($\hat{t} = $"
        + f"{data['diff_t_hat']:.2f} \u00c5, head b{ls['block_idx']}h{ls['head_idx']}, {side}\u00d7{side} pairs)",
    )
    fs.header(fig, TITLE_DIFFUSION_OUTLIERS, subtitle)

    print(
        f"[{STEM_DIFFUSION_OUTLIERS}] Diffusion L {side}x{side} (b{ls['block_idx']}h{ls['head_idx']}): "
        f"min={ls['l_min']:.2f}, max={ls['l_max']:.2f}, sym_lim={sym_lim:.2f}, "
        f"contacts=({ls['contact_pair_pct']:.1f}% pairs, {ls['contact_mass_pct']:.1f}% mass), "
        f"top1_abs_L=({ls['top1_neg_pct']:.1f}% neg, {ls['top1_dist_pct']:.1f}% distant)"
    )

    im_b = ax_map.imshow(
        signed_l,
        aspect="auto",
        origin="upper",
        cmap="RdBu_r",
        norm=l_norm,
        interpolation="nearest",
    )
    _style_heatmap_axes(ax_map)

    split_pos = float(local_n) - 0.5
    ax_map.axvline(split_pos, color=COLOR_DARK, ls="--", lw=1.4, zorder=4)
    ax_map.axhline(split_pos, color=COLOR_DARK, ls="--", lw=1.4, zorder=4)

    ticks_ij = [0, local_n // 2 - 1, local_n - 1, local_n + global_n // 2 - 1, side - 1]
    ax_map.set_xticks(ticks_ij)
    ax_map.set_yticks(ticks_ij)
    ax_map.set_xlabel(
        f"Key token (0\u2013{local_n - 1} local | {local_n}\u2013{side - 1} global)",
        fontsize=11.8,
        labelpad=5,
    )
    ax_map.set_ylabel(
        f"Query token (0\u2013{local_n - 1} local | {local_n}\u2013{side - 1} global)",
        fontsize=11.8,
        labelpad=5,
    )

    ann_pos = ax_map.annotate(
        f"Positive 3D contacts ({ls['l_max']:+.1f}):\n"
        f"{ls['contact_pair_pct']:.1f}% of pairs hold {ls['contact_mass_pct']:.1f}% of softmax mass",
        xy=(float(ls["peak_k"]) + 1.5, float(ls["peak_q"])),
        xytext=(float(local_n) + global_n * 0.50, float(local_n) * 0.36),
        fontsize=9.3,
        fontweight="bold",
        color=COLOR_RED,
        ha="center",
        va="center",
        bbox={"facecolor": "white", "edgecolor": COLOR_RED, "linewidth": 1.0, "alpha": 0.96, "pad": 2.8},
        arrowprops={"arrowstyle": "->", "color": COLOR_RED, "lw": 1.8, "shrinkA": 2, "shrinkB": 3},
        zorder=6,
    )
    ann_pos.arrow_patch.set_path_effects([pe.withStroke(linewidth=3.4, foreground="white")])

    l_min_str = f"\u2212{abs(ls['l_min']):.1f}"
    ax_map.text(
        float(local_n) * 0.50,
        float(local_n) + global_n * 0.75,
        f"Negative distant pairs ({l_min_str}):\n"
        f"exp({l_min_str}) \u2248 0, yet {ls['top1_neg_pct']:.1f}% of top-1% |L|",
        fontsize=9.3,
        fontweight="bold",
        color=COLOR_OURS,
        ha="center",
        va="center",
        bbox={"facecolor": "white", "edgecolor": COLOR_OURS, "linewidth": 1.0, "alpha": 0.96, "pad": 2.8},
        zorder=6,
    )

    cbar = fig.colorbar(im_b, cax=ax_cbar)
    cbar.set_ticks([-20, -10, 0, 10, 20])
    cbar.set_ticklabels(["\u221220", "\u221210", "0", "+10", "+20"])
    cbar.ax.tick_params(labelsize=10.2, width=1.1, length=3.8)
    cbar.set_label("Signed L", fontsize=11.5, labelpad=6)
    cbar.outline.set_linewidth(1.1)

    pos_map = ax_map.get_position()
    fig.text(
        0.5 * (pos_map.x0 + pos_map.x1),
        0.045,
        "Magnitude |L| protects useless negative zeros and misses positive 3D contacts",
        fontsize=10.6,
        fontweight="bold",
        color=COLOR_RED,
        ha="center",
        va="bottom",
    )

    return fig, {"map": ax_map}


def build_option_b_figure(data: dict) -> tuple[plt.Figure, dict[str, plt.Axes]]:
    """Build Option B: matched 64x64 (i, j) Trunk Z max_c |Z| (+ top ch marginal) beside Diffusion signed L."""
    fs.apply()

    fig = plt.figure(figsize=(13.8, 6.4))
    height = fig.get_size_inches()[1]
    gs = GridSpec(
        1,
        2,
        figure=fig,
        width_ratios=[1.02, 1.00],
        left=0.072,
        right=0.950,
        top=1 - 1.24 / height,
        bottom=0.205,
        wspace=0.28,
    )

    gs_left = gs[0, 0].subgridspec(
        2,
        3,
        height_ratios=[0.24, 1.00],
        width_ratios=[1.00, 0.038, 0.052],
        hspace=0.10,
        wspace=0.0,
    )
    ax_top = fig.add_subplot(gs_left[0, 0])
    ax_a = fig.add_subplot(gs_left[1, 0])
    ax_cbar_a = fig.add_subplot(gs_left[1, 2])

    gs_right = gs[0, 1].subgridspec(
        1,
        3,
        width_ratios=[1.00, 0.038, 0.052],
        wspace=0.0,
    )
    ax_b = fig.add_subplot(gs_right[0, 0])
    ax_cbar_b = fig.add_subplot(gs_right[0, 2])

    zij = data["z_ij"]
    ls = data["l_surface"]
    mg = data["marginals"]
    side = zij["max_abs_z"].shape[0]
    local_n = zij["local_count"]
    global_n = zij["global_count"]
    n_ch = data["z_surface"]["n_channels"]

    subtitle = fs.settings(
        data["gpu_name"],
        None,
        None,
        None,
        f"AF3 {data['target']} (N={data['n_valid']:,}), pass {data['snap_pass']} block {data['snap_block']} "
        f"({side}\u00d7{side} pairs) and diffusion step {data['diff_step']} "
        + r"($\hat{t} = $"
        + f"{data['diff_t_hat']:.2f} \u00c5)",
    )
    fs.header(fig, TITLE_SURFACES, subtitle)

    # ------------------------------------------------------------------
    # Panel (a) top slim marginal: Global max |Z| per channel (0..127).
    # ------------------------------------------------------------------
    ch_x = np.arange(n_ch, dtype=float)
    ch_amax = mg["ch_amax"]

    print(
        f"[{STEM_OPTION_B}] Panel (a) Option B trunk Z {side}x{side} (i,j): "
        f"ch_amax med={mg['ch_amax_med']:.1f}, max={mg['ch_amax_max']:.1f} (>6x={mg['frac_ch_gt_6x_med_pct']:.1f}%); "
        f"diag med={zij['diag_med']:.1f}, max={zij['diag_max']:.1f} vs off_diag med={zij['off_diag_med']:.1f}"
    )

    ax_top.bar(
        ch_x,
        ch_amax,
        width=0.92,
        color=COLOR_OURS_ALT,
        edgecolor="none",
        zorder=3,
    )
    ax_top.axhline(mg["ch_amax_med"], color=COLOR_RED, ls="--", lw=1.35, zorder=4)
    ax_top.set_xlim(-0.5, n_ch - 0.5)
    ax_top.set_ylim(0.0, mg["ch_amax_max"] * 1.32)
    ax_top.set_xticks([])
    ax_top.set_yticks([0, 2000, 4000])
    ax_top.set_yticklabels(["0", "2k", "4k"], fontsize=8.6)
    ax_top.tick_params(axis="y", width=1.2, length=3.5)
    ax_top.spines["left"].set_linewidth(1.3)
    ax_top.spines["bottom"].set_linewidth(1.3)
    ax_top.set_ylabel("ch max", fontsize=8.8, labelpad=3)
    ax_top.text(
        0.02,
        0.94,
        f"Global max |Z| per ch ({mg['frac_ch_gt_6x_med_pct']:.0f}% > 6\u00d7 med: no LLM channel wall)",
        transform=ax_top.transAxes,
        fontsize=8.2,
        fontweight="bold",
        color=fs.INK,
        ha="left",
        va="top",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 0.9},
        zorder=5,
    )
    ax_top.text(
        0.99,
        0.94,
        f"med {mg['ch_amax_med']:.0f}",
        transform=ax_top.transAxes,
        fontsize=8.1,
        fontweight="bold",
        color=COLOR_RED,
        ha="right",
        va="top",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.90, "pad": 0.9},
        zorder=5,
    )
    ax_top.set_title(
        r"(a) Trunk Z $\mathrm{max}_c |Z[i, j, :]|$" + f" ({local_n} local + {global_n} global)",
        loc="left",
        pad=10,
        fontsize=12.4,
    )

    # ------------------------------------------------------------------
    # Panel (a) center: 64x64 (i, j) log-scaled heatmap of max_c |Z[i,j,:]|.
    # ------------------------------------------------------------------
    max_abs_z = zij["max_abs_z"]
    vmin_a = min(30.0, max(1.0, zij["min_val"]))
    base_cmap_a = plt.get_cmap("RdYlBu_r")
    cmap_a = base_cmap_a.with_extremes(bad=base_cmap_a(0.0), under=base_cmap_a(0.0))

    im_a = ax_a.imshow(
        max_abs_z,
        aspect="auto",
        origin="upper",
        cmap=cmap_a,
        norm=LogNorm(vmin=vmin_a, vmax=zij["max_val"]),
        interpolation="nearest",
    )
    _style_heatmap_axes(ax_a)

    split_pos = float(local_n) - 0.5
    ax_a.axvline(split_pos, color=COLOR_DARK, ls="--", lw=1.35, zorder=4)
    ax_a.axhline(split_pos, color=COLOR_DARK, ls="--", lw=1.35, zorder=4)

    ticks_ij = [0, local_n // 2 - 1, local_n - 1, local_n + global_n // 2 - 1, side - 1]
    ax_a.set_xticks(ticks_ij)
    ax_a.set_yticks(ticks_ij)
    ax_a.set_xlabel(
        f"Pair token j (0\u2013{local_n - 1} local | {local_n}\u2013{side - 1} global)",
        fontsize=11.0,
    )
    ax_a.set_ylabel(
        f"Pair token i (0\u2013{local_n - 1} local | {local_n}\u2013{side - 1} global)",
        fontsize=11.0,
    )

    # Callout pointing from calm off-diagonal top-right quadrant to glowing diagonal i == j.
    diag_anchor = float(local_n // 2)
    ann_a = ax_a.annotate(
        f"Self-pair diag i == j:\n"
        f"med {zij['diag_med']:,.0f}, max {zij['diag_max']:,.0f}\n"
        f"(vs {zij['off_diag_med']:.0f} off-diag)",
        xy=(diag_anchor + 1.0, diag_anchor),
        xytext=(float(local_n) + global_n * 0.50, float(local_n) * 0.42),
        fontsize=8.5,
        fontweight="bold",
        color=COLOR_RED,
        ha="center",
        va="center",
        bbox={"facecolor": "white", "edgecolor": COLOR_RED, "linewidth": 0.9, "alpha": 0.95, "pad": 2.3},
        arrowprops={"arrowstyle": "->", "color": COLOR_RED, "lw": 1.6, "shrinkA": 2, "shrinkB": 3},
        zorder=6,
    )
    ann_a.arrow_patch.set_path_effects([pe.withStroke(linewidth=3.2, foreground="white")])

    cbar_a = fig.colorbar(im_a, cax=ax_cbar_a)
    cbar_a_ticks = [t for t in (30, 100, 300, 1000, 4000) if vmin_a <= t <= zij["max_val"]]
    cbar_a.set_ticks(cbar_a_ticks)
    cbar_a.set_ticklabels([str(t) for t in cbar_a_ticks])
    cbar_a.ax.minorticks_off()
    cbar_a.ax.tick_params(labelsize=9.4, width=1.1, length=3.5)
    cbar_a.set_label(r"$\mathrm{max}_c |Z|$", fontsize=10.6, labelpad=4)
    cbar_a.outline.set_linewidth(1.1)

    pos_a = ax_a.get_position()
    left_center_x = 0.5 * (pos_a.x0 + pos_a.x1)
    fig.text(
        left_center_x,
        0.095,
        f"Trunk Z: diagonal i == j spike across all {n_ch} ch",
        fontsize=10.6,
        fontweight="bold",
        color="black",
        ha="center",
        va="top",
    )
    fig.text(
        left_center_x,
        0.052,
        f"Neither channel nor token-outlier 4b survives {data['total_blocks']} in-place writes",
        fontsize=9.5,
        fontweight="bold",
        color=COLOR_RED,
        ha="center",
        va="top",
    )

    # ------------------------------------------------------------------
    # Panel (b): Diffusion signed L 2D heatmap (exact same 64x64 grid).
    # ------------------------------------------------------------------
    signed_l = ls["signed_l"]
    div_lim = max(21.0, float(math.ceil(max(abs(ls["l_min"]), abs(ls["l_max"])))))
    l_norm = TwoSlopeNorm(vmin=-div_lim, vcenter=0.0, vmax=div_lim)

    print(
        f"[{STEM_OPTION_B}] Panel (b) diffusion L {side}x{side} (b{ls['block_idx']}h{ls['head_idx']}): "
        f"min={ls['l_min']:.2f}, max={ls['l_max']:.2f}, contacts_mass={ls['contact_mass_pct']:.1f}%, "
        f"top1_abs_L=({ls['top1_neg_pct']:.1f}% neg, {ls['top1_dist_pct']:.1f}% distant)"
    )

    im_b = ax_b.imshow(
        signed_l,
        aspect="auto",
        origin="upper",
        cmap="RdBu_r",
        norm=l_norm,
        interpolation="nearest",
    )
    _style_heatmap_axes(ax_b)

    ax_b.axvline(split_pos, color=COLOR_DARK, ls="--", lw=1.35, zorder=4)
    ax_b.axhline(split_pos, color=COLOR_DARK, ls="--", lw=1.35, zorder=4)

    ax_b.set_xticks(ticks_ij)
    ax_b.set_yticks(ticks_ij)
    ax_b.set_xlabel(
        f"Key token (0\u2013{local_n - 1} local | {local_n}\u2013{side - 1} global)",
        fontsize=11.0,
    )
    ax_b.set_ylabel(
        f"Query token (0\u2013{local_n - 1} local | {local_n}\u2013{side - 1} global)",
        fontsize=11.0,
    )
    ax_b.set_title(
        f"(b) Diffusion L signed map (b{ls['block_idx']}h{ls['head_idx']}, {local_n} local + {global_n} global)",
        loc="left",
        pad=10,
        fontsize=12.4,
    )

    ann_b = ax_b.annotate(
        f"3D contacts ({ls['l_max']:+.1f}):\n{ls['contact_mass_pct']:.1f}% softmax mass",
        xy=(float(ls["peak_k"]) + 1.5, float(ls["peak_q"])),
        xytext=(float(local_n) + global_n * 0.50, float(local_n) * 0.36),
        fontsize=8.6,
        fontweight="bold",
        color=COLOR_RED,
        ha="center",
        va="center",
        bbox={"facecolor": "white", "edgecolor": COLOR_RED, "linewidth": 0.9, "alpha": 0.95, "pad": 2.3},
        arrowprops={"arrowstyle": "->", "color": COLOR_RED, "lw": 1.6, "shrinkA": 2, "shrinkB": 3},
        zorder=6,
    )
    ann_b.arrow_patch.set_path_effects([pe.withStroke(linewidth=3.2, foreground="white")])

    l_min_str = f"\u2212{abs(ls['l_min']):.1f}"
    ax_b.text(
        float(local_n) * 0.50,
        float(local_n) + global_n * 0.74,
        f"Distant ({l_min_str}): exp \u2248 0,\nyet {ls['top1_neg_pct']:.1f}% of top |L|",
        fontsize=8.6,
        fontweight="bold",
        color=COLOR_OURS,
        ha="center",
        va="center",
        bbox={"facecolor": "white", "edgecolor": COLOR_OURS, "linewidth": 0.9, "alpha": 0.95, "pad": 2.3},
        zorder=6,
    )

    cbar_b = fig.colorbar(im_b, cax=ax_cbar_b)
    cbar_b.set_ticks([-20, -10, 0, 10, 20])
    cbar_b.set_ticklabels(["\u221220", "\u221210", "0", "+10", "+20"])
    cbar_b.ax.tick_params(labelsize=9.6, width=1.1, length=3.5)
    cbar_b.set_label("Signed L", fontsize=10.8, labelpad=4)
    cbar_b.outline.set_linewidth(1.1)

    pos_b = ax_b.get_position()
    right_center_x = 0.5 * (pos_b.x0 + pos_b.x1)
    fig.text(
        right_center_x,
        0.095,
        "Diffusion L: positive peaks vs negative zeros",
        fontsize=10.6,
        fontweight="bold",
        color="black",
        ha="center",
        va="top",
    )
    fig.text(
        right_center_x,
        0.052,
        f"Not channel outliers: |L| protects useless {l_min_str} zeros, misses {ls['l_max']:+.1f} peaks",
        fontsize=9.5,
        fontweight="bold",
        color=COLOR_RED,
        ha="center",
        va="top",
    )

    return fig, {
        "a": ax_a,
        "a_top": ax_top,
        "b": ax_b,
    }


def render_option_b(
    outlier_json: Path,
    surfaces_json: Path,
    out_dir: Path,
    target: str = "L1",
) -> list[Path]:
    """Load both audited JSONs and write Option B (matched 64x64 (i, j) maps) PNG + header-free PDF."""
    outlier_doc = load_json(outlier_json)
    surfaces_doc = load_json(surfaces_json)
    data = extract_option_b_data(outlier_doc, surfaces_doc, target=target)
    fig, _ = build_option_b_figure(data)
    return fs.save(fig, out_dir, STEM_OPTION_B)


def render_all(
    outlier_json: Path,
    surfaces_json: Path,
    out_dir: Path,
    target: str = "L1",
) -> list[Path]:
    """Load both audited JSONs and write Trunk/Diffusion outlier maps and LLM baseline PNG + PDF pairs."""
    outlier_doc = load_json(outlier_json)
    surfaces_doc = load_json(surfaces_json)

    opt_b_data = extract_option_b_data(outlier_doc, surfaces_doc, target=target)
    baselines_data = extract_baselines_data(outlier_doc, target=target)

    paths: list[Path] = []
    fig_t, _ = build_trunk_outliers_figure(opt_b_data)
    paths.extend(fs.save(fig_t, out_dir, STEM_TRUNK_OUTLIERS))
    fig_d, _ = build_diffusion_outliers_figure(opt_b_data)
    paths.extend(fs.save(fig_d, out_dir, STEM_DIFFUSION_OUTLIERS))
    fig_b, _ = build_baselines_figure(baselines_data)
    paths.extend(fs.save(fig_b, out_dir, STEM_BASELINES))
    return paths


def main(argv: list[str] | None = None) -> list[Path]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--outlier-json",
        type=Path,
        default=DEFAULT_OUTLIER_JSON,
        help="path to audited pair_zl_outlier JSON file (default: %(default)s)",
    )
    ap.add_argument(
        "--surfaces-json",
        type=Path,
        default=None,
        help=(
            "path to audited pair_zl_surfaces JSON file "
            "(default: 29336 for default/Option B, 29320 for --option-a)"
        ),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="output directory for PNG and header-free PDF files (default: %(default)s)",
    )
    ap.add_argument(
        "--target",
        type=str,
        default="L1",
        help="target key inside JSON['targets'] (default: %(default)s)",
    )
    ap.add_argument(
        "--option-a",
        action="store_true",
        help="render Option A comparison PNG (2D heatmaps with Trunk Z top & right 1D marginals)",
    )
    ap.add_argument(
        "--option-b",
        action="store_true",
        help="render combined Option B PNG + PDF (matched 64x64 (i, j) Trunk Z and Diffusion L maps)",
    )
    args = ap.parse_args(argv)
    if args.option_a and args.option_b:
        ap.error("--option-a and --option-b are mutually exclusive")
    if args.option_a:
        surfaces_path = args.surfaces_json or DEFAULT_SURFACES_JSON
        return render_option_a(args.outlier_json, surfaces_path, args.out_dir, target=args.target)
    surfaces_path = args.surfaces_json or DEFAULT_SURFACES_OPTION_B_JSON
    if args.option_b:
        return render_option_b(args.outlier_json, surfaces_path, args.out_dir, target=args.target)
    return render_all(args.outlier_json, surfaces_path, args.out_dir, target=args.target)


if __name__ == "__main__":
    main()
