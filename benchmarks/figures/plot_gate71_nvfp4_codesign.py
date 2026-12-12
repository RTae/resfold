"""Plot Gate 71 Blackwell SM120 NVFP4 rate and Level-3 co-design accuracy figures.

Reads explicit Gate 71 JSON inputs passed via CLI flags and writes two
``figures4papers`` PNG (300 dpi with header) and header-free PDF pairs using
``figstyle.py``:

- ``fig-gate71-sm120-nvfp4-rates``
- ``fig-gate71-l3-nvfp4-codesign``
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

STEMS: tuple[str, ...] = (
    "fig-gate71-sm120-nvfp4-rates",
    "fig-gate71-l3-nvfp4-codesign",
)

TITLES: dict[str, str] = {
    "fig-gate71-sm120-nvfp4-rates": "Blackwell SM120 NVFP4 tensor throughput rates",
    "fig-gate71-l3-nvfp4-codesign": "Gate 71 Level-3 NVFP4 co-design accuracy",
}

DEFAULT_RATE_JSON = Path("benchmarks/result-data/gate71_sm120_fp4_rate_v4.json")
DEFAULT_L3_2K_JSON = Path("benchmarks/result-data/gate71_2k_verdict.json")
DEFAULT_L3_4K_JSON = Path("benchmarks/result-data/gate71_4k_verdict.json")
DEFAULT_OUT_DIR = Path("build/figures/gate71")

RATE_SHAPES: tuple[tuple[str, str], ...] = (
    ("256x4096x4096", "256×4096²\n(TriMul band)"),
    ("4096x4096x4096", "4096³"),
    ("8192x8192x8192", "8192³"),
)

RATE_SERIES: tuple[dict[str, Any], ...] = (
    {
        "key": "cublas_bf16",
        "label": "BF16",
        "color": fs.PALETTE["gray"],
        "hatch": None,
    },
    {
        "key": "cublas_fp8_e4m3_tensor_acc",
        "label": "FP8 E4M3",
        "color": fs.PALETTE["red_2"],
        "hatch": None,
    },
    {
        "key": "cublas_int8",
        "label": "INT8",
        "color": fs.PALETTE["teal"],
        "hatch": None,
    },
    {
        "key": "torch_scaled_mm_nvfp4",
        "label": "PyTorch _scaled_mm NVFP4",
        "color": fs.tint(fs.PALETTE["blue_secondary"], 0.62),
        "hatch": "//",
    },
    {
        "key": "cublaslt_nvfp4",
        "label": "cuBLASLt NVFP4 (cached plan)",
        "color": fs.PALETTE["blue_main"],
        "hatch": None,
    },
)

GATE71_ARMS: tuple[tuple[str, str], ...] = (
    ("control_bf16", "BF16 control"),
    ("diag_compute_nvfp4", "DiagExcised NVFP4 (1-limb)"),
    ("diag_compute_nvfp4_2limb", "DiagExcised NVFP4 (2-limb)"),
    ("z_nvfp4_4b4b_bf16", "NVFP4 4b+4b Z + BF16"),
    ("z_nvfp4_4b4b_diag_nvfp4", "NVFP4 4b+4b Z + DiagNVFP4"),
    ("z_nvfp4_4b8b_diag_nvfp4", "NVFP4 4b+8b Z + DiagNVFP4"),
    ("z_de4b4b_diag_fp8_pass_cl", "INT4 4b+4b Z + DiagFP8 + CL"),
    ("pos_ctrl_z_4b0b_sublayer", "4b+0b Z sublayer"),
)

TARGET_PANELS: tuple[dict[str, Any], ...] = (
    {"cell": "af3/2k_30gd", "model": "af3", "case": "2k_30gd", "title": "(a) AF3 2k_30gd"},
    {"cell": "boltz2/2k_30gd", "model": "boltz2", "case": "2k_30gd", "title": "(b) Boltz-2 2k_30gd"},
    {"cell": "af3/4k_10fd", "model": "af3", "case": "4k_10fd", "title": "(c) AF3 4k_10fd"},
)

L3_METRICS: tuple[dict[str, Any], ...] = (
    {
        "field": "tm_score",
        "label": "TM-score",
        "color": fs.PALETTE["blue_main"],
        "marker": "o",
        "dy": -0.24,
    },
    {
        "field": "lddt",
        "label": "lDDT",
        "color": fs.PALETTE["green_4"],
        "marker": "s",
        "dy": 0.0,
    },
    {
        "field": "dockq_global",
        "label": "DockQ",
        "color": fs.PALETTE["violet"],
        "marker": "D",
        "dy": 0.24,
    },
)


def load_json(path: Path) -> dict[str, Any]:
    """Read a UTF-8 JSON file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _short_gpu(name: str) -> str:
    """Compact NVIDIA GPU marketing names cleanly for figure headers."""
    out = name.replace("NVIDIA ", "").replace(" Server Edition", "").strip()
    return out or "GPU"


def _place_bar_labels(
    ax: plt.Axes,
    x_positions: list[float],
    values: list[float],
    labels: list[str],
    *,
    ymax: float,
    best_indices: set[int],
    min_dx: float,
    min_dy: float,
    base_pad: float,
    fontsize: float = 10.6,
    use_white_bbox: bool = False,
) -> float:
    """Place bar value labels in ascending height order with collision-free vertical lifting."""
    order = sorted(range(len(values)), key=lambda idx: (values[idx], idx))
    placed: list[tuple[float, float]] = []

    for idx in order:
        xp = x_positions[idx]
        val = values[idx]
        y_target = val + base_pad

        # Iteratively lift if any already-placed label is close in both x and y (IEEE-safe tolerance + bounded pass count).
        min_dy_tol = min_dy * (1.0 - 1e-6)
        for _ in range(len(placed) + 2):
            changed = False
            for ox, oy in placed:
                if abs(xp - ox) < min_dx and abs(y_target - oy) < min_dy_tol:
                    y_target = oy + min_dy
                    changed = True
            if not changed:
                break

        placed.append((xp, y_target))
        lifted = (y_target - (val + base_pad)) > ymax * 0.015
        if lifted:
            ax.plot(
                [xp, xp],
                [val + ymax * 0.008, y_target - ymax * 0.006],
                color=fs.PALETTE["gray"],
                lw=0.95,
                ls="-",
                zorder=4,
            )

        is_best = idx in best_indices
        bbox = (
            {"facecolor": "white", "edgecolor": "none", "pad": 0.9, "alpha": 0.92}
            if use_white_bbox
            else None
        )
        ax.text(
            xp,
            y_target,
            labels[idx],
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight="bold" if is_best else "normal",
            color=fs.PALETTE["blue_main"] if is_best else "black",
            bbox=bbox,
            zorder=6,
        )

    return max((y for _, y in placed), default=0.0)


def plot_sm120_nvfp4_rates(rate_doc: dict[str, Any], out_dir: Path) -> list[Path]:
    """Render Figure 1: 2-panel Blackwell SM120 throughput and speedup vs. BF16."""
    stem = STEMS[0]
    res = rate_doc["result"]
    gpu_name = _short_gpu(str(res.get("gpu_name", "GPU")))
    cc = str(res.get("compute_capability", "sm_120"))
    sm_count = int(res.get("sm_count", 0))
    shapes_doc = res["shapes"]

    caps = res.get("cublaslt_extension", {}).get("capabilities", {})
    cublas_maj = caps.get("cublas_ver_major")
    cublas_min = caps.get("cublas_ver_minor")
    cublas_ver = f"{cublas_maj}.{cublas_min}" if cublas_maj is not None and cublas_min is not None else "12.9"

    cublaslt_ver = res.get("cublaslt_verification", {})
    unsupported_modes = [
        mode.upper()
        for mode in ("mxfp4", "mxfp6")
        if mode in cublaslt_ver and str(cublaslt_ver[mode].get("status", "")) != "verified"
    ]

    tops_matrix: list[list[float]] = []
    speedup_matrix: list[list[float]] = []
    rounds_set: set[int] = set()
    max_errs: list[float] = []

    print(f"=== {stem} ===")
    print(f"  gpu={gpu_name} cc={cc} sm_count={sm_count} cublaslt={cublas_ver} unsupported={unsupported_modes}")
    for shape_key, shape_lbl in RATE_SHAPES:
        variants = shapes_doc[shape_key]["variants"]
        bf16_ms = float(variants["cublas_bf16"]["median_ms"])
        tops_row: list[float] = []
        spd_row: list[float] = []
        parts: list[str] = []
        for s in RATE_SERIES:
            entry = variants[s["key"]]
            tops = float(entry["tops"])
            med_ms = float(entry["median_ms"])
            spd = float(entry["speedup_vs_bf16"]) if entry.get("speedup_vs_bf16") is not None else (bf16_ms / med_ms)
            rnds = int(entry.get("rounds", 0))
            if rnds > 0:
                rounds_set.add(rnds)
            if entry.get("max_abs_err") is not None:
                max_errs.append(float(entry["max_abs_err"]))
            tops_row.append(tops)
            spd_row.append(spd)
            parts.append(f"{s['label']}={tops:.2f} TOPS ({spd:.3f}x, {med_ms:.4f} ms)")
        tops_matrix.append(tops_row)
        speedup_matrix.append(spd_row)
        flat_lbl = shape_lbl.replace("\n", " ")
        print(f"  {flat_lbl:24s}: " + "; ".join(parts))

    rounds_val = sorted(rounds_set)[0] if rounds_set else 0
    max_err_val = max(max_errs) if max_errs else 0.0
    unsupported_clause = (
        f"cuBLASLt {cublas_ver}: {'/'.join(unsupported_modes)} unsupported on {cc}"
        if unsupported_modes
        else f"cuBLASLt {cublas_ver} on {cc}"
    )
    gpu_clause = f"{gpu_name} {cc} ({sm_count} SMs, idle node)" if sm_count > 0 else f"{gpu_name} {cc} (idle node)"
    subtitle = fs.settings(
        gpu_clause,
        None,
        None,
        None,
        f"{rounds_val} interleaved rounds, max_abs_err={max_err_val:.1f}",
        unsupported_clause,
    )

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(16.4, 6.8))
    fs.header(fig, TITLES[stem], subtitle)

    n_groups = len(RATE_SHAPES)
    n_series = len(RATE_SERIES)
    group_step = 1.24
    x = np.arange(n_groups, dtype=float) * group_step
    bw = 0.175
    bar_step = 0.195
    offsets = (np.arange(n_series) - 0.5 * (n_series - 1)) * bar_step

    max_tops = max(v for row in tops_matrix for v in row)
    ymax_a = max(1650.0, np.ceil((max_tops * 1.24) / 200.0) * 200.0)

    max_spd = max(v for row in speedup_matrix for v in row)
    ymax_b = max(4.2, np.ceil((max_spd * 1.24) * 2.0) / 2.0)

    # Panel A: Throughput (TFLOPS / TOPS).
    for s_idx, s in enumerate(RATE_SERIES):
        vals = [tops_matrix[g_idx][s_idx] for g_idx in range(n_groups)]
        xpos = x + offsets[s_idx]
        ax_a.bar(
            xpos,
            vals,
            width=bw,
            facecolor=s["color"],
            edgecolor="black",
            linewidth=1.5,
            hatch=s["hatch"],
            zorder=3,
        )

    for g_idx in range(n_groups):
        row = tops_matrix[g_idx]
        best_val = max(row)
        best_set = {i for i, v in enumerate(row) if v >= best_val - 1e-9}
        g_xpos = [float(x[g_idx] + offsets[s_idx]) for s_idx in range(n_series)]
        g_lbls = [f"{v:,.0f}" for v in row]
        _place_bar_labels(
            ax_a,
            g_xpos,
            row,
            g_lbls,
            ymax=ymax_a,
            best_indices=best_set,
            min_dx=bar_step * 1.65,
            min_dy=ymax_a * 0.088,
            base_pad=ymax_a * 0.018,
            fontsize=10.5,
            use_white_bbox=False,
        )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([lbl for _, lbl in RATE_SHAPES], fontsize=13.5)
    ax_a.set_xlim(-0.58, (n_groups - 1) * group_step + 0.58)
    ax_a.set_ylim(0.0, ymax_a)
    ax_a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax_a.set_ylabel("Throughput (TFLOPS / TOPS)", fontsize=15.0)
    ax_a.set_title("(a) Measured tensor throughput", loc="left", pad=12, fontsize=15.5, fontweight="bold")
    fs.light_grid(ax_a, axis="y")

    # Panel B: Speedup vs. BF16 (baseline_time / candidate_time).
    ax_b.axhline(1.0, color=fs.PALETTE["dark"], lw=1.7, ls="--", zorder=2)

    for s_idx, s in enumerate(RATE_SERIES):
        vals = [speedup_matrix[g_idx][s_idx] for g_idx in range(n_groups)]
        xpos = x + offsets[s_idx]
        ax_b.bar(
            xpos,
            vals,
            width=bw,
            facecolor=s["color"],
            edgecolor="black",
            linewidth=1.5,
            hatch=s["hatch"],
            zorder=3,
        )

    g0_max_label_y = 0.0
    for g_idx in range(n_groups):
        row = speedup_matrix[g_idx]
        best_val = max(row)
        best_set = {i for i, v in enumerate(row) if v >= best_val - 1e-9}
        g_xpos = [float(x[g_idx] + offsets[s_idx]) for s_idx in range(n_series)]
        g_lbls = [f"{v:.2f}x" for v in row]
        max_lbl_y = _place_bar_labels(
            ax_b,
            g_xpos,
            row,
            g_lbls,
            ymax=ymax_b,
            best_indices=best_set,
            min_dx=bar_step * 1.65,
            min_dy=ymax_b * 0.090,
            base_pad=ymax_b * 0.020,
            fontsize=10.5,
            use_white_bbox=True,
        )
        if g_idx == 0:
            g0_max_label_y = max_lbl_y

    # Dynamically highlight M=256 dispatch overhead when PyTorch NVFP4 < 1.0x and cached cuBLASLt > 1.0x.
    torch_idx = next(i for i, s in enumerate(RATE_SERIES) if s["key"] == "torch_scaled_mm_nvfp4")
    lt_idx = next(i for i, s in enumerate(RATE_SERIES) if s["key"] == "cublaslt_nvfp4")
    spd_256_torch = speedup_matrix[0][torch_idx]
    spd_256_lt = speedup_matrix[0][lt_idx]
    if spd_256_torch < 1.0 < spd_256_lt:
        note_y = max(g0_max_label_y + ymax_b * 0.14, max(speedup_matrix[0]) + ymax_b * 0.28)
        if note_y < ymax_b * 0.78:
            box_x = float(x[0] + 0.04)
            ax_b.text(
                box_x,
                note_y,
                f"Dispatch overhead\n({spd_256_torch:.2f}x vs. {spd_256_lt:.2f}x cached)",
                ha="center",
                va="bottom",
                fontsize=11.5,
                fontweight="bold",
                color=fs.PALETTE["blue_main"],
                bbox={"facecolor": "white", "edgecolor": fs.PALETTE["blue_secondary"], "lw": 1.1, "pad": 3.0},
                zorder=7,
            )
            ax_b.annotate(
                "",
                xy=(float(x[0] + offsets[torch_idx]), spd_256_torch + ymax_b * 0.085),
                xytext=(box_x, note_y - ymax_b * 0.015),
                arrowprops={"arrowstyle": "->", "color": fs.PALETTE["blue_main"], "lw": 1.4},
                zorder=6,
            )

    ax_b.set_xticks(x)
    ax_b.set_xticklabels([lbl for _, lbl in RATE_SHAPES], fontsize=13.5)
    ax_b.set_xlim(-0.58, (n_groups - 1) * group_step + 0.58)
    ax_b.set_ylim(0.0, ymax_b)
    yticks_b = [t for t in np.arange(0.0, ymax_b + 1e-6, 0.5) if t <= ymax_b + 1e-6]
    ax_b.set_yticks(yticks_b)
    ax_b.set_yticklabels([f"{t:.1f}x" for t in yticks_b], fontsize=13.5)
    ax_b.set_ylabel("Speedup vs. BF16 (x)", fontsize=15.0)
    ax_b.set_title("(b) Speedup (times as fast as BF16)", loc="left", pad=12, fontsize=15.5, fontweight="bold")
    fs.light_grid(ax_b, axis="y")

    legend_handles = [
        Patch(facecolor=s["color"], edgecolor="black", linewidth=1.5, hatch=s["hatch"], label=s["label"])
        for s in RATE_SERIES
    ] + [
        Line2D([0], [0], color=fs.PALETTE["dark"], lw=1.7, ls="--", label="BF16 baseline (1.0x)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.515, 0.875),
        ncol=6,
        frameon=False,
        fontsize=12.4,
        columnspacing=1.15,
        handletextpad=0.45,
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.755, bottom=0.145, wspace=0.18)
    return fs.save(fig, out_dir, stem)


def _index_gate71(
    doc_2k: dict[str, Any],
    doc_4k: dict[str, Any],
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """Combine Gate 71 2k and 4k verdict JSONs into indexed arm records and cell controls."""
    records: dict[tuple[str, str], dict[str, Any]] = {}
    controls: dict[str, dict[str, Any]] = {}
    meta: dict[str, Any] = {
        "margin_origin": str(doc_2k.get("margin_origin", doc_4k.get("margin_origin", "unknown"))),
        "margins": dict(doc_2k.get("margins", doc_4k.get("margins", {}))),
        "gpus": set(),
        "samples": set(),
        "steps": set(),
        "recycles_by_model": {},
        "seeds": set(),
    }

    for doc in (doc_2k, doc_4k):
        row_lookup: dict[tuple[str, str], dict[str, Any]] = {}
        for row in doc.get("rows", []):
            cell = f"{row['model']}/{row['case']}"
            arm = str(row["arm"])
            row_lookup[(cell, arm)] = row
            if row.get("gpu_name"):
                meta["gpus"].add(_short_gpu(str(row["gpu_name"])))
            if row.get("samples") is not None:
                meta["samples"].add(int(row["samples"]))
            if row.get("steps") is not None:
                meta["steps"].add(int(row["steps"]))
            if row.get("recycles") is not None:
                meta["recycles_by_model"].setdefault(str(row["model"]), set()).add(int(row["recycles"]))
            if row.get("seed") is not None:
                meta["seeds"].add(int(row["seed"]))

        for cell, cell_doc in doc.get("cells", {}).items():
            ctrl = cell_doc["control"]
            controls[cell] = ctrl
            ctrl_row = row_lookup.get((cell, "control_bf16"), {})
            ctrl_geom_status = str(ctrl_row.get("geometry_status", "ok"))
            records[(cell, "control_bf16")] = {
                "tm_score": float(ctrl["tm_score"]),
                "lddt": float(ctrl["lddt"]),
                "dockq_global": float(ctrl["dockq_global"]),
                "geom_ok": ctrl_geom_status == "ok",
                "geometry_status": ctrl_geom_status,
                "clashes_top": ctrl.get("clashes_top"),
                "bond_outliers_top": ctrl.get("bond_outliers_top"),
                "angle_outliers_top": ctrl.get("angle_outliers_top"),
                "role": "control",
                "guard_triggered": False,
                "pass": True,
            }
            for arm_key, arm_doc in cell_doc.get("arms", {}).items():
                r = row_lookup.get((cell, arm_key), {})
                geom_status = str(r.get("geometry_status", "ok"))
                verdict_geom_ok = bool(arm_doc.get("geom_ok", True))
                records[(cell, arm_key)] = {
                    "tm_score": float(arm_doc["tm_score"]),
                    "lddt": float(arm_doc["lddt"]),
                    "dockq_global": float(arm_doc["dockq_global"]),
                    "geom_ok": verdict_geom_ok and (geom_status == "ok"),
                    "geometry_status": geom_status,
                    "clashes_top": arm_doc.get("clashes_top"),
                    "bond_outliers_top": arm_doc.get("bond_outliers_top"),
                    "angle_outliers_top": arm_doc.get("angle_outliers_top"),
                    "role": str(arm_doc.get("role", "candidate")),
                    "guard_triggered": bool(arm_doc.get("guard_triggered", False)),
                    "pass": bool(arm_doc.get("pass", True)),
                }
    return records, controls, meta


def plot_gate71_l3_codesign(
    doc_2k: dict[str, Any],
    doc_4k: dict[str, Any],
    out_dir: Path,
) -> list[Path]:
    """Render Figure 2: 3-panel target-grouped Level-3 NVFP4 co-design accuracy figure."""
    stem = STEMS[1]
    records, controls, meta = _index_gate71(doc_2k, doc_4k)
    margins = meta["margins"]
    clash_ratio = float(margins.get("clash_ratio", 1.25))
    clash_margin = float(margins.get("clash_margin", 10.0))

    guard_row_idx = next(i for i, (k, _) in enumerate(GATE71_ARMS) if k == "pos_ctrl_z_4b0b_sublayer")
    guard_collapse_count = 0

    print(f"=== {stem} ===")
    print(f"  margin_origin={meta['margin_origin']} clash_ratio={clash_ratio:g} clash_margin={clash_margin:g}")
    for arm_key, _ in GATE71_ARMS:
        parts: list[str] = []
        for panel in TARGET_PANELS:
            cell = panel["cell"]
            rec = records[(cell, arm_key)]
            ctrl_clashes = controls[cell].get("clashes_top")
            clash_cap = (
                float(ctrl_clashes) * clash_ratio + clash_margin
                if ctrl_clashes is not None
                else None
            )
            g_tag = "ok" if rec["geom_ok"] else "GEOM_FAIL"
            if arm_key == "pos_ctrl_z_4b0b_sublayer" and (rec["guard_triggered"] or rec["geometry_status"] != "ok"):
                guard_collapse_count += 1
            parts.append(
                f"{cell}[tm={rec['tm_score']:.4f}, lddt={rec['lddt']:.5f}, "
                f"dockq={rec['dockq_global']:.4f}, geom={g_tag}, clashes={rec['clashes_top']}, cap={clash_cap}]"
            )
        print(f"  {arm_key:26s}: " + " | ".join(parts))

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 7.2), sharey=True)

    gpus_str = ", ".join(sorted(meta["gpus"])) or "GPU"
    samples_val = sorted(meta["samples"])[0] if meta["samples"] else None
    steps_val = sorted(meta["steps"])[0] if meta["steps"] else None
    rec_af3 = sorted(meta["recycles_by_model"].get("af3", ()))
    rec_b2 = sorted(meta["recycles_by_model"].get("boltz2", ()))
    seed_val = sorted(meta["seeds"])[0] if meta["seeds"] else 1
    passes_clause = (
        f"{rec_af3[0] + 1} AF3 / {rec_b2[0] + 1} Boltz-2 trunk passes"
        if rec_af3 and rec_b2
        else None
    )
    subtitle = fs.settings(
        gpus_str,
        samples_val,
        None,
        steps_val,
        *(
            part
            for part in (
                passes_clause,
                f"seed={seed_val}",
                "emulated precision only",
                f"margin_origin={meta['margin_origin']}",
            )
            if part
        ),
    )
    fs.header(fig, TITLES[stem], subtitle)

    for ax, panel in zip(axes, TARGET_PANELS, strict=True):
        cell = panel["cell"]
        ctrl = controls[cell]
        ctrl_clashes = ctrl.get("clashes_top")
        clash_cap = (
            float(ctrl_clashes) * clash_ratio + clash_margin
            if ctrl_clashes is not None
            else None
        )

        ax.set_xlim(-0.04, 1.06)
        ax.set_ylim(-0.62, len(GATE71_ARMS) - 0.38)
        ax.invert_yaxis()

        # Subtle alternating row bands + soft red band highlighting the positive-control guard row.
        for r_idx in range(len(GATE71_ARMS)):
            if r_idx == guard_row_idx:
                ax.axhspan(r_idx - 0.46, r_idx + 0.46, color=fs.PALETTE["red_1"], alpha=0.58, zorder=0)
            elif r_idx % 2 == 1:
                ax.axhspan(r_idx - 0.45, r_idx + 0.45, color=fs.PALETTE["neutral"], alpha=0.14, zorder=0)

        # Vertical dashed control reference lines per metric.
        for mspec in L3_METRICS:
            ctrl_val = float(ctrl[mspec["field"]])
            ax.axvline(ctrl_val, color=mspec["color"], lw=1.6, ls="--", alpha=0.45, zorder=1)

        # Horizontal lollipop stems from control + solid/hollow markers per metric.
        for r_idx, (arm_key, _) in enumerate(GATE71_ARMS):
            rec = records[(cell, arm_key)]
            min_metric_x = min(float(rec[m["field"]]) for m in L3_METRICS)
            max_metric_x = max(float(rec[m["field"]]) for m in L3_METRICS)

            for mspec in L3_METRICS:
                val = float(rec[mspec["field"]])
                ctrl_val = float(ctrl[mspec["field"]])
                y = r_idx + mspec["dy"]
                ax.plot(
                    [ctrl_val, val],
                    [y, y],
                    color=mspec["color"],
                    lw=1.7,
                    alpha=0.62,
                    zorder=2,
                )
                if rec["geom_ok"]:
                    ax.plot(
                        val,
                        y,
                        marker=mspec["marker"],
                        color=mspec["color"],
                        markeredgecolor="black",
                        markeredgewidth=0.85,
                        markersize=7.6,
                        linestyle="None",
                        zorder=4,
                    )
                else:
                    ax.plot(
                        val,
                        y,
                        marker=mspec["marker"],
                        markerfacecolor="white",
                        markeredgecolor=mspec["color"],
                        markeredgewidth=2.1,
                        markersize=8.0,
                        linestyle="None",
                        zorder=5,
                    )

            # Dynamically guarded geometry-failure callouts (zero hardcoded arm checks).
            if not rec["geom_ok"]:
                if rec["geometry_status"] != "ok":
                    # Broken-bond guard collapse: annotate cleanly on the open right side of the band.
                    if max_metric_x <= 0.55:
                        ax.text(
                            0.99,
                            r_idx,
                            "Broken-bond guard",
                            ha="right",
                            va="center",
                            fontsize=11.5,
                            fontweight="bold",
                            color=fs.PALETTE["red_strong"],
                            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.6, "alpha": 0.85},
                            zorder=6,
                        )
                elif (
                    rec["clashes_top"] is not None
                    and clash_cap is not None
                    and float(rec["clashes_top"]) > clash_cap
                ):
                    note = f"Clash miss: {rec['clashes_top']} > {clash_cap:g}"
                    if min_metric_x >= 0.38:
                        ax.annotate(
                            note,
                            xy=(min_metric_x - 0.025, r_idx + L3_METRICS[-1]["dy"]),
                            xytext=(0.01, r_idx),
                            ha="left",
                            va="center",
                            fontsize=10.8,
                            fontweight="bold",
                            color=fs.PALETTE["red_strong"],
                            bbox={"facecolor": "white", "edgecolor": fs.PALETTE["red_strong"], "lw": 1.0, "pad": 2.0},
                            arrowprops={"arrowstyle": "->", "color": fs.PALETTE["red_strong"], "lw": 1.3},
                            zorder=7,
                        )
                else:
                    if min_metric_x >= 0.38:
                        ax.annotate(
                            "Geometry outlier",
                            xy=(min_metric_x - 0.025, r_idx + L3_METRICS[-1]["dy"]),
                            xytext=(0.01, r_idx),
                            ha="left",
                            va="center",
                            fontsize=10.8,
                            fontweight="bold",
                            color=fs.PALETTE["red_strong"],
                            bbox={"facecolor": "white", "edgecolor": fs.PALETTE["red_strong"], "lw": 1.0, "pad": 2.0},
                            arrowprops={"arrowstyle": "->", "color": fs.PALETTE["red_strong"], "lw": 1.3},
                            zorder=7,
                        )

        xticks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"{t:.1f}" for t in xticks], fontsize=13.5)
        ax.set_xlabel("Score (higher is better)", fontsize=14.5)
        ax.set_title(panel["title"], loc="left", pad=12, fontsize=15.5, fontweight="bold")
        fs.light_grid(ax, axis="x")

    axes[0].set_yticks(range(len(GATE71_ARMS)))
    axes[0].set_yticklabels([lbl for _, lbl in GATE71_ARMS], fontsize=13.5)
    axes[0].get_yticklabels()[guard_row_idx].set_color(fs.PALETTE["red_strong"])
    axes[0].get_yticklabels()[guard_row_idx].set_fontweight("bold")

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker=m["marker"],
            color=m["color"],
            markeredgecolor="black",
            markeredgewidth=0.85,
            markersize=8.6,
            lw=0,
            label=m["label"],
        )
        for m in L3_METRICS
    ] + [
        Line2D([0], [0], color=fs.PALETTE["dark"], lw=1.7, ls="--", alpha=0.75, label="BF16 control"),
        Line2D(
            [0],
            [0],
            marker="o",
            markerfacecolor="white",
            markeredgecolor=fs.PALETTE["ink"],
            markeredgewidth=2.2,
            markersize=9.0,
            lw=0,
            label="Hollow = geometry fail",
        ),
        Patch(
            facecolor=fs.PALETTE["red_1"],
            edgecolor="none",
            alpha=0.80,
            label=f"Broken-bond guard ({guard_collapse_count}/{len(TARGET_PANELS)})",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.565, 0.880),
        ncol=6,
        frameon=False,
        fontsize=12.6,
        columnspacing=1.15,
        handletextpad=0.45,
    )
    fig.subplots_adjust(left=0.195, right=0.988, top=0.765, bottom=0.125, wspace=0.11)
    return fs.save(fig, out_dir, stem)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rate-json",
        type=Path,
        default=DEFAULT_RATE_JSON,
        help="Gate 71 SM120 NVFP4 rate probe JSON path.",
    )
    parser.add_argument(
        "--l3-2k-json",
        type=Path,
        default=DEFAULT_L3_2K_JSON,
        help="Gate 71 Level-3 2k_30gd verdict JSON path.",
    )
    parser.add_argument(
        "--l3-4k-json",
        type=Path,
        default=DEFAULT_L3_4K_JSON,
        help="Gate 71 Level-3 4k_10fd verdict JSON path.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for PNG and PDF figures.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    fs.apply()
    rate_doc = load_json(args.rate_json)
    l3_2k = load_json(args.l3_2k_json)
    l3_4k = load_json(args.l3_4k_json)

    plot_sm120_nvfp4_rates(rate_doc, args.out_dir)
    plot_gate71_l3_codesign(l3_2k, l3_4k, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
