"""Plot the 77-layer AlphaFold 3 inter-copy pair symmetry figure.

Reads strictly from the committed audited JSON dataset
``benchmarks/result-data/virtualfold_layer_symmetry_probe_h100.json``
(full-grid BF16 symmetry probe on NVIDIA H100 PCIe 80 GB across 48 Trunk
layers, 24 Diffusion bias layers, 1 Confidence init, and 4 Confidence
pairformer layers) and writes one ``figures4papers``-styled 300 dpi PNG
(with header) and header-free vector PDF pair into ``--out-dir``:

- ``fig-empirical-virtualfold-layer-symmetry.{png,pdf}``:
  - Panel (a): Inter-copy orbit relative RMSE (%) across ``global_step 0..76``
    with phase dividers and the BF16 machine-epsilon reference (``2^-7``).
  - Panel (b): Inter-copy exact-match fraction (``|Δ| <= exact_tol``, %)
    across ``global_step 0..76``.

Strict provenance invariants enforced by construction:
- Reads only measured symmetry fields; never plots or prints ``wall_s``,
  ``phase_seconds``, hostnames, or local file paths.
- Verifies ``timing_claims_permitted is False`` and ``exact_full_grid is True``
  on every plotted run and layer.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA = REPO / "benchmarks" / "result-data" / "virtualfold_layer_symmetry_probe_h100.json"
DEFAULT_OUT_DIR = REPO / "benchmarks" / "figures" / "out"

STEM = "fig-empirical-virtualfold-layer-symmetry"
TITLE = "Pair symmetry across AlphaFold 3 layers"

BF16_EPS = 2.0**-7
BF16_EPS_PCT = BF16_EPS * 100.0

# Fixed series order and figures4papers PALETTE encoding (comparator red dashed, canonical blue solid & green dash-dot).
SERIES_SPECS: tuple[dict[str, Any], ...] = (
    {
        "case": "4k_10fd",
        "mode": "raw",
        "color": fs.PALETTE["red_strong"],
        "linestyle": "--",
        "linewidth": 2.3,
        "zorder": 3,
    },
    {
        "case": "4k_10fd",
        "mode": "canonical_dedup",
        "color": fs.PALETTE["blue_main"],
        "linestyle": "-",
        "linewidth": 2.6,
        "zorder": 5,
    },
    {
        "case": "8k_8vb4",
        "mode": "canonical_dedup",
        "color": fs.PALETTE["green_4"],
        "linestyle": "-.",
        "linewidth": 2.4,
        "zorder": 4,
    },
)

PHASE_DIFF_BG = fs.tint(fs.PALETTE["neutral"], 0.16)
PHASE_CONF_BG = fs.tint(fs.PALETTE["neutral"], 0.30)


def load_json(path: Path) -> dict[str, Any]:
    """Load the audited layer-symmetry probe JSON file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _format_case_label(case: str) -> str:
    """Format case key ``4k_10fd`` -> ``4k 10FD``."""
    parts = case.split("_", 1)
    if len(parts) == 2:
        return f"{parts[0]} {parts[1].upper()}"
    return case


def _format_mode_label(mode: str) -> str:
    """Map internal mode tag to plain-English legend wording."""
    if mode == "canonical_dedup":
        return "copy-aligned"
    if mode == "raw":
        return "unaligned"
    return mode.replace("_", " ")


def _format_gpu_label(gpu_name: str) -> str:
    """Return a clean GPU label with VRAM capacity, without any hostname."""
    label = str(gpu_name).strip()
    if "H100" in label and "GB" not in label and "GiB" not in label:
        return f"{label} 80 GB"
    return label


def _format_dtype_label(dtype: str) -> str:
    """Format dtype string for the settings line."""
    low = str(dtype).strip().lower()
    if low in ("bfloat16", "bf16"):
        return "BF16"
    if low in ("float32", "fp32"):
        return "FP32"
    return str(dtype).upper()


def _format_tol_label(tol: float) -> str:
    """Format tolerance like ``0.001`` -> ``1e-3``."""
    if tol > 0:
        exp = math.log10(tol)
        if abs(exp - round(exp)) < 1e-9:
            return f"1e{int(round(exp))}"
    return f"{tol:g}"


def _nice_ceil(val: float, step: float) -> float:
    return float(math.ceil(max(val, step) / step) * step)


def extract_series(doc: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Validate and extract the three ordered 77-layer series from the audited JSON."""
    if doc.get("timing_claims_permitted", True) is not False:
        raise ValueError("Audited dataset must explicitly set timing_claims_permitted=False")

    runs_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for run in doc["runs"]:
        key = (str(run["case"]), str(run["mode"]))
        if key in runs_by_key:
            raise ValueError(f"Duplicate run entry for {key}")
        runs_by_key[key] = run

    series: list[dict[str, Any]] = []
    phase_bounds: dict[str, int] | None = None

    for spec in SERIES_SPECS:
        key = (spec["case"], spec["mode"])
        if key not in runs_by_key:
            raise KeyError(f"Missing required audited run {key}")
        run = runs_by_key[key]
        if str(run.get("status")) != "ok":
            raise ValueError(f"Run {key} status is not ok: {run.get('status')!r}")
        if run.get("timing_claims_permitted", True) is not False:
            raise ValueError(f"Run {key} must explicitly set timing_claims_permitted=False")

        layers = sorted(run["layers"], key=lambda row: int(row["global_step"]))
        steps = [int(row["global_step"]) for row in layers]
        if steps != list(range(len(layers))):
            raise ValueError(f"Run {key} global_step is not contiguous 0..{len(layers) - 1}")
        if not all(bool(row.get("exact_full_grid")) for row in layers):
            raise ValueError(f"Run {key} contains non-full-grid rows")

        n_trunk = sum(1 for row in layers if row["phase"] == "trunk")
        n_diff = sum(1 for row in layers if row["phase"] == "diffusion")
        n_conf_init = sum(1 for row in layers if row["phase"] == "conf_init")
        n_conf = sum(1 for row in layers if row["phase"] == "confidence")
        n_conf_total = n_conf_init + n_conf
        bounds = {
            "n_total": len(layers),
            "n_trunk": n_trunk,
            "n_diffusion": n_diff,
            "n_conf_init": n_conf_init,
            "n_confidence": n_conf,
            "n_conf_total": n_conf_total,
        }
        if phase_bounds is None:
            phase_bounds = bounds
        elif phase_bounds != bounds:
            raise ValueError(f"Phase structure mismatch for {key}: {bounds} != {phase_bounds}")

        m_copies = int(run["m_copies"])
        recycles = int(run["recycles"])
        rec_word = "recycle" if recycles == 1 else "recycles"
        label = (
            f"{_format_case_label(spec['case'])} {_format_mode_label(spec['mode'])} "
            f"(M={m_copies}, {recycles} {rec_word})"
        )

        orbit_pct = np.array([float(row["orbit_rel_rmse"]) * 100.0 for row in layers], dtype=float)
        exact_pct = np.array([float(row["exact_match_frac"]) * 100.0 for row in layers], dtype=float)
        x_steps = np.array(steps, dtype=float)

        series.append(
            {
                **spec,
                "label": label,
                "m_copies": m_copies,
                "recycles": recycles,
                "execution": str(run["execution"]),
                "x": x_steps,
                "orbit_pct": orbit_pct,
                "exact_pct": exact_pct,
                "layers": layers,
            }
        )

    assert phase_bounds is not None
    return series, phase_bounds


def build_subtitle(doc: dict[str, Any], n_layers: int) -> str:
    """Build the single settings line from dataset metadata via ``figstyle.settings``."""
    gpu = _format_gpu_label(str(doc["gpu_name"]))
    dtype_label = _format_dtype_label(str(doc["dtype"]))
    samples = int(doc["samples"])
    steps = int(doc["steps"])
    return fs.settings(gpu, samples, None, steps, f"Full-grid {dtype_label} probe across {n_layers} layers")


def _print_audited_summary(series: list[dict[str, Any]], bounds: dict[str, int], exact_tol: float) -> None:
    """Print every curve's phase extrema and key layer metrics for independent auditing."""
    t_end = bounds["n_trunk"]
    d_end = t_end + bounds["n_diffusion"]
    print(
        f"[{STEM}] {bounds['n_total']}-layer full-grid symmetry probe "
        f"(Trunk={bounds['n_trunk']}, Diff={bounds['n_diffusion']}, Conf={bounds['n_conf_total']}, "
        f"exact_tol={exact_tol:g}, BF16_eps={BF16_EPS_PCT:.4f}%)"
    )
    for item in series:
        orb = item["orbit_pct"]
        ex = item["exact_pct"]
        tr_orb, df_orb, ci_orb, cf_orb = orb[:t_end], orb[t_end:d_end], orb[d_end], orb[d_end + 1 :]
        tr_ex, df_ex, ci_ex, cf_ex = ex[:t_end], ex[t_end:d_end], ex[d_end], ex[d_end + 1 :]
        print(
            f"  {item['label']} [exec={item['execution']}]: "
            f"orbit_rmse% trunk=[{tr_orb.min():.3f}, {tr_orb.max():.3f}] "
            f"diff=[{df_orb.min():.3f}, {df_orb.max():.3f}] "
            f"conf_init={ci_orb:.3f} conf=[{cf_orb.min():.3f}, {cf_orb.max():.3f}] | "
            f"exact_match% trunk=[{tr_ex.min():.2f}, {tr_ex.max():.2f}] "
            f"diff=[{df_ex.min():.2f}, {df_ex.max():.2f}] "
            f"conf_init={ci_ex:.2f} conf=[{cf_ex.min():.2f}, {cf_ex.max():.2f}]"
        )


def _decorate_phase_zones(
    ax,
    bounds: dict[str, int],
    *,
    x_min: float,
    x_max: float,
    y_label: float,
) -> None:
    """Draw phase background bands, vertical dividers, and clean zone header labels."""
    div_trunk_diff = bounds["n_trunk"] - 0.5
    div_diff_conf = bounds["n_trunk"] + bounds["n_diffusion"] - 0.5

    ax.axvspan(div_trunk_diff, div_diff_conf, facecolor=PHASE_DIFF_BG, edgecolor="none", zorder=0)
    ax.axvspan(div_diff_conf, x_max, facecolor=PHASE_CONF_BG, edgecolor="none", zorder=0)

    ax.axvline(div_trunk_diff, color=fs.PALETTE["gray"], linestyle="--", linewidth=1.25, alpha=0.85, zorder=2)
    ax.axvline(div_diff_conf, color=fs.PALETTE["gray"], linestyle="--", linewidth=1.25, alpha=0.85, zorder=2)

    trunk_cx = (0.0 + (bounds["n_trunk"] - 1)) * 0.5
    diff_cx = (bounds["n_trunk"] + (bounds["n_trunk"] + bounds["n_diffusion"] - 1)) * 0.5
    conf_cx = (div_diff_conf + x_max) * 0.5

    zone_kw = {
        "fontsize": 10.5,
        "fontweight": "bold",
        "color": fs.PALETTE["dark"],
        "ha": "center",
        "va": "center",
        "zorder": 6,
    }
    ax.text(trunk_cx, y_label, f"Trunk ({bounds['n_trunk']})", **zone_kw)
    ax.text(diff_cx, y_label, f"Diffusion ({bounds['n_diffusion']})", **zone_kw)
    ax.text(conf_cx, y_label, f"Conf.\n({bounds['n_conf_total']})", linespacing=1.08, **zone_kw)

    ax.set_xlim(x_min, x_max)
    xticks = [step for step in range(0, bounds["n_total"], 12)]
    ax.set_xticks(xticks)


def draw(doc: dict[str, Any], out_dir: Path) -> list[Path]:
    """Render the 77-layer inter-copy symmetry figure (PNG with header + header-free PDF)."""
    series, bounds = extract_series(doc)
    exact_tol = float(doc["exact_tol"])
    _print_audited_summary(series, bounds, exact_tol)

    fs.apply()
    fig, (ax_rmse, ax_exact) = plt.subplots(1, 2, figsize=(12.4, 5.35))
    subtitle = build_subtitle(doc, bounds["n_total"])
    fs.header(fig, TITLE, subtitle)
    fig.subplots_adjust(left=0.072, right=0.985, top=0.68, bottom=0.14, wspace=0.23)

    x_min = -1.5
    x_max = float(bounds["n_total"]) + 1.8
    # Reserve identical top band above top y-tick on both panels so phase zone headers never touch gridlines.
    headroom_ratio = 1.155

    # ------------------------------------------------------------------
    # Panel (a): Pair difference across copies (%)
    # ------------------------------------------------------------------
    max_orb = max(float(item["orbit_pct"].max()) for item in series)
    y_top_tick_a = max(5.0, _nice_ceil(max_orb * 1.05, 1.0))
    y_top_a = y_top_tick_a * headroom_ratio
    y_label_a = y_top_tick_a + (y_top_a - y_top_tick_a) * 0.54

    _decorate_phase_zones(ax_rmse, bounds, x_min=x_min, x_max=x_max, y_label=y_label_a)

    for item in series:
        ax_rmse.plot(
            item["x"],
            item["orbit_pct"],
            color=item["color"],
            linestyle=item["linestyle"],
            linewidth=item["linewidth"],
            zorder=item["zorder"],
        )

    ax_rmse.axhline(
        BF16_EPS_PCT,
        color=fs.PALETTE["dark"],
        linestyle=":",
        linewidth=1.8,
        alpha=0.9,
        zorder=2,
    )
    ax_rmse.text(
        24.0,
        BF16_EPS_PCT - 0.14,
        f"BF16 precision ({BF16_EPS_PCT:.2f}%)",
        fontsize=10.5,
        fontweight="bold",
        color=fs.PALETTE["dark"],
        ha="center",
        va="top",
        zorder=6,
    )

    rmse_step = 1.0 if y_top_tick_a <= 6.0 else 2.0
    rmse_ticks = np.arange(0.0, y_top_tick_a + 1e-9, rmse_step)
    ax_rmse.set_ylim(0.0, y_top_a)
    ax_rmse.set_yticks(rmse_ticks)
    ax_rmse.spines["left"].set_bounds(0.0, float(rmse_ticks[-1]))
    ax_rmse.set_ylabel("Relative difference (%)", fontsize=14.0, y=(float(rmse_ticks[-1]) * 0.5) / y_top_a)
    ax_rmse.set_xlabel("Layer index", fontsize=14.0)
    ax_rmse.set_title("(a) Pair difference across copies", loc="left", fontsize=14.2, fontweight="bold", pad=10)
    fs.light_grid(ax_rmse, "y")

    # ------------------------------------------------------------------
    # Panel (b): Matching entries across copies (%)
    # ------------------------------------------------------------------
    max_ex = max(float(item["exact_pct"].max()) for item in series)
    y_top_tick_b = max(40.0, _nice_ceil(max_ex * 1.05, 10.0))
    y_top_b = y_top_tick_b * headroom_ratio
    y_label_b = y_top_tick_b + (y_top_b - y_top_tick_b) * 0.54

    _decorate_phase_zones(ax_exact, bounds, x_min=x_min, x_max=x_max, y_label=y_label_b)

    for item in series:
        ax_exact.plot(
            item["x"],
            item["exact_pct"],
            color=item["color"],
            linestyle=item["linestyle"],
            linewidth=item["linewidth"],
            zorder=item["zorder"],
        )

    exact_ticks = np.arange(0.0, y_top_tick_b + 1e-9, 10.0)
    ax_exact.set_ylim(0.0, y_top_b)
    ax_exact.set_yticks(exact_ticks)
    ax_exact.spines["left"].set_bounds(0.0, float(exact_ticks[-1]))
    tol_str = _format_tol_label(exact_tol)
    ax_exact.set_ylabel(
        f"Matching entries (|Δ| ≤ {tol_str}, %)",
        fontsize=14.0,
        y=(float(exact_ticks[-1]) * 0.5) / y_top_b,
    )
    ax_exact.set_xlabel("Layer index", fontsize=14.0)
    ax_exact.set_title("(b) Matching entries across copies", loc="left", fontsize=14.2, fontweight="bold", pad=10)
    fs.light_grid(ax_exact, "y")

    # ------------------------------------------------------------------
    # Shared frameless top legend cleanly above both panels
    # ------------------------------------------------------------------
    handles = [
        Line2D(
            [0],
            [0],
            color=item["color"],
            linestyle=item["linestyle"],
            linewidth=item["linewidth"],
            label=item["label"],
        )
        for item in series
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.525, 0.832),
        ncol=3,
        frameon=False,
        fontsize=11.4,
        handlelength=2.6,
        columnspacing=1.15,
        handletextpad=0.45,
    )

    return fs.save(fig, out_dir, STEM)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to audited layer-symmetry probe JSON.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for PNG and PDF.")
    args = parser.parse_args(argv)

    doc = load_json(args.data)
    draw(doc, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
