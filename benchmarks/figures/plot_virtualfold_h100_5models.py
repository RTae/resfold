"""Plot the two separated five-framework H100 upstream baseline figures.

Reads strictly from the committed audited JSON dataset
``benchmarks/result-data/official_5models_h100_2k_8k.json`` (NVIDIA H100 PCIe
80 GB real-PDB baselines across ``2k_30gd``, ``4k_10fd``, and ``8k_8vb4`` for
Official AF3 plus the four PyTorch upstream frameworks) and writes two
``figures4papers``-styled 300 dpi PNG (with header) and header-free vector PDF
pairs into ``--out-dir``:

1. ``fig-virtualfold-baseline-h100-memory.{png,pdf}``:
   Grouped peak memory across ``30GD``, ``10FD``, and ``8VB4`` with the
   ``80 GB H100`` reference line, hatched AlphaFold 3 ``XLA peak_bytes_in_use``
   bars, solid PyTorch ``peak_allocated_gib`` bars, red-X ``OOM`` markers (for
   both ``oom`` and ``skipped_after_oom``, disclosed in the subtitle), and
   neutral ``N/A`` markers if any ``missing`` cell is present.
2. ``fig-virtualfold-baseline-h100-time.{png,pdf}``:
   Grouped compute time across the same five-framework slots, preserving exact
   1:1 slot alignment with ``OOM`` and optional ``N/A`` markers and min-max
   error bars on multi-seed AlphaFold 3.

Strict measurement invariants enforced by construction:
- Never forms an XLA-to-PyTorch memory ratio.
- Never forms a cross-model runtime speedup ratio.
- Preserves any missing cell as N/A, never OOM.
- Prints zero hostnames, job IDs, commit hashes, PCI buses, or file paths onto
  the figure canvas.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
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

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA = REPO / "benchmarks" / "result-data" / "official_5models_h100_2k_8k.json"
DEFAULT_OUT_DIR = REPO / "benchmarks" / "figures" / "out"

STEM_MEMORY = "fig-virtualfold-baseline-h100-memory"
STEM_TIME = "fig-virtualfold-baseline-h100-time"
STEMS: tuple[str, ...] = (STEM_MEMORY, STEM_TIME)

TITLES: dict[str, str] = {
    STEM_MEMORY: "Peak memory on H100 PCIe",
    STEM_TIME: "Compute time on H100 PCIe",
}

H100_HBM_CAP_GIB = 80.0

# Fixed 5-framework order and figstyle.PROGRAM / PALETTE encoding across both figures.
MODEL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "af3",
        "label": "AlphaFold 3",
        "color": fs.PROGRAM["official AF3"],
        "is_xla": True,
    },
    {
        "key": "boltz2",
        "label": "Boltz-2",
        "color": fs.PROGRAM["native Boltz-2"],
        "is_xla": False,
    },
    {
        "key": "bioir_boltz2",
        "label": "BioIR Boltz-2",
        "color": fs.PROGRAM["BioIR Boltz-2"],
        "is_xla": False,
    },
    {
        "key": "openfold3",
        "label": "OpenFold3",
        "color": fs.PROGRAM["native OpenFold3"],
        "is_xla": False,
    },
    {
        "key": "bioir_openfold3",
        "label": "BioIR OpenFold3",
        "color": fs.PALETTE["violet"],
        "is_xla": False,
    },
)


def load_json(path: Path) -> dict[str, Any]:
    """Load the audited five-framework H100 baseline JSON file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _stats(vals: list[float]) -> dict[str, Any] | None:
    if not vals:
        return None
    return {
        "n": len(vals),
        "values": list(vals),
        "median": float(statistics.median(vals)),
        "min": float(min(vals)),
        "max": float(max(vals)),
    }


def _err_bounds(stat: dict[str, Any]) -> tuple[float, float]:
    med = float(stat["median"])
    return max(0.0, med - float(stat["min"])), max(0.0, float(stat["max"]) - med)


def _nice_ceil(val: float, step: float) -> float:
    return float(math.ceil(max(val, step) / step) * step)


def aggregate_h100_5models(doc: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    """Aggregate audited H100 rows per ``(target, model)`` with strict counter separation."""
    rules = doc.get("comparison_rules", {})
    if rules.get("xla_to_pytorch_memory_ratio_permitted", True) is not False:
        raise ValueError("Dataset must set xla_to_pytorch_memory_ratio_permitted=False")
    if rules.get("cross_model_speedup_ratio_permitted", True) is not False:
        raise ValueError("Dataset must set cross_model_speedup_ratio_permitted=False")

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    seen_seeds: dict[tuple[str, str], set[int]] = {}
    for row in doc["rows"]:
        model_key = str(row["model"])
        target = str(row["target"])
        seed = int(row["seed"])
        if model_key == "af3":
            if row.get("peak_allocated_gib") is not None or row.get("peak_reserved_gib") is not None:
                raise ValueError(f"AF3 row {(target, seed)} must not carry PyTorch memory fields")
        else:
            if row.get("xla_peak_in_use_gib") is not None:
                raise ValueError(f"PyTorch row {(model_key, target, seed)} must not carry XLA memory field")

        key = (target, model_key)
        if seed in seen_seeds.setdefault(key, set()):
            raise ValueError(f"Duplicate row for {(target, model_key, seed)}")
        seen_seeds[key].add(seed)
        grouped.setdefault(key, []).append(row)

    agg: dict[tuple[str, str], dict[str, Any]] = {}
    for key, rows in grouped.items():
        rows_sorted = sorted(rows, key=lambda r: int(r["seed"]))
        statuses = {str(r["status"]) for r in rows_sorted}
        if len(statuses) != 1:
            raise ValueError(f"Mixed statuses for {key}: {statuses}")
        status = next(iter(statuses))
        fit_rows = [r for r in rows_sorted if r["status"] == "fit"]

        agg[key] = {
            "target": key[0],
            "model": key[1],
            "precision": str(rows_sorted[0]["precision"]),
            "recycles": int(rows_sorted[0]["recycles"]),
            "status": status,
            "failure_class": rows_sorted[0].get("failure_class"),
            "n_total": len(rows_sorted),
            "cold_s": _stats([float(r["cold_s"]) for r in fit_rows if r.get("cold_s") is not None]),
            "peak_allocated_gib": _stats(
                [float(r["peak_allocated_gib"]) for r in fit_rows if r.get("peak_allocated_gib") is not None]
            ),
            "peak_reserved_gib": _stats(
                [float(r["peak_reserved_gib"]) for r in fit_rows if r.get("peak_reserved_gib") is not None]
            ),
            "xla_peak_in_use_gib": _stats(
                [float(r["xla_peak_in_use_gib"]) for r in fit_rows if r.get("xla_peak_in_use_gib") is not None]
            ),
        }

    for tgt in doc["targets"]:
        t_key = str(tgt["target"])
        for spec in MODEL_SPECS:
            if (t_key, spec["key"]) not in agg:
                raise KeyError(f"Missing required audited entry {(t_key, spec['key'])}")
    return agg


def _format_gpu_label(doc: dict[str, Any]) -> str:
    hw = doc["hardware"]
    gpu_name = str(hw["gpu_name"]).strip()
    vram_gb = int(hw["vram_nominal_gb"])
    return f"{gpu_name} {vram_gb} GB"


def _skip_disclosure_parts(doc: dict[str, Any]) -> tuple[str, ...]:
    """Return a concise disclosure clause when any run was skipped after an earlier OOM."""
    has_boltz2_8k_skip = any(
        str(r.get("model")) == "boltz2"
        and str(r.get("target")) == "8k_8vb4"
        and str(r.get("status")) == "skipped_after_oom"
        for r in doc.get("rows", [])
    )
    if has_boltz2_8k_skip:
        return ("Boltz-2 skipped 8k after 4k OOM",)
    return ()


def build_memory_subtitle(doc: dict[str, Any]) -> str:
    """Build the single settings line for the memory figure via ``figstyle.settings``."""
    af3_src = doc["sources"]["official_af3"]
    return fs.settings(
        _format_gpu_label(doc),
        int(af3_src["samples"]),
        None,
        int(af3_src["steps"]),
        "AF3 hatched (XLA); PyTorch solid (alloc)",
        *_skip_disclosure_parts(doc),
    )


def build_time_subtitle(doc: dict[str, Any]) -> str:
    """Build the single settings line for the runtime figure via ``figstyle.settings``."""
    af3_src = doc["sources"]["official_af3"]
    pt_src = doc["sources"]["pytorch_4models"]
    af3_rec = int(af3_src["recycles"])
    pt_rec = int(pt_src["recycles"])
    af3_word = "recycle" if af3_rec == 1 else "recycles"
    pt_word = "recycle" if pt_rec == 1 else "recycles"
    return fs.settings(
        _format_gpu_label(doc),
        int(af3_src["samples"]),
        None,
        int(af3_src["steps"]),
        f"AF3 ({af3_rec} {af3_word}); PyTorch ({pt_rec} {pt_word})",
        *_skip_disclosure_parts(doc),
    )


def _add_shared_legends(
    fig,
    agg: dict[tuple[str, str], dict[str, Any]],
    *,
    center_x: float = 0.525,
) -> bool:
    """Place a clean frameless legend above the axes (row 1: 5 models, row 2: active statuses only).

    Returns ``True`` when the second status legend row is drawn.
    """
    model_handles: list[Patch] = []
    for spec in MODEL_SPECS:
        label = str(spec["label"])
        if spec["is_xla"]:
            model_handles.append(
                Patch(
                    facecolor="white",
                    edgecolor=spec["color"],
                    hatch="///",
                    linewidth=1.7,
                    label=label,
                )
            )
        else:
            model_handles.append(
                Patch(
                    facecolor=spec["color"],
                    edgecolor="black",
                    linewidth=1.4,
                    label=label,
                )
            )

    present_statuses = {str(entry["status"]) for entry in agg.values()}
    status_handles: list[Line2D] = []
    if present_statuses & {"oom", "skipped_after_oom"}:
        status_handles.append(
            Line2D(
                [0],
                [0],
                marker="X",
                linestyle="None",
                color=fs.PALETTE["red_strong"],
                markeredgecolor="black",
                markeredgewidth=0.9,
                markersize=9.5,
                label="OOM = GPU out of memory",
            )
        )
    if "missing" in present_statuses:
        status_handles.append(
            Line2D(
                [0],
                [0],
                marker="D",
                linestyle="None",
                color="white",
                markeredgecolor=fs.PALETTE["dark"],
                markeredgewidth=1.6,
                markersize=8.0,
                label="N/A = preflight timeout",
            )
        )

    leg_models = fig.legend(
        handles=model_handles,
        loc="upper center",
        bbox_to_anchor=(center_x, 0.844),
        ncol=len(model_handles),
        frameon=False,
        fontsize=11.8,
        columnspacing=1.35,
        handlelength=1.55,
        handletextpad=0.45,
    )
    if status_handles:
        fig.add_artist(leg_models)
        fig.legend(
            handles=status_handles,
            loc="upper center",
            bbox_to_anchor=(center_x, 0.782),
            ncol=len(status_handles),
            frameon=False,
            fontsize=10.8,
            columnspacing=1.8,
            handletextpad=0.4,
        )
        return True
    return False


def _print_audited_summary(doc: dict[str, Any], agg: dict[tuple[str, str], dict[str, Any]]) -> None:
    """Print every plotted value for independent verification (zero ratios)."""
    print(f"[{STEM_MEMORY}] & [{STEM_TIME}] Five-framework H100 PCIe 80 GB baselines")
    for tgt in doc["targets"]:
        t_key = str(tgt["target"])
        print(f"  target={t_key} ({tgt['pdb_id']}, N={int(tgt['tokens']):,})")
        for spec in MODEL_SPECS:
            entry = agg[(t_key, spec["key"])]
            st = entry["status"]
            if st == "fit":
                mem_stat = entry["xla_peak_in_use_gib"] if spec["is_xla"] else entry["peak_allocated_gib"]
                mem_tag = "xla_in_use" if spec["is_xla"] else "pt_alloc"
                c = entry["cold_s"]
                print(
                    f"    {spec['key']:15s} n={entry['n_total']} fit  | "
                    f"{mem_tag}={mem_stat['median']:.2f} GiB | "
                    f"cold_s={c['median']:.1f} [{c['min']:.1f}, {c['max']:.1f}]"
                )
            else:
                print(f"    {spec['key']:15s} n={entry['n_total']} status={st}")


def _draw_memory(doc: dict[str, Any], agg: dict[tuple[str, str], dict[str, Any]], out_dir: Path) -> list[Path]:
    """Figure 1: Grouped Peak memory & OOM across all 5 upstream frameworks on H100."""
    targets = doc["targets"]
    x_groups = np.arange(len(targets), dtype=float)
    x_labels = [f"{t['pdb_id']}\n(N={int(t['tokens']):,})" for t in targets]

    bar_w = 0.140
    slot_step = 0.158
    offsets = (np.arange(len(MODEL_SPECS)) - 2.0) * slot_step

    fig, ax = plt.subplots(figsize=(11.6, 5.8))
    fs.header(fig, TITLES[STEM_MEMORY], build_memory_subtitle(doc))
    has_status_row = _add_shared_legends(fig, agg, center_x=0.525)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.70 if has_status_row else 0.755, bottom=0.145)

    fit_mems = [
        float((agg[(str(t["target"]), s["key"])]["xla_peak_in_use_gib"] if s["is_xla"] else agg[(str(t["target"]), s["key"])]["peak_allocated_gib"])["max"])
        for t in targets
        for s in MODEL_SPECS
        if agg[(str(t["target"]), s["key"])]["status"] == "fit"
    ]
    y_top = max(96.0, _nice_ceil(max([*fit_mems, H100_HBM_CAP_GIB]) * 1.18, 10.0))

    # 80 GB H100 HBM reference line
    ax.axhline(H100_HBM_CAP_GIB, color=fs.PALETTE["dark"], linestyle="--", linewidth=1.8, zorder=2)
    ax.text(
        -0.46,
        H100_HBM_CAP_GIB + 2.2,
        f"{H100_HBM_CAP_GIB:.0f} GB H100",
        ha="left",
        va="bottom",
        fontsize=11.4,
        fontweight="bold",
        color=fs.PALETTE["dark"],
        zorder=6,
    )

    for t_idx, tgt in enumerate(targets):
        t_key = str(tgt["target"])
        for m_idx, spec in enumerate(MODEL_SPECS):
            entry = agg[(t_key, spec["key"])]
            xp = float(x_groups[t_idx] + offsets[m_idx])
            st = entry["status"]

            if st == "fit":
                mem_stat = entry["xla_peak_in_use_gib"] if spec["is_xla"] else entry["peak_allocated_gib"]
                med = float(mem_stat["median"])
                if spec["is_xla"]:
                    ax.bar(
                        xp,
                        med,
                        width=bar_w,
                        facecolor="white",
                        edgecolor=spec["color"],
                        hatch="///",
                        linewidth=2.0,
                        zorder=3,
                    )
                    lbl_color = spec["color"]
                else:
                    ax.bar(
                        xp,
                        med,
                        width=bar_w,
                        facecolor=spec["color"],
                        edgecolor="black",
                        linewidth=1.6,
                        zorder=3,
                    )
                    lbl_color = fs.INK
                ax.text(
                    xp,
                    med + 1.8,
                    f"{med:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=10.6,
                    fontweight="bold",
                    color=lbl_color,
                    zorder=5,
                )
            elif st in ("oom", "skipped_after_oom"):
                ax.scatter(
                    [xp],
                    [H100_HBM_CAP_GIB],
                    marker="X",
                    s=130,
                    color=fs.PALETTE["red_strong"],
                    edgecolor="black",
                    linewidth=0.95,
                    zorder=5,
                )
                ax.text(
                    xp,
                    H100_HBM_CAP_GIB + 4.3,
                    "OOM",
                    ha="center",
                    va="bottom",
                    fontsize=10.2,
                    fontweight="bold",
                    color=fs.PALETTE["red_strong"],
                    zorder=5,
                )
            elif st == "missing":
                ax.scatter(
                    [xp],
                    [4.2],
                    marker="D",
                    s=88,
                    color="white",
                    edgecolor=fs.PALETTE["dark"],
                    linewidth=1.6,
                    zorder=5,
                )
                ax.text(
                    xp,
                    8.5,
                    "N/A",
                    ha="center",
                    va="bottom",
                    fontsize=10.2,
                    fontweight="bold",
                    color=fs.PALETTE["dark"],
                    zorder=5,
                )
            else:
                raise ValueError(f"Unsupported status {st!r} for {(t_key, spec['key'])}")

    y_ticks = [0.0, 20.0, 40.0, 60.0, 80.0]
    ax.set_xticks(x_groups)
    ax.set_xticklabels(x_labels, fontsize=12.6)
    ax.set_xlim(-0.52, len(targets) - 0.48)
    ax.set_ylim(0.0, y_top)
    ax.set_yticks(y_ticks)
    ax.spines["left"].set_bounds(0.0, H100_HBM_CAP_GIB)
    ax.set_ylabel("Peak memory (GiB)", fontsize=14.4, y=(H100_HBM_CAP_GIB * 0.5) / y_top)
    fs.light_grid(ax, "y")

    return fs.save(fig, out_dir, STEM_MEMORY)


def _draw_time(doc: dict[str, Any], agg: dict[tuple[str, str], dict[str, Any]], out_dir: Path) -> list[Path]:
    """Figure 2: Grouped compute time across all 5 upstream frameworks on H100."""
    targets = doc["targets"]
    x_groups = np.arange(len(targets), dtype=float)
    x_labels = [f"{t['pdb_id']}\n(N={int(t['tokens']):,})" for t in targets]

    bar_w = 0.140
    slot_step = 0.158
    offsets = (np.arange(len(MODEL_SPECS)) - 2.0) * slot_step

    fig, ax = plt.subplots(figsize=(11.6, 5.8))
    fs.header(fig, TITLES[STEM_TIME], build_time_subtitle(doc))
    has_status_row = _add_shared_legends(fig, agg, center_x=0.525)
    fig.subplots_adjust(left=0.095, right=0.985, top=0.70 if has_status_row else 0.755, bottom=0.145)

    fit_times = [
        float(agg[(str(t["target"]), s["key"])]["cold_s"]["max"])
        for t in targets
        for s in MODEL_SPECS
        if agg[(str(t["target"]), s["key"])]["status"] == "fit"
    ]
    y_top_tick = max(1400.0, _nice_ceil(max(fit_times) * 1.08, 200.0))
    y_top = y_top_tick + 35.0

    marker_y = y_top * 0.044
    label_y = y_top * 0.090

    for t_idx, tgt in enumerate(targets):
        t_key = str(tgt["target"])
        for m_idx, spec in enumerate(MODEL_SPECS):
            entry = agg[(t_key, spec["key"])]
            xp = float(x_groups[t_idx] + offsets[m_idx])
            st = entry["status"]

            if st == "fit":
                c_stat = entry["cold_s"]
                med = float(c_stat["median"])
                lo, hi = _err_bounds(c_stat)
                if spec["is_xla"]:
                    ax.bar(
                        xp,
                        med,
                        width=bar_w,
                        facecolor="white",
                        edgecolor=spec["color"],
                        hatch="///",
                        linewidth=2.0,
                        zorder=3,
                    )
                    lbl_color = spec["color"]
                else:
                    ax.bar(
                        xp,
                        med,
                        width=bar_w,
                        facecolor=spec["color"],
                        edgecolor="black",
                        linewidth=1.6,
                        zorder=3,
                    )
                    lbl_color = fs.INK
                if entry["n_total"] > 1 and (lo > 0.0 or hi > 0.0):
                    ax.errorbar(
                        xp,
                        med,
                        yerr=[[lo], [hi]],
                        fmt="none",
                        ecolor="black",
                        elinewidth=1.6,
                        capsize=4.0,
                        zorder=4,
                    )
                ax.text(
                    xp,
                    float(c_stat["max"]) + y_top * 0.020,
                    f"{int(round(med)):,}",
                    ha="center",
                    va="bottom",
                    fontsize=10.6,
                    fontweight="bold",
                    color=lbl_color,
                    zorder=5,
                )
            elif st in ("oom", "skipped_after_oom"):
                ax.scatter(
                    [xp],
                    [marker_y],
                    marker="X",
                    s=130,
                    color=fs.PALETTE["red_strong"],
                    edgecolor="black",
                    linewidth=0.95,
                    zorder=5,
                )
                ax.text(
                    xp,
                    label_y,
                    "OOM",
                    ha="center",
                    va="bottom",
                    fontsize=10.2,
                    fontweight="bold",
                    color=fs.PALETTE["red_strong"],
                    zorder=5,
                )
            elif st == "missing":
                ax.scatter(
                    [xp],
                    [marker_y],
                    marker="D",
                    s=88,
                    color="white",
                    edgecolor=fs.PALETTE["dark"],
                    linewidth=1.6,
                    zorder=5,
                )
                ax.text(
                    xp,
                    label_y,
                    "N/A",
                    ha="center",
                    va="bottom",
                    fontsize=10.2,
                    fontweight="bold",
                    color=fs.PALETTE["dark"],
                    zorder=5,
                )
            else:
                raise ValueError(f"Unsupported status {st!r} for {(t_key, spec['key'])}")

    y_ticks = np.arange(0.0, y_top_tick + 1.0, 200.0)
    ax.set_xticks(x_groups)
    ax.set_xticklabels(x_labels, fontsize=12.6)
    ax.set_xlim(-0.52, len(targets) - 0.48)
    ax.set_ylim(0.0, y_top)
    ax.set_yticks(y_ticks)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{int(round(val)):,}"))
    ax.spines["left"].set_bounds(0.0, y_top_tick)
    ax.set_ylabel("Compute time (s)", fontsize=14.4, y=(y_top_tick * 0.5) / y_top)
    fs.light_grid(ax, "y")

    return fs.save(fig, out_dir, STEM_TIME)


def draw(doc: dict[str, Any], out_dir: Path) -> list[Path]:
    """Render both separated H100 five-framework figures in ``figures4papers`` style."""
    fs.apply("compact")
    agg = aggregate_h100_5models(doc)
    _print_audited_summary(doc, agg)
    written: list[Path] = []
    written.extend(_draw_memory(doc, agg, out_dir))
    written.extend(_draw_time(doc, agg, out_dir))
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help="Path to audited five-framework H100 JSON dataset.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for 300 dpi PNG and header-free PDF files.",
    )
    args = parser.parse_args(argv)
    doc = load_json(args.data)
    draw(doc, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
