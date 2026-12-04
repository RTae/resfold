"""Plot 4 standalone Host-GPU communication figures from resfold_comm_bench.py JSON.

Renders four single-panel ``figures4papers`` PNG (300 dpi with header and footnotes) +
header-free PDF pairs under ``--out-dir``:

  1. ``fig-comm-trunk-breakdown``
  2. ``fig-comm-trunk-bandwidth``
  3. ``fig-comm-diff-breakdown``
  4. ``fig-comm-diff-bandwidth``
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
from matplotlib.patches import Patch  # noqa: E402

STEMS: tuple[str, ...] = (
    "fig-comm-trunk-breakdown",
    "fig-comm-trunk-bandwidth",
    "fig-comm-diff-breakdown",
    "fig-comm-diff-bandwidth",
)

TITLES: dict[str, str] = {
    "fig-comm-trunk-breakdown": "Trunk Z block time: compute vs. pack/unpack vs. PCIe wait",
    "fig-comm-trunk-bandwidth": "Trunk Z PCIe traffic, link utilization, and overlap",
    "fig-comm-diff-breakdown": "Diffusion L time: attention vs. CPU gather vs. PCIe wait",
    "fig-comm-diff-bandwidth": "Diffusion L PCIe traffic, link utilization, and overlap",
}

COLOR_COMPUTE = fs.PALETTE["blue_secondary"]
COLOR_OVERHEAD = fs.PALETTE["orange"]
COLOR_WAIT = fs.PALETTE["red_strong"]
COLOR_PRIMARY = fs.PALETTE["blue_main"]
COLOR_TEAL = fs.PALETTE["teal"]
COLOR_GREEN = fs.PALETTE["green_4"]
COLOR_GRAY = fs.PALETTE["gray"]
COLOR_DARK = fs.PALETTE["dark"]
COLOR_INK = fs.PALETTE["ink"]
WHITE_PILL = {"facecolor": "white", "edgecolor": "none", "alpha": 0.90, "pad": 0.35}

TRUNK_ARM_LABELS = {
    "bf16_resident": "BF16 res.",
    "bf16_offload": "BF16 off.",
    "bf16_offload_no_overlap": "BF16 off. (serial)",
    "mxfp8_i4lo": "MXFP8+I4",
    "mxfp8_i4lo_no_overlap": "MXFP8+I4 (serial)",
    "int4_i8lo": "INT4+I8",
}

DIFF_ARM_LABELS = {
    "bf16_resident": "BF16 res.",
    "bf16_offload": "BF16 off.",
    "bf16_offload_no_overlap": "BF16 off. (serial)",
    "int4_gpu": "INT4 GPU",
    "u2max_3d": "u2+3D",
    "u2max_3d_no_overlap": "u2+3D (serial)",
    "head_mixed": "Head mix",
}

TRUNK_TRAFFIC_ARMS = (
    ("bf16_offload", "BF16 host offload", COLOR_GRAY),
    ("mxfp8_i4lo", "MXFP8 GPU + INT4 CPU (ov. ON)", COLOR_PRIMARY),
    ("mxfp8_i4lo_no_overlap", "MXFP8 GPU + INT4 CPU (ov. OFF)", COLOR_OVERHEAD),
    ("int4_i8lo", "INT4 GPU + INT8 CPU (ov. ON)", COLOR_TEAL),
)

DIFF_TRAFFIC_ARMS = (
    ("bf16_offload", "BF16 host offload", COLOR_GRAY),
    ("u2max_3d", "2-bit u2_max + INT4 3D (ov. ON)", COLOR_PRIMARY),
    ("u2max_3d_no_overlap", "2-bit u2_max + INT4 3D (ov. OFF)", COLOR_OVERHEAD),
    ("head_mixed", "384-head tiered (15% INT4 + 15% 3D)", COLOR_GREEN),
)


def _fmt_tok(n: int) -> str:
    return f"{n // 1024}k ({n:,})" if n >= 1024 and n % 1024 == 0 else f"N={n:,}"


def _fmt_sec(sec: float) -> str:
    if sec < 0.2:
        return f"{sec * 1e3:.0f}ms"
    if sec < 10.0:
        return f"{sec:.2f}s"
    if sec < 100.0:
        return f"{sec:.1f}s"
    return f"{sec:.0f}s"


def _fmt_gib(gib: float) -> str:
    if gib < 0.05:
        return f"{gib * 1024:.0f}M"
    if gib < 10.0:
        return f"{gib:.2f}G"
    if gib < 100.0:
        return f"{gib:.1f}G"
    return f"{gib:.0f}G"


def _subtitle(doc: dict[str, Any]) -> str:
    hw = doc.get("hardware") or {}
    cfg = doc.get("config") or {}
    pc = doc.get("pcie_ceiling") or {}
    gpu = str(hw.get("gpu_name") or "CPU").replace("NVIDIA ", "")
    peak_txt = (
        f"PCIe ceiling H2D {pc['h2d_gib_per_s']:.1f} / D2H {pc['d2h_gib_per_s']:.1f} GiB/s"
        if pc.get("h2d_gib_per_s") and pc.get("d2h_gib_per_s")
        else "CPU reference / no CUDA PCIe probe"
    )
    return f"{gpu}  |  warmup={cfg.get('warmup', 1)}, repeats={cfg.get('repeats', 3)}  |  {peak_txt}"


def _ordered_tokens(section: dict[str, Any]) -> list[str]:
    return sorted(section.keys(), key=lambda s: int(s))


def _draw_breakdown(
    doc: dict[str, Any],
    *,
    section_key: str,
    stem: str,
    arm_labels: dict[str, str],
    mid_field: str,
    mid_label: str,
    ref_priority: tuple[str, ...],
    ylabel: str,
    footnote_txt: str,
    out_dir: Path,
) -> list[Path]:
    section = doc.get(section_key) or {}
    tok_keys = _ordered_tokens(section)
    if not tok_keys:
        raise ValueError(f"Missing {section_key!r} data in communication JSON")

    all_arms = list(dict.fromkeys(a for tk in tok_keys for a in section[tk]))
    n_tok = len(tok_keys)
    n_arm = len(all_arms)

    fig, ax = plt.subplots(figsize=(max(14.2, 3.6 * n_tok), 7.1))
    fig.subplots_adjust(left=0.095, right=0.985, top=0.73, bottom=0.27)
    fs.header(fig, TITLES[stem], _subtitle(doc))

    group_step = n_arm + 1.5
    xs_centers: list[float] = []
    bar_x: list[float] = []
    bar_lbl: list[str] = []
    max_pct = 115.0

    ax.axhline(100.0, color=COLOR_DARK, linestyle="--", linewidth=1.2, alpha=0.85, zorder=2)

    for gi, tk in enumerate(tok_keys):
        arms_map = section[tk]
        ref_wall = None
        for cand in ref_priority:
            r = arms_map.get(cand)
            if r and r.get("status") == "fit" and float(r.get("wall_median_s") or 0) > 0:
                ref_wall = float(r["wall_median_s"])
                break
        if ref_wall is None:
            fit_walls = [float(r["wall_median_s"]) for r in arms_map.values() if r.get("status") == "fit" and float(r.get("wall_median_s") or 0) > 0]
            ref_wall = fit_walls[0] if fit_walls else 1.0

        base_x = gi * group_step
        xs_centers.append(base_x + 0.5 * (n_arm - 1))
        for ai, arm in enumerate(all_arms):
            x = base_x + ai
            bar_x.append(x)
            bar_lbl.append(arm_labels.get(arm, arm))
            rec = arms_map.get(arm)
            if not rec or rec.get("status") != "fit":
                ax.scatter([x], [6.0], color=COLOR_WAIT, marker="X", s=95, edgecolors="black", zorder=5)
                ax.text(x, 12.0, "OOM", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=COLOR_WAIT, bbox=WHITE_PILL, zorder=6)
                continue

            wall = float(rec["wall_median_s"])
            comp = float(rec.get("compute_s") or 0.0)
            mid = float(rec.get(mid_field) or 0.0)
            wait = float(rec.get("exposed_wait_s") or 0.0)

            scale = 100.0 / ref_wall if ref_wall > 0 else 100.0
            p_comp = comp * scale
            p_mid = mid * scale
            p_wait = wait * scale
            tot_p = p_comp + p_mid + p_wait
            max_pct = max(max_pct, tot_p + 18.0)

            ax.bar(x, p_comp, width=0.66, color=COLOR_COMPUTE, edgecolor="black", linewidth=0.8, zorder=3)
            if p_mid > 0:
                ax.bar(x, p_mid, bottom=p_comp, width=0.66, color=COLOR_OVERHEAD, edgecolor="black", linewidth=0.8, zorder=3)
            if p_wait > 0:
                ax.bar(x, p_wait, bottom=p_comp + p_mid, width=0.66, color=COLOR_WAIT, edgecolor="black", linewidth=0.8, zorder=3)

            w_pct = float(rec.get("wait_pct_of_wall") or 0.0)
            lbl = f"{_fmt_sec(wall)}\n{w_pct:.1f}%w" if w_pct >= 0.05 else f"{_fmt_sec(wall)}\n0%w"
            ax.text(
                x,
                tot_p + 2.2,
                lbl,
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold" if arm in ("mxfp8_i4lo", "u2max_3d", "head_mixed") else "normal",
                color=COLOR_PRIMARY if arm in ("mxfp8_i4lo", "u2max_3d", "head_mixed") else COLOR_INK,
                bbox=WHITE_PILL,
                zorder=6,
            )

    ax.set_xticks(bar_x)
    ax.set_xticklabels(bar_lbl, fontsize=8.2, rotation=34, ha="right")
    for gi, (cx, tk) in enumerate(zip(xs_centers, tok_keys, strict=True)):
        ax.text(cx, -0.275, _fmt_tok(int(tk)), transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9.8, fontweight="bold", color=COLOR_INK)
        if gi < n_tok - 1:
            ax.axvline((gi + 1) * group_step - 1.25, color=COLOR_GRAY, linestyle=":", linewidth=1.1, alpha=0.7, zorder=2)

    ax.set_ylim(0.0, max_pct)
    ax.set_xlim(-0.7, (n_tok - 1) * group_step + n_arm - 0.3)
    ax.set_ylabel(ylabel, fontsize=12.5)
    fs.light_grid(ax, axis="y")
    ax.legend(
        handles=[
            Patch(facecolor=COLOR_COMPUTE, edgecolor="black", label="GPU compute / attention"),
            Patch(facecolor=COLOR_OVERHEAD, edgecolor="black", label=mid_label),
            Patch(facecolor=COLOR_WAIT, edgecolor="black", label="Exposed PCIe wait (%w labeled above bars)"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.0, 1.18),
        ncol=3,
        frameon=False,
        fontsize=9.3,
    )
    fs.footnote(fig, footnote_txt)
    return fs.save(fig, out_dir, stem)


def _draw_bandwidth(
    doc: dict[str, Any],
    *,
    section_key: str,
    stem: str,
    arm_specs: tuple[tuple[str, str, str], ...],
    ylabel: str,
    footnote_txt: str,
    out_dir: Path,
) -> list[Path]:
    section = doc.get(section_key) or {}
    tok_keys = _ordered_tokens(section)
    if not tok_keys:
        raise ValueError(f"Missing {section_key!r} data in communication JSON")

    active_specs = [spec for spec in arm_specs if any(spec[0] in section[tk] for tk in tok_keys)]
    if not active_specs:
        active_specs = [(arm, arm, COLOR_PRIMARY) for arm in section[tok_keys[0]]]

    n_tok = len(tok_keys)
    n_arm = len(active_specs)
    fig, ax = plt.subplots(figsize=(max(11.6, 2.8 * n_tok), 6.8))
    fig.subplots_adjust(left=0.115, right=0.98, top=0.73, bottom=0.20)
    fs.header(fig, TITLES[stem], _subtitle(doc))

    w = min(0.75 / max(1, n_arm), 0.22)
    xs = np.arange(n_tok, dtype=float)
    pos_vals: list[float] = []

    for ai, (arm, lbl, col) in enumerate(active_specs):
        offset = (ai - 0.5 * (n_arm - 1)) * w
        vals: list[float] = []
        valid_x: list[float] = []
        valid_recs: list[dict[str, Any]] = []
        for gi, tk in enumerate(tok_keys):
            rec = section[tk].get(arm)
            if not rec or rec.get("status") != "fit":
                continue
            gib = float(rec.get("total_gib") or 0.0)
            if gib > 0:
                valid_x.append(float(xs[gi] + offset))
                vals.append(gib)
                valid_recs.append(rec)
                pos_vals.append(gib)
        if valid_x:
            ax.bar(valid_x, vals, width=w * 0.92, color=col, edgecolor="black", linewidth=0.85, label=lbl, zorder=3)
            for x, gib, rec in zip(valid_x, vals, valid_recs, strict=True):
                util = rec.get("h2d_util_pct")
                ov = rec.get("overlap_pct")
                parts = [_fmt_gib(gib)]
                if util is not None:
                    parts.append(f"{float(util):.0f}%bw")
                if ov is not None:
                    parts.append(f"{float(ov):.0f}%ov")
                ax.text(
                    x,
                    gib * 1.16,
                    "\n".join(parts),
                    ha="center",
                    va="bottom",
                    fontsize=7.9,
                    fontweight="bold" if arm in ("mxfp8_i4lo", "u2max_3d") else "normal",
                    color=col if col != COLOR_GRAY else COLOR_DARK,
                    bbox=WHITE_PILL,
                    zorder=6,
                )

    ax.set_yscale("log")
    lo_y = min(pos_vals) * 0.45 if pos_vals else 1e-3
    hi_y = max(pos_vals) * 4.5 if pos_vals else 10.0
    ax.set_ylim(max(1e-4, lo_y), max(1e-2, hi_y))
    ax.set_xticks(xs)
    ax.set_xticklabels([_fmt_tok(int(tk)) for tk in tok_keys], fontsize=10.0)
    ax.set_xlabel("Sequence length bucket N", fontsize=12.5)
    ax.set_ylabel(ylabel, fontsize=12.5)
    fs.light_grid(ax, axis="y")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.18), ncol=2, frameon=False, fontsize=9.3)
    fs.footnote(fig, footnote_txt)
    return fs.save(fig, out_dir, stem)


def render_all(data_path: Path, out_dir: Path) -> list[Path]:
    """Load ``resfold_comm_bench.py`` JSON and render all 4 standalone communication plots."""
    doc = json.loads(Path(data_path).read_text(encoding="utf-8"))
    fs.apply()
    paths: list[Path] = []
    if doc.get("trunk_z"):
        paths.extend(
            _draw_breakdown(
                doc,
                section_key="trunk_z",
                stem="fig-comm-trunk-breakdown",
                arm_labels=TRUNK_ARM_LABELS,
                mid_field="quant_s",
                mid_label="GPU pack/unpack kernels (quant_s)",
                ref_priority=("bf16_offload", "bf16_resident"),
                ylabel="Normalized block time\n(% of BF16 offload = 100%)",
                footnote_txt="Separates Triton pack/unpack kernel time from exposed PCIe wait across overlap ON and OFF schedules.",
                out_dir=out_dir,
            )
        )
        paths.extend(
            _draw_bandwidth(
                doc,
                section_key="trunk_z",
                stem="fig-comm-trunk-bandwidth",
                arm_specs=TRUNK_TRAFFIC_ARMS,
                ylabel="Trunk Z PCIe H2D + D2H\nper block (GiB, log)",
                footnote_txt="Bar labels list PCIe GiB moved, H2D % of card Gen5 peak (%bw), and async copy overlap % (%ov).",
                out_dir=out_dir,
            )
        )
    if doc.get("diffusion_l"):
        paths.extend(
            _draw_breakdown(
                doc,
                section_key="diffusion_l",
                stem="fig-comm-diff-breakdown",
                arm_labels=DIFF_ARM_LABELS,
                mid_field="cpu_pack_s",
                mid_label="CPU tile gather / staging (cpu_pack_s)",
                ref_priority=("bf16_offload", "bf16_resident"),
                ylabel="Normalized 200-step time\n(% of BF16 offload = 100%)",
                footnote_txt="Projected 200 steps (68 low-noise + 132 high-noise). High-noise steps move 0 host bytes for 3D arms.",
                out_dir=out_dir,
            )
        )
        paths.extend(
            _draw_bandwidth(
                doc,
                section_key="diffusion_l",
                stem="fig-comm-diff-bandwidth",
                arm_specs=DIFF_TRAFFIC_ARMS,
                ylabel="Diffusion L H2D traffic\nper 200 steps (GiB, log)",
                footnote_txt="INT4 GPU moves 0 host bytes and is omitted from log traffic. Sparse 3D H2D shrinks relative to N^2 BF16 as O(1/N).",
                out_dir=out_dir,
            )
        )
    return paths


def main(argv: list[str] | None = None) -> list[Path]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="JSON output from resfold_comm_bench.py")
    ap.add_argument("--out-dir", type=Path, required=True, help="Directory to write PNG/PDF figures")
    args = ap.parse_args(argv)
    return render_all(args.data, args.out_dir)


if __name__ == "__main__":
    main()
