"""Plot macro GPU/CPU memory + PCIe timeline and micro stream-overlap Gantt figures.

Reads one or more ``timeline.json`` traces emitted by ``resfold_benchmark.py --trace-timeline``
(grouped per model) and writes two ``figures4papers`` PNG (300 dpi) + header-free PDF pairs per
model into ``--out-dir``:

1. ``fig-timeline-macro-<model>``: Whole-fold GPU memory (allocated/reserved), CPU host memory
   (VmRSS + pinned VmLck), PCIe throughput (H2D + D2H GiB/s), and exposed GPU wait (%) over wall
   time ``t (s)``, with shaded phase bands (Trunk, Diffusion, Heads).
2. ``fig-timeline-micro-<model>``: Zoomed millisecond stream-overlap Gantt across Trunk and
   low-noise Diffusion windows showing PCIe H2D, PCIe D2H, pack/unpack kernels, and exposed GPU
   stalls side by side.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402

fs.apply()

ARM_ORDER: tuple[str, ...] = (
    "control_bf16",
    "resfold_mxfp8_int4",
    "resfold_mxfp8_head_mixed",
    "resfold_int4_int4",
    "resfold_int4_head_mixed",
    "resfold_int4_u2_only",
)

ARM_STYLE: dict[str, dict[str, Any]] = {
    "control_bf16": {"label": "BF16 offload", "color": fs.PALETTE["gray"], "ls": "--", "lw": 2.0},
    "resfold_mxfp8_int4": {"label": "MXFP8 + INT4", "color": fs.PALETTE["blue_secondary"], "ls": "-", "lw": 2.1},
    "resfold_mxfp8_head_mixed": {"label": "MXFP8 + head-mixed", "color": fs.PALETTE["teal"], "ls": "-.", "lw": 1.9},
    "resfold_int4_int4": {"label": "INT4 + INT4", "color": fs.PALETTE["blue_main"], "ls": "-", "lw": 2.3},
    "resfold_int4_head_mixed": {"label": "INT4 + head-mixed", "color": fs.PALETTE["green_4"], "ls": "-.", "lw": 1.9},
    "resfold_int4_u2_only": {"label": "INT4 + UINT2", "color": fs.PALETTE["green_2"], "ls": "-", "lw": 2.0},
}

MODEL_DISPLAY: dict[str, str] = {
    "af3": "AlphaFold 3",
    "boltz2": "Boltz-2",
    "openfold3": "OpenFold3",
}

PHASE_BAND_COLOR: dict[str, str] = {
    "embedding": "#f3f4f6",
    "trunk": "#eef4fb",
    "diffusion": "#eef7f1",
    "heads": "#fdf4e7",
}

MICRO_LANES: tuple[tuple[str, str, str], ...] = (
    ("stall", "GPU Stall", fs.PALETTE["red_strong"]),
    ("quant", "Pack / Unpack", fs.PALETTE["violet"]),
    ("compute", "GPU Compute", fs.PALETTE["green_4"]),
    ("h2d", "PCIe H2D", fs.PALETTE["blue_main"]),
    ("d2h", "PCIe D2H", fs.PALETTE["teal"]),
)


def _short_gpu(name: str | None) -> str:
    if not name:
        return "GPU"
    s = str(name)
    for token in ("NVIDIA ", "Blackwell Server Edition", "Server Edition"):
        s = s.replace(token, "")
    return " ".join(s.split())


def _target_label(meta: Mapping[str, Any]) -> str:
    pdb = str(meta.get("pdb_id") or meta.get("case") or "").upper()
    tok = meta.get("tokens")
    if tok:
        return f"{pdb} (N={int(tok):,})"
    return pdb or "target"


def _arm_label(arm: str) -> str:
    return ARM_STYLE.get(arm, {}).get("label", arm)


def _arm_style(arm: str, idx: int) -> dict[str, Any]:
    if arm in ARM_STYLE:
        return ARM_STYLE[arm]
    fallback_colors = [
        fs.PALETTE["blue_main"],
        fs.PALETTE["green_4"],
        fs.PALETTE["red_strong"],
        fs.PALETTE["violet"],
    ]
    return {"label": arm, "color": fallback_colors[idx % len(fallback_colors)], "ls": "-", "lw": 2.0}


def load_traces(paths: Sequence[Path]) -> dict[str, list[dict[str, Any]]]:
    """Load ``timeline.json`` files (or recursively discover them under directories) grouped by model."""
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            files.extend(sorted(p.rglob("timeline.json")))
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"trace path does not exist: {p}")
    if not files:
        raise ValueError("no timeline.json files found")

    by_model: dict[str, list[dict[str, Any]]] = {}
    for fp in files:
        doc = json.loads(fp.read_text(encoding="utf-8"))
        meta = doc.get("meta") or {}
        model = str(meta.get("model") or "unknown")
        by_model.setdefault(model, []).append(doc)

    order_map = {arm: i for i, arm in enumerate(ARM_ORDER)}
    for model, docs in by_model.items():
        docs.sort(key=lambda d: (order_map.get(str((d.get("meta") or {}).get("arm", "")), 999), str(d.get("meta"))))
    return by_model


def draw_macro_timeline(
    model: str,
    traces: Sequence[Mapping[str, Any]],
    out_dir: Path,
) -> list[Path]:
    """Render 5-track whole-fold timeline: GPU VRAM, CPU RAM/Pinned, PCIe BW, GPU Compute %, and Exposed GPU Stall %."""
    if not traces:
        raise ValueError(f"no traces for model {model!r}")
    stem = f"fig-timeline-macro-{model}"
    meta0 = traces[0].get("meta") or {}
    model_name = MODEL_DISPLAY.get(model, model)
    title = f"{model_name} Resource and Compute Timeline"
    subtitle = (
        f"{_short_gpu(meta0.get('gpu_name'))} · {_target_label(meta0)} · "
        f"1 GPU, {meta0.get('samples', 5)}x{meta0.get('steps', 200)} steps"
    )

    fig, axes = plt.subplots(5, 1, figsize=(12.2, 11.4), sharex=True)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.835, bottom=0.065, hspace=0.30)
    fs.header(fig, title, subtitle)

    # Pick primary reference trace for subtle background phase shading (prefer INT4+INT4, else first).
    ref_trace = next(
        (t for t in traces if (t.get("meta") or {}).get("arm") == "resfold_int4_int4"),
        traces[0],
    )
    ref_spans = ref_trace.get("phase_spans") or []

    max_t = max(float(t.get("wall_s") or 0.0) for t in traces)
    max_t = max(max_t, 1.0)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fs.light_grid(ax, axis="y")
        for sp in ref_spans:
            ph = str(sp.get("phase") or "")
            s0, s1 = float(sp.get("start_s", 0.0)), float(sp.get("end_s", 0.0))
            if s1 > s0:
                ax.axvspan(s0, s1, color=PHASE_BAND_COLOR.get(ph, "#f7f7f7"), alpha=0.55, zorder=0)
                ax.axvline(s1, color=fs.PALETTE["neutral"], lw=0.7, ls=":", alpha=0.7, zorder=1)

    ax_gpu, ax_cpu, ax_bw, ax_comp, ax_wait = axes
    gpu_max = 1.0
    cpu_max = 1.0
    bw_max = 1.0
    has_pinned = False

    legend_handles: list[Any] = []
    for idx, tr in enumerate(traces):
        meta = tr.get("meta") or {}
        arm = str(meta.get("arm") or f"arm_{idx}")
        st = _arm_style(arm, idx)
        samples = tr.get("samples") or []
        bins = tr.get("bins_1s") or []

        if samples:
            ts = np.asarray([float(s["t_s"]) for s in samples], dtype=float)
            g_alloc = np.asarray([float(s["gpu_alloc_gib"]) for s in samples], dtype=float)
            c_rss = np.asarray([float(s["cpu_rss_gib"]) for s in samples], dtype=float)
            ax_gpu.plot(ts, g_alloc, color=st["color"], ls=st["ls"], lw=st["lw"], zorder=3)
            ax_cpu.plot(ts, c_rss, color=st["color"], ls=st["ls"], lw=st["lw"], zorder=3)
            gpu_max = max(gpu_max, float(np.max(g_alloc)))
            cpu_max = max(cpu_max, float(np.max(c_rss)))

            pinned_vals = [s.get("cpu_pinned_gib") for s in samples]
            if any(v is not None for v in pinned_vals):
                has_pinned = True
                c_pin = np.asarray([0.0 if v is None else float(v) for v in pinned_vals], dtype=float)
                ax_cpu.plot(ts, c_pin, color=st["color"], ls=":", lw=1.3, alpha=0.85, zorder=2)

        if bins:
            tb = np.asarray([float(b["t_mid_s"]) for b in bins], dtype=float)
            bw = np.asarray([float(b["h2d_gib_per_s"]) + float(b["d2h_gib_per_s"]) for b in bins], dtype=float)
            comp_pct = np.asarray([100.0 * float(b.get("compute_busy_frac") or 0.0) for b in bins], dtype=float)
            wait_pct = np.asarray([100.0 * float(b["stall_busy_frac"]) for b in bins], dtype=float)
            ax_bw.plot(tb, bw, color=st["color"], ls=st["ls"], lw=max(1.4, st["lw"] - 0.3), alpha=0.92, zorder=3)
            ax_comp.plot(tb, comp_pct, color=st["color"], ls=st["ls"], lw=max(1.4, st["lw"] - 0.3), alpha=0.92, zorder=3)
            ax_wait.plot(tb, wait_pct, color=st["color"], ls=st["ls"], lw=max(1.4, st["lw"] - 0.3), alpha=0.92, zorder=3)
            bw_max = max(bw_max, float(np.max(bw)))

        legend_handles.append(Line2D([0], [0], color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"]))

    if has_pinned:
        legend_handles.append(Line2D([0], [0], color=fs.PALETTE["ink"], ls=":", lw=1.3, label="Pinned CPU"))

    # Phase text badges at the top of Panel (a)
    ax_gpu.set_ylim(0.0, gpu_max * 1.18)
    for sp in ref_spans:
        ph = str(sp.get("phase") or "")
        s0, s1 = float(sp.get("start_s", 0.0)), float(sp.get("end_s", 0.0))
        if s1 - s0 >= max_t * 0.03:
            ax_gpu.text(
                0.5 * (s0 + s1),
                gpu_max * 1.11,
                ph.capitalize(),
                ha="center",
                va="center",
                fontsize=8.8,
                fontweight="bold",
                color=fs.PALETTE["dark"],
            )

    ax_gpu.set_ylabel("GPU VRAM (GiB)", fontsize=9.8)
    ax_cpu.set_ylabel("CPU RAM (GiB)", fontsize=9.8)
    ax_cpu.set_ylim(0.0, cpu_max * 1.15)
    ax_bw.set_ylabel("PCIe H2D+D2H\n(GiB/s)", fontsize=9.6)
    ax_bw.set_ylim(0.0, bw_max * 1.15)
    ax_comp.set_ylabel("GPU Compute\n(%)", fontsize=9.6)
    ax_comp.set_ylim(0.0, 105.0)
    ax_wait.set_ylabel("Exposed GPU\nStall (%)", fontsize=9.6)
    ax_wait.set_ylim(0.0, 105.0)
    ax_wait.set_xlim(0.0, max_t * 1.01)
    ax_wait.set_xlabel("Wall time from fold start (s)", fontsize=10.5)

    ax_gpu.set_title("(a) GPU Allocated Memory", loc="left", fontsize=10.2, fontweight="bold", pad=4)
    ax_cpu.set_title("(b) CPU Host Memory (VmRSS solid, Pinned dotted)", loc="left", fontsize=10.2, fontweight="bold", pad=4)
    ax_bw.set_title("(c) Host-GPU PCIe Bandwidth (1 s bins)", loc="left", fontsize=10.2, fontweight="bold", pad=4)
    ax_comp.set_title("(d) GPU Compute Activity (1 s bins)", loc="left", fontsize=10.2, fontweight="bold", pad=4)
    ax_wait.set_title("(e) Exposed GPU Stall Share (1 s bins)", loc="left", fontsize=10.2, fontweight="bold", pad=4)

    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.905),
        ncol=min(4, len(legend_handles)),
        frameon=False,
        fontsize=9.4,
    )
    return fs.save(fig, out_dir, stem)


def _window_lane_spans(win: Mapping[str, Any]) -> dict[str, list[tuple[float, float]]]:
    spans: dict[str, list[tuple[float, float]]] = {"stall": [], "quant": [], "compute": [], "h2d": [], "d2h": []}
    for ev in win.get("stalls") or ():
        s, e = float(ev["start_ms"]), float(ev["end_ms"])
        if e > s:
            spans["stall"].append((s, e - s))
    for ev in win.get("kernels") or ():
        s, e = float(ev["start_ms"]), float(ev["end_ms"])
        if e > s:
            spans["quant"].append((s, e - s))
    for ev in win.get("computes") or ():
        s, e = float(ev["start_ms"]), float(ev["end_ms"])
        if e > s:
            spans["compute"].append((s, e - s))
    for ev in win.get("copies") or ():
        s, e = float(ev["start_ms"]), float(ev["end_ms"])
        if e <= s:
            continue
        if ev.get("kind") == "load":
            spans["h2d"].append((s, e - s))
        elif ev.get("kind") == "store":
            spans["d2h"].append((s, e - s))
    return spans


def draw_micro_overlap(
    model: str,
    traces: Sequence[Mapping[str, Any]],
    out_dir: Path,
) -> list[Path]:
    """Render zoomed millisecond stream-overlap Gantt for Trunk (left) and Diffusion (right)."""
    if not traces:
        raise ValueError(f"no traces for model {model!r}")
    stem = f"fig-timeline-micro-{model}"
    meta0 = traces[0].get("meta") or {}
    model_name = MODEL_DISPLAY.get(model, model)
    title = f"{model_name} Stream Overlap Timeline"
    subtitle = f"{_short_gpu(meta0.get('gpu_name'))} · {_target_label(meta0)} · CUDA stream event Gantt"

    n_arms = len(traces)
    n_lanes = len(MICRO_LANES)
    fig, axes = plt.subplots(n_arms, 2, figsize=(12.6, max(5.2, 2.0 * n_arms + 2.1)), squeeze=False)
    fig.subplots_adjust(left=0.115, right=0.985, top=0.79, bottom=0.085, wspace=0.16, hspace=0.58)
    fs.header(fig, title, subtitle)

    for col_idx, phase in enumerate(("trunk", "diffusion")):
        col_title = "(a) Mid-Trunk Pairformer Window" if phase == "trunk" else "(b) Low-Noise Diffusion Window"
        axes[0, col_idx].set_title(col_title, loc="left", fontsize=10.6, fontweight="bold", pad=18)

        for row_idx, tr in enumerate(traces):
            ax = axes[row_idx, col_idx]
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            meta = tr.get("meta") or {}
            arm = str(meta.get("arm") or f"arm_{row_idx}")
            win = (tr.get("windows") or {}).get(phase)

            y_centers = [i + 0.5 for i in range(n_lanes)]
            ax.set_ylim(0.0, n_lanes + 0.2)
            ax.set_yticks(y_centers)
            if col_idx == 0:
                ax.set_yticklabels([lbl for _, lbl, _ in MICRO_LANES], fontsize=8.4)
            else:
                ax.set_yticklabels([])
                ax.tick_params(axis="y", length=0)

            if win is None or float(win.get("window_ms") or 0.0) <= 0.0:
                ax.set_xlim(0.0, 100.0)
                ax.text(
                    50.0,
                    0.5 * n_lanes,
                    f"{_arm_label(arm)}: no stream events",
                    ha="center",
                    va="center",
                    fontsize=8.8,
                    color=fs.PALETTE["gray"],
                    style="italic",
                )
            else:
                w_ms = float(win["window_ms"])
                ax.set_xlim(0.0, w_ms)
                lane_spans = _window_lane_spans(win)
                for lane_i, (lane_key, _, color) in enumerate(MICRO_LANES):
                    bars = lane_spans[lane_key]
                    if bars:
                        ax.broken_barh(bars, (lane_i + 0.14, 0.72), facecolors=color, edgecolors="none", alpha=0.92)
                t_start = float(win.get("window_start_s", 0.0))
                ax.text(
                    0.01 * w_ms,
                    n_lanes + 0.04,
                    f"{_arm_label(arm)} (t={t_start:.1f}s)",
                    ha="left",
                    va="bottom",
                    fontsize=8.6,
                    fontweight="bold",
                    color=fs.PALETTE["ink"],
                )

            fs.light_grid(ax, axis="x")
            if row_idx == n_arms - 1:
                ax.set_xlabel("Window time (ms)", fontsize=9.8)

    lane_handles = [Patch(facecolor=c, edgecolor="none", label=lbl) for _, lbl, c in MICRO_LANES]
    fig.legend(
        handles=lane_handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.885),
        ncol=len(lane_handles),
        frameon=False,
        fontsize=9.5,
    )
    return fs.save(fig, out_dir, stem)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--traces",
        type=Path,
        nargs="+",
        required=True,
        help="Paths to timeline.json files or directories containing timeline.json files",
    )
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for PNG and PDF figures")
    args = p.parse_args(argv)

    by_model = load_traces(args.traces)
    for model, traces in sorted(by_model.items()):
        draw_macro_timeline(model, traces, args.out_dir)
        draw_micro_overlap(model, traces, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
