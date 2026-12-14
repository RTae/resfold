"""Plot three standalone empirical-study figures for Gate 76 (AF3 biology 4-bit anatomy and causal study).

Reads an audited Gate 76 summary JSON (default ``benchmarks/result-data/gate76_biology_probe_35945.json``)
and writes three ``figures4papers`` PNG (300 dpi with header and footnotes) and header-free PDF pairs
into ``--out-dir``:

1. ``fig-empirical-gate76-anatomy``: Operand 2D mean share and block 0..47 phase transition (2k and 4k).
2. ``fig-empirical-gate76-z-storage``: Stage 2a ``z_storage`` pair RMSE and inter-chain contact Jaccard.
3. ``fig-empirical-gate76-compute-nvfp4``: Stage 2a ``compute_nvfp4`` pair RMSE and distogram KL.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA = REPO / "benchmarks" / "result-data" / "gate76_biology_probe_35945.json"
DEFAULT_OUT_DIR = REPO / "autoresearch" / "figures"

STEMS: tuple[str, ...] = (
    "fig-empirical-gate76-anatomy",
    "fig-empirical-gate76-z-storage",
    "fig-empirical-gate76-compute-nvfp4",
)

TITLES: dict[str, str] = {
    "fig-empirical-gate76-anatomy": "Pair grid Z holds 95% global mean and shifts sharply at block 47",
    "fig-empirical-gate76-z-storage": "2D peeling plus 1.6% contacts rescues 4-bit pair storage",
    "fig-empirical-gate76-compute-nvfp4": "Late-block refinement heals 4-bit compute with zero routing",
}

OPERAND_ORDER: tuple[tuple[str, str], ...] = (
    ("Z", "Pair grid Z"),
    ("TriAttn_B", "TriAttn bias B"),
    ("TriAttn_K", "TriAttn K"),
    ("TriAttn_Q", "TriAttn Q"),
    ("TriAttn_V", "TriAttn V"),
    ("TriMul_b", "TriMul b"),
    ("TriMul_a", "TriMul a"),
)

Z_STORAGE_ARMS: tuple[tuple[str, str, str], ...] = (
    ("h_ab_contact12A_plus_mean_r16", "Contact <12A + mean/r16 (1.6%)", fs.PALETTE["blue_main"]),
    ("h_b_lowrank_r16", "Low-rank r16 only (0.0%)", fs.PALETTE["blue_secondary"]),
    ("h_b_mean_centered", "2D mean-centered only (0.0%)", fs.PALETTE["teal"]),
    ("h_c_late_blocks_20pct", "Late 10/48 blocks BF16 (20.8%)", fs.PALETTE["green_4"]),
    ("h_a_3d_contact_12A", "3D contacts <12A only (1.6%)", fs.PALETTE["green_3"]),
    ("h_d_relay_hubs_k20", "Relay hubs deg(k) top 20% (19.1%)", fs.PALETTE["gray"]),
    ("h_a_ctrl_random_match", "Matched random 1.6% (ctrl)", fs.PALETTE["neutral"]),
    ("baseline_diag_only", "Diagonal |i-j|<=1 only (0.1%)", fs.PALETTE["neutral"]),
    ("h_c_ctrl_early_blocks_20pct", "Early 10/48 blocks BF16 (20.8%)", fs.PALETTE["red_2"]),
    ("pos_ctrl_nvfp4_all", "Unprotected NVFP4 all (0.0%)", fs.PALETTE["red_strong"]),
)

COMPUTE_ARMS: tuple[tuple[str, str, str], ...] = (
    ("h_c_late_blocks_20pct", "Late 10/48 blocks BF16 (20.8%)", fs.PALETTE["blue_main"]),
    ("h_a_3d_contact_12A", "3D contacts <12A (1.6%)", fs.PALETTE["blue_secondary"]),
    ("h_d_relay_hubs_k20", "Relay hubs deg(k) top 20% (20.1%)", fs.PALETTE["gray"]),
    ("h_d_ctrl_random_k20", "Random 20% k-rows (ctrl)", fs.PALETTE["neutral"]),
    ("h_a_ctrl_random_match", "Matched random 1.6% (ctrl)", fs.PALETTE["neutral"]),
    ("baseline_diag_only", "Diagonal |i-j|<=1 only (0.1%)", fs.PALETTE["neutral"]),
    ("h_c_ctrl_early_blocks_20pct", "Early 10/48 blocks BF16 (20.8%)", fs.PALETTE["red_2"]),
    ("pos_ctrl_nvfp4_all", "Unprotected NVFP4 all (0.0%)", fs.PALETTE["red_strong"]),
    ("h_b_mean_centered", "2D mean-centered (0.0%, KILL)", fs.PALETTE["red_strong"]),
)


def load_json(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _short_gpu(raw: str) -> str:
    s = raw.strip()
    for pfx in ("NVIDIA GeForce ", "NVIDIA "):
        if s.startswith(pfx):
            s = s[len(pfx) :]
            break
    if s.endswith(" Server Edition"):
        s = s[: -len(" Server Edition")]
    return s


def _short_bus(raw: str) -> str:
    s = raw.strip()
    return s[len("00000000:") :] if s.startswith("00000000:") else s


def _subtitle(doc: dict[str, Any], detail: str) -> str:
    gpu = _short_gpu(str(doc.get("gpu_name", "RTX PRO 6000 Blackwell")))
    bus = _short_bus(str(doc.get("sf_card_bus", "")))
    seed = doc.get("seed", 1)
    gpu_tag = f"{gpu} ({bus})" if bus else gpu
    return f"{gpu_tag}. AF3, seed {seed}, {detail}."


def _median_2d_mean_share(anatomy_case: dict[str, Any], op_key: str) -> float:
    sba = anatomy_case["sampled_block_anatomy"]
    vals = [
        float(sba[b]["module_b_lowrank_and_mean"]["gamma_and_anova"][op_key]["row_col_mean_energy_share"]) * 100.0
        for b in sba
        if op_key in sba[b]["module_b_lowrank_and_mean"]["gamma_and_anova"]
    ]
    if not vals:
        raise KeyError(f"missing gamma_and_anova entry for operand {op_key!r}")
    return float(statistics.median(vals))


def _median_z_peel_r0(anatomy_case: dict[str, Any]) -> float:
    sba = anatomy_case["sampled_block_anatomy"]
    vals = [
        float(sba[b]["module_b_lowrank_and_mean"]["peeling_nvfp4_reduction"]["Z"]["r0_mean_centered"]["reduction_pct"])
        for b in sba
    ]
    return float(statistics.median(vals))


def plot_anatomy(doc: dict[str, Any], out_dir: Path) -> list[Path]:
    """Panel A: operand 2D mean energy share; Panel B: 48-block dz/z and top-16 energy trajectory."""
    an_2k = doc["anatomy"]["af3/2k_30gd"]
    an_4k = doc["anatomy"]["af3/4k_10fd"]
    n_2k = int(an_2k["composition"]["N_valid"])
    n_4k = int(an_4k["composition"]["N_valid"])

    shares_2k = [_median_2d_mean_share(an_2k, k) for k, _ in OPERAND_ORDER]
    shares_4k = [_median_2d_mean_share(an_4k, k) for k, _ in OPERAND_ORDER]
    peel_2k = _median_z_peel_r0(an_2k)
    peel_4k = _median_z_peel_r0(an_4k)

    traj_2k = an_2k["block_trajectory"]
    traj_4k = an_4k["block_trajectory"]
    blocks = [int(r["block"]) for r in traj_2k]
    dz_2k = [float(r["dz_over_z"]) for r in traj_2k]
    dz_4k = [float(r["dz_over_z"]) for r in traj_4k]
    r16_2k = [float(r["z_cum_r16"]) * 100.0 for r in traj_2k]
    r16_4k = [float(r["z_cum_r16"]) * 100.0 for r in traj_4k]

    print("[fig-empirical-gate76-anatomy]")
    for (_, lbl), v2, v4 in zip(OPERAND_ORDER, shares_2k, shares_4k):
        print(f"  2D mean share {lbl}: 2k={v2:.1f}%, 4k={v4:.1f}%")
    print(f"  Z r0 mean-centering NVFP4 err reduction: 2k={peel_2k:.1f}%, 4k={peel_4k:.1f}%")
    print(
        f"  block 45->47 dz/z: 2k={dz_2k[45]:.3f}->{dz_2k[47]:.3f}, "
        f"4k={dz_4k[45]:.3f}->{dz_4k[47]:.3f}"
    )
    print(
        f"  block 45->47 z_cum_r16: 2k={r16_2k[45]:.1f}%->{r16_2k[47]:.1f}%, "
        f"4k={r16_4k[45]:.1f}%->{r16_4k[47]:.1f}%"
    )

    fs.apply("compact")
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.6, 6.2))
    fig.subplots_adjust(left=0.145, right=0.925, top=0.77, bottom=0.19, wspace=0.28)

    # Panel A: grouped horizontal bars for operand 2D mean share.
    y_pos = list(range(len(OPERAND_ORDER)))
    h = 0.36
    bars_2k = ax0.barh(
        [y - h / 2 for y in y_pos],
        shares_2k,
        height=h,
        color=fs.PALETTE["blue_main"],
        edgecolor="black",
        linewidth=1.5,
        label=f"2k_30gd (N={n_2k})",
    )
    bars_4k = ax0.barh(
        [y + h / 2 for y in y_pos],
        shares_4k,
        height=h,
        color=fs.PALETTE["teal"],
        edgecolor="black",
        linewidth=1.5,
        label=f"4k_10fd (N={n_4k})",
    )
    ax0.invert_yaxis()
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels([lbl for _, lbl in OPERAND_ORDER], fontsize=13.5)
    ax0.set_xlim(0.0, 118.0)
    ax0.set_xlabel("2D row+col mean energy share (%)", fontsize=14.5)
    ax0.set_title("(a) Operand 2D mean share (8-block med)", loc="left", fontsize=14.5, fontweight="bold", pad=10)
    fs.light_grid(ax0, axis="x")
    for b, val in zip(bars_2k, shares_2k):
        ax0.text(val + 1.8, b.get_y() + b.get_height() / 2, f"{val:.1f}%", va="center", ha="left", fontsize=11.0, color=fs.INK)
    for b, val in zip(bars_4k, shares_4k):
        ax0.text(val + 1.8, b.get_y() + b.get_height() / 2, f"{val:.1f}%", va="center", ha="left", fontsize=11.0, color=fs.PALETTE["dark"])
    ax0.legend(loc="lower right", fontsize=12.5, frameon=False)

    # Panel B: 48-block dz/z (left axis) + top-16 energy share (right axis).
    ax1.axvspan(38, 47.4, color=fs.PALETTE["red_1"], alpha=0.55, zorder=0)
    l1 = ax1.plot(
        blocks, dz_2k, color=fs.PALETTE["blue_main"], lw=2.5, label="dz/z (2k_30gd)"
    )[0]
    l2 = ax1.plot(
        blocks, dz_4k, color=fs.PALETTE["teal"], lw=2.5, linestyle="--", label="dz/z (4k_10fd)"
    )[0]
    ax1.set_xlim(-0.8, 48.0)
    ax1.set_ylim(0.0, 1.02)
    ax1.set_xlabel("Pairformer block index (0 to 47)", fontsize=14.5)
    ax1.set_ylabel("Relative block update (dz / z)", fontsize=14.5, color=fs.PALETTE["blue_main"])
    ax1.tick_params(axis="y", colors=fs.PALETTE["blue_main"])
    ax1.set_title("(b) Late-block phase transition", loc="left", fontsize=14.5, fontweight="bold", pad=10)
    fs.light_grid(ax1, axis="y")

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.spines["right"].set_visible(True)
    ax1r.spines["right"].set_linewidth(2.0)
    ax1r.spines["right"].set_color(fs.PALETTE["red_strong"])
    l3 = ax1r.plot(
        blocks, r16_2k, color=fs.PALETTE["red_strong"], lw=2.2, linestyle=":", label="Z top-16 energy % (2k)"
    )[0]
    l4 = ax1r.plot(
        blocks, r16_4k, color=fs.PALETTE["violet"], lw=2.2, linestyle="-.", label="Z top-16 energy % (4k)"
    )[0]
    ax1r.set_ylim(50.0, 105.0)
    ax1r.set_ylabel("Z top-16 singular energy (%)", fontsize=14.0, color=fs.PALETTE["red_strong"])
    ax1r.tick_params(axis="y", colors=fs.PALETTE["red_strong"])

    ax1.text(
        41.6, 0.36, "Late 20.8%\n(blk 38-47)", ha="center", va="center",
        fontsize=10.5, fontweight="bold", color=fs.PALETTE["red_strong"],
    )
    ax1.annotate(
        f"blk 47: {dz_4k[47]:.2f}",
        xy=(46.8, dz_4k[47]),
        xytext=(24.5, 0.72),
        fontsize=11.5,
        fontweight="bold",
        color=fs.PALETTE["blue_main"],
        arrowprops={"arrowstyle": "->", "color": fs.PALETTE["blue_main"], "lw": 1.6},
    )
    ax1.legend(
        handles=[l1, l2, l3, l4],
        loc="center left",
        bbox_to_anchor=(0.01, 0.44),
        fontsize=11.5,
        frameon=False,
    )

    fs.header(
        fig,
        TITLES["fig-empirical-gate76-anatomy"],
        _subtitle(doc, f"Stage 1 anatomy on 2k_30gd (N={n_2k}) and 4k_10fd (N={n_4k}), final recycle"),
    )
    fs.footnote(
        fig,
        f"Subtracting Z 2D mean cuts NVFP4 RMSE {peel_2k:.1f}% (2k) and {peel_4k:.1f}% (4k). "
        f"Contact <12A shell shrinks from 1.62% (2k) to 0.85% (4k), and bin-63 overflow fills 93.3% to 97.4%.",
    )
    return fs.save(fig, out_dir, "fig-empirical-gate76-anatomy")


def plot_z_storage(doc: dict[str, Any], out_dir: Path) -> list[Path]:
    """2-panel horizontal bar chart of Stage 2a z_storage pair RMSE and inter-chain J50."""
    arms_doc = doc["causal"]["af3/2k_30gd"]["z_storage"]
    labels = [lbl for _, lbl, _ in Z_STORAGE_ARMS]
    colors = [col for _, _, col in Z_STORAGE_ARMS]
    rmses = [float(arms_doc[k]["pair_rel_rmse"]) for k, _, _ in Z_STORAGE_ARMS]
    j50_inter = [float(arms_doc[k]["j50_inter"]) for k, _, _ in Z_STORAGE_ARMS]
    kls = [float(arms_doc[k]["dgram_kl"]) for k, _, _ in Z_STORAGE_ARMS]

    print("[fig-empirical-gate76-z-storage]")
    for (k, lbl, _), r, j, kl in zip(Z_STORAGE_ARMS, rmses, j50_inter, kls):
        print(f"  {k}: rmse={r:.5f}, j50_inter={j:.4f}, kl={kl:.5f}")

    fs.apply("compact")
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.8, 7.1), sharey=True)
    fig.subplots_adjust(left=0.285, right=0.975, top=0.73, bottom=0.17, wspace=0.14)

    y_pos = list(range(len(Z_STORAGE_ARMS)))
    b0 = ax0.barh(y_pos, rmses, height=0.68, color=colors, edgecolor="black", linewidth=1.6)
    ax0.invert_yaxis()
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(labels, fontsize=13.0)
    ax0.set_xlim(0.0, 1.02)
    ax0.set_xlabel("Final pair relative RMSE (lower is better)", fontsize=14.0)
    ax0.set_title("(a) Pair grid Z relative RMSE", loc="left", fontsize=14.5, fontweight="bold", pad=10)
    fs.light_grid(ax0, axis="x")
    for bar, val in zip(b0, rmses):
        ax0.text(val + 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", ha="left", fontsize=11.5, fontweight="bold" if val < 0.15 else "normal", color=fs.INK)

    b1 = ax1.barh(y_pos, j50_inter, height=0.68, color=colors, edgecolor="black", linewidth=1.6)
    ax1.set_xlim(0.0, 1.50)
    ax1.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_xlabel("Inter-chain contact Jaccard J50 (higher is better)", fontsize=14.0)
    ax1.set_title("(b) Interface J50 and distogram KL", loc="left", fontsize=14.5, fontweight="bold", pad=10)
    fs.light_grid(ax1, axis="x")
    for bar, jval, kl in zip(b1, j50_inter, kls):
        txt = f"{jval:.3f} (KL {kl:.4f})" if kl < 0.01 else f"{jval:.3f} (KL {kl:.3f})"
        ax1.text(jval + 0.018, bar.get_y() + bar.get_height() / 2, txt, va="center", ha="left", fontsize=11.0, fontweight="bold" if jval > 0.95 else "normal", color=fs.INK)

    legend_handles = [
        Patch(facecolor=fs.PALETTE["blue_main"], edgecolor="black", label="Winner (Synergy A+B, PASS)"),
        Patch(facecolor=fs.PALETTE["blue_secondary"], edgecolor="black", label="Hyp B peeling (PASS)"),
        Patch(facecolor=fs.PALETTE["green_4"], edgecolor="black", label="Hyp A / Late blocks"),
        Patch(facecolor=fs.PALETTE["neutral"], edgecolor="black", label="Controls / Unresolved"),
        Patch(facecolor=fs.PALETTE["red_strong"], edgecolor="black", label="Refuted / Unprotected"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.862),
        ncol=5,
        fontsize=11.0,
        frameon=False,
        columnspacing=1.0,
        handletextpad=0.4,
    )

    fs.header(
        fig,
        TITLES["fig-empirical-gate76-z-storage"],
        _subtitle(doc, "Stage 2a z_storage causal replay on 2k_30gd (48 blocks, final recycle)"),
    )
    fs.footnote(
        fig,
        "Exact BF16 control has 0.000 RMSE, 1.000 J50, and 0.0000 KL. Structured core (86.5%) fails (0.307 RMSE vs inverted 0.297).",
    )
    return fs.save(fig, out_dir, "fig-empirical-gate76-z-storage")


def plot_compute_nvfp4(doc: dict[str, Any], out_dir: Path) -> list[Path]:
    """2-panel horizontal bar chart of Stage 2a compute_nvfp4 pair RMSE and log-scale distogram KL."""
    arms_doc = doc["causal"]["af3/2k_30gd"]["compute_nvfp4"]
    labels = [lbl for _, lbl, _ in COMPUTE_ARMS]
    colors = [col for _, _, col in COMPUTE_ARMS]
    rmses = [float(arms_doc[k]["pair_rel_rmse"]) for k, _, _ in COMPUTE_ARMS]
    kls = [float(arms_doc[k]["dgram_kl"]) for k, _, _ in COMPUTE_ARMS]
    j50_inter = [float(arms_doc[k]["j50_inter"]) for k, _, _ in COMPUTE_ARMS]

    print("[fig-empirical-gate76-compute-nvfp4]")
    for (k, lbl, _), r, kl, j in zip(COMPUTE_ARMS, rmses, kls, j50_inter):
        print(f"  {k}: rmse={r:.5f}, kl={kl:.6f}, j50_inter={j:.4f}")

    fs.apply("compact")
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.8, 6.7), sharey=True)
    fig.subplots_adjust(left=0.285, right=0.975, top=0.72, bottom=0.17, wspace=0.14)

    y_pos = list(range(len(COMPUTE_ARMS)))
    b0 = ax0.barh(y_pos, rmses, height=0.66, color=colors, edgecolor="black", linewidth=1.6)
    ax0.invert_yaxis()
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(labels, fontsize=13.0)
    ax0.set_xlim(0.0, 0.102)
    ax0.set_xlabel("Final pair relative RMSE (lower is better)", fontsize=14.0)
    ax0.set_title("(a) Pair grid Z relative RMSE", loc="left", fontsize=14.5, fontweight="bold", pad=10)
    fs.light_grid(ax0, axis="x")
    for bar, val in zip(b0, rmses):
        ax0.text(val + 0.0018, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", ha="left", fontsize=11.5, fontweight="bold" if val < 0.03 else "normal", color=fs.INK)

    b1 = ax1.barh(y_pos, kls, height=0.66, color=colors, edgecolor="black", linewidth=1.6)
    ax1.set_xscale("log")
    ax1.set_xlim(1e-5, 0.22)
    ax1.set_xticks([1e-5, 1e-4, 1e-3, 1e-2])
    ax1.set_xlabel("Distogram KL vs BF16 (log scale, lower is better)", fontsize=14.0)
    ax1.set_title("(b) Distogram KL and interface J50", loc="left", fontsize=14.5, fontweight="bold", pad=10)
    fs.light_grid(ax1, axis="x")
    for bar, kl, jval in zip(b1, kls, j50_inter):
        kl_s = f"{kl:.1e}" if kl < 1e-4 else f"{kl:.4f}"
        ax1.text(kl * 1.18, bar.get_y() + bar.get_height() / 2, f"{kl_s} (J50 {jval:.3f})", va="center", ha="left", fontsize=11.0, fontweight="bold" if kl < 1e-4 else "normal", color=fs.INK)

    legend_handles = [
        Patch(facecolor=fs.PALETTE["blue_main"], edgecolor="black", label="Late 20.8% blocks (PASS, 0 routing)"),
        Patch(facecolor=fs.PALETTE["blue_secondary"], edgecolor="black", label="Contacts <12A 1.6% (PASS)"),
        Patch(facecolor=fs.PALETTE["neutral"], edgecolor="black", label="Controls / Unresolved (deg(k))"),
        Patch(facecolor=fs.PALETTE["red_strong"], edgecolor="black", label="Refuted / KILL (early, mean)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.858),
        ncol=4,
        fontsize=11.0,
        frameon=False,
        columnspacing=1.2,
        handletextpad=0.4,
    )

    fs.header(
        fig,
        TITLES["fig-empirical-gate76-compute-nvfp4"],
        _subtitle(doc, "Stage 2a compute_nvfp4 causal replay on 2k_30gd (48 blocks, exact Z)"),
    )
    fs.footnote(
        fig,
        "Late 10/48 blocks cut KL 72x vs early 10/48 blocks (2.6e-5 vs 1.87e-3) and hit 1.000 interface J50. "
        "Structured core (86.5%) needs 4.2x budget for similar KL (3.0e-5).",
    )
    return fs.save(fig, out_dir, "fig-empirical-gate76-compute-nvfp4")


def render_all(data_path: Path, out_dir: Path) -> list[Path]:
    doc = load_json(data_path)
    out: list[Path] = []
    out.extend(plot_anatomy(doc, out_dir))
    out.extend(plot_z_storage(doc, out_dir))
    out.extend(plot_compute_nvfp4(doc, out_dir))
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Render Gate 76 empirical study figures in figures4papers style.")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to gate76_biology_probe_35945.json.")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for PNG and PDF files.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    render_all(args.data, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
