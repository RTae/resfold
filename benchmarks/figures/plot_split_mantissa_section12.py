"""Plot Section 1.2 GPU-CPU residual quantization accuracy, real memory scaling, and wall-clock speed figures.

Reads the seven audited Gate 51, Gate 52-A/B, Gate 56, Gate 57-A, combined whole-model E2E
(29333), and exclusive card-of-record long-input 2k-10k scaling (29393) JSON files under
``--data-root`` (default ``autoresearch/``) and writes three 300 dpi PNG + header-free PDF
pairs into ``--out-dir`` (default ``autoresearch/section12-figures/``) using the shared
``figstyle.py`` house style:
1. ``fig-s12-accuracy-all-modes``: Trunk Z precision sweep (left) and Diffusion L plus
   combined whole-model E2E broken covalent bonds on AF3 L1 (right).
2. ``fig-s12-memory-scaling``: Peak allocated GPU memory across 2k-10k real AF3 proteins
   (Trunk Z Pairformer block left, production Diffusion L right).
3. ``fig-s12-speed-scaling``: Wall-clock speed across 2k-10k for the exact same three series
   and four real proteins per panel (Trunk Z s/block left, production 5x200-step Diffusion L
   total s right).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import figstyle as fs  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = REPO / "autoresearch"
DEFAULT_OUT_DIR = REPO / "autoresearch" / "section12-figures"

E2E_29333_REL = Path("e2e-split-mantissa/e2e_split_mantissa_L1_29333.json")
SCALING_29393_REL = Path("long-input-split-mantissa/long_input_split_mantissa_29393.json")
GATE57A_REL = Path("gate57-trunk-split/gate57a_trunk_28489.json")
GATE52A_REL = Path("gate52-split-mantissa/gate52_a_28329.json")
GATE52B_REL = Path("gate52-split-mantissa/gate52_b_28330.json")
GATE51_REL = Path("gate51-decdec/gate51_mx_decdec_28328.json")
GATE56_REL = Path("gate56-e2e-decdec/gate56_e2e_L1_28481.json")

STEM_ACCURACY = "fig-s12-accuracy-all-modes"
STEM_MEMORY = "fig-s12-memory-scaling"
STEM_SPEED = "fig-s12-speed-scaling"

TITLE_ACCURACY = "Accuracy Check on AlphaFold 3 (L1)"
TITLE_MEMORY = "Peak GPU Memory Across Sequence Lengths (2k\u201310k)"
TITLE_SPEED = "Run Time Across Sequence Lengths (2k\u201310k)"

# Fixed series palette drawn exclusively from fs.PALETTE.
COLOR_BLUE_MAIN = fs.PALETTE["blue_main"]
COLOR_BLUE_SEC = fs.PALETTE["blue_secondary"]
COLOR_GREEN = fs.PALETTE["green_4"]
COLOR_RED = fs.PALETTE["red_strong"]
COLOR_RED_TINT = fs.PALETTE["red_1"]
COLOR_GRAY = fs.PALETTE["gray"]
COLOR_DARK = fs.PALETTE["dark"]
COLOR_INK = fs.PALETTE["ink"]
COLOR_NEUTRAL = fs.PALETTE["neutral"]

# Exact shared 3-series styling across Figure 2 (memory) and Figure 3 (speed) vs. BF16 (GPU).
TRUNK_MODE_SPEC = (
    ("bf16_resident", "BF16 (GPU)", COLOR_GRAY, ""),
    ("mxfp8_i4lo", "MXFP8 GPU + INT4 CPU", COLOR_BLUE_SEC, ""),
    ("int4_i8lo", "INT4 GPU + INT8 CPU", COLOR_BLUE_MAIN, ""),
)

DIFF_MODE_SPEC = (
    ("bf16_resident", "BF16 (GPU)", COLOR_GRAY, ""),
    ("packed_int4", "INT4 GPU (0 CPU)", COLOR_BLUE_SEC, ""),
    ("packed_u2max_3d", "2-bit GPU + INT4 CPU", COLOR_BLUE_MAIN, ""),
)

TRUNK_SIZES = (("2048", "2k"), ("4096", "4k"), ("8192", "8k"), ("10240", "10k"))
DIFF_SIZES = ("2k", "4k", "8k", "10k")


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


def _doc_gpu_name(doc: dict) -> str:
    if "gpu_name" in doc and doc["gpu_name"]:
        return _short_gpu_name(str(doc["gpu_name"]))
    hw = doc.get("gpu_hw_state")
    if isinstance(hw, dict) and hw.get("gpu_name"):
        return _short_gpu_name(str(hw["gpu_name"]))
    raise ValueError("JSON document missing gpu_name / gpu_hw_state.gpu_name")


def _require_matching_gpu(*docs: tuple[str, dict]) -> str:
    names = {tag: _doc_gpu_name(doc) for tag, doc in docs}
    unique = set(names.values())
    if len(unique) != 1:
        detail = ", ".join(f"{tag}={gpu}" for tag, gpu in names.items())
        raise ValueError(f"GPU mismatch across JSONs: {detail}")
    return next(iter(unique))


def _short_bus(raw: str) -> str:
    bus = raw.strip()
    if bus.startswith("00000000:"):
        return bus[len("00000000:"):]
    return bus


def _extract_bus_from_scaling(li: dict) -> tuple[str, bool]:
    """Return (short PCI bus string, True if sf_card_bus is exclusive card-of-record 38:00.0)."""
    hw = li.get("gpu_hw_state") or {}
    if hw.get("sf_card_bus"):
        bus = _short_bus(str(hw["sf_card_bus"]))
        return bus, bus == "38:00.0"
    rows = hw.get("nvidia_smi_rows") or []
    if rows:
        first = str(rows[0]).split(",")[0].strip()
        if first:
            return _short_bus(first), False
    return "bus unset", False


def _fmt_2d(val: float) -> str:
    """Format a metric to 2 decimal places using exact decimal half-up rounding."""
    return str(Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _extract_vram_limit_gib(oom_error: str) -> float:
    m = re.search(r"total capacity of ([0-9.]+) GiB", str(oom_error))
    if not m:
        raise ValueError(f"unable to parse GPU VRAM capacity from OOM error: {oom_error!r}")
    return float(m.group(1))


def _arm_bond_angle(arm_doc: dict) -> tuple[int | None, int | None, int | None]:
    geom = arm_doc.get("geometry")
    if not isinstance(geom, dict) or geom.get("max_bond_outliers") is None:
        return None, None, None
    max_b = int(geom["max_bond_outliers"])
    max_a = int(geom["max_angle_outliers"])
    ps = geom.get("per_sample")
    if isinstance(ps, dict) and ps:
        tot_b = sum(int(s["bond_distance_outliers"]["affected"]) for s in ps.values())
    else:
        tot_b = None
    return max_b, max_a, tot_b


def extract_accuracy_all_modes(
    g57a: dict,
    g52a: dict,
    g51: dict,
    g52b: dict,
    g56: dict,
    e2e: dict,
) -> dict:
    """Extract L1 Trunk Z precision sweep, standalone Diffusion L arms, and combined E2E arms."""
    gpu_name = _require_matching_gpu(
        ("Gate 57-A", g57a),
        ("Gate 52-A", g52a),
        ("Gate 51", g51),
        ("Gate 52-B", g52b),
        ("Gate 56", g56),
        ("E2E 29333", e2e),
    )

    l1_57 = g57a["targets"]["L1"]["arms"]
    l1_52a = g52a["part_a_trunk"]["L1"]["arms"]
    l1_51 = g51["targets"]["L1"]["arms"]
    l1_52b = g52b["part_b_diffusion"]["L1"]["arms"]
    l1_56 = g56["arms"]
    l1_e2e = e2e["arms"]

    # Panel (a): Trunk Z precision sweep on L1 (explicit format + GPU/CPU labels).
    trunk_spec = (
        ("z_int4_sub_no_ef", l1_52a, "INT4 GPU only", "collapse"),
        ("z_mxfp8_sub_no_ef", l1_52a, "MXFP8 GPU only", "fail"),
        ("z_i4hi_i4lo_sub_restore", l1_57, "INT4 GPU + INT4 CPU", "fail"),
        ("z_i4hi_i8lo_sub_restore", l1_57, "INT4 GPU + INT8 CPU", "pass"),
        ("z_mxfp8_i4lo_sub_restore", l1_57, "MXFP8 GPU + INT4 CPU (restore)", "pass"),
        ("z_mxfp8_i4lo_sub_ef", l1_57, "MXFP8 GPU + INT4 CPU (EF)", "pass"),
        ("control_bf16", l1_57, "BF16 (GPU)", "control"),
    )
    trunk_rows: list[dict] = []
    for key, src, label, role in trunk_spec:
        if key not in src:
            raise ValueError(f"missing Trunk Z L1 arm {key!r}")
        row = src[key]
        max_b, max_a, _ = _arm_bond_angle(row)
        trunk_rows.append({
            "key": key,
            "label": label,
            "role": role,
            "rank_conf": float(row["top_ranking_score"]),
            "mean_tm": float(row["mean_tm_score"]),
            "mean_lddt": float(row["mean_lddt"]),
            "max_bond": max_b,
            "max_angle": max_a,
        })

    # Verify all passing/control Trunk Z arms have 0/0 bond/angle outliers.
    for r in trunk_rows:
        if r["role"] in ("pass", "control") and (r["max_bond"], r["max_angle"]) != (0, 0):
            raise ValueError(
                f"expected 0/0 bond/angle outliers for {r['key']}, got {r['max_bond']}/{r['max_angle']}"
            )

    # Panel (b): Standalone Diffusion L failures/passes + Combined Whole-Model E2E (29333).
    diff_spec = (
        ("l_mxfp4_all200_nores", l1_51, "MXFP4 GPU", "fail"),
        ("l_u2max_all200_nores", l1_52b, "2-bit GPU only", "fail"),
        ("l_nvfp4_all200_nores", l1_51, "NVFP4 GPU", "fail"),
        ("l_int3_all200_nores", l1_52b, "INT3 GPU only", "fail"),
        ("real_v2_int4_tf32", l1_56, "INT4 GPU (0 CPU)", "diff_pass"),
        ("real_v2_u2max_3d_tf32", l1_56, "2-bit GPU + INT4 CPU (3D)", "diff_pass"),
        ("e2e_mxfp8_i4ef__diff_int4", l1_e2e, "E2E: MXFP8+INT4 (Z) + INT4 (L)", "e2e_pass"),
        ("e2e_mxfp8_i4ef__diff_u2max3d", l1_e2e, "E2E: MXFP8+INT4 (Z) + 2b+INT4 (L)", "e2e_pass"),
        ("e2e_i4_i8res__diff_u2max3d", l1_e2e, "E2E: INT4+INT8 (Z) + 2b+INT4 (L)", "e2e_pass"),
        ("control_bf16", l1_e2e, "E2E: BF16 (GPU)", "control"),
    )
    diff_rows: list[dict] = []
    for key, src, label, role in diff_spec:
        if key not in src:
            raise ValueError(f"missing Diffusion/E2E L1 arm {key!r}")
        row = src[key]
        max_b, max_a, tot_b = _arm_bond_angle(row)
        if max_b is None or max_a is None:
            raise ValueError(f"missing CCP4 geometry counts for Diffusion/E2E arm {key!r}")
        if role in ("diff_pass", "e2e_pass", "control") and (max_b != 0 or max_a != 0):
            raise ValueError(f"expected 0/0 bond/angle outliers for passing arm {key!r}, got {max_b}/{max_a}")
        if role == "fail" and max_b <= 0:
            raise ValueError(f"expected >0 broken bonds for failing arm {key!r}, got {max_b}")
        diff_rows.append({
            "key": key,
            "label": label,
            "role": role,
            "max_bond": max_b,
            "total_bond": tot_b,
            "max_angle": max_a,
            "mean_tm": float(row["mean_tm_score"]),
            "mean_lddt": float(row["mean_lddt"]),
            "rank_conf": float(row["top_ranking_score"]),
        })

    n_valid = int(e2e["n_valid"])
    if int(g57a["targets"]["L1"]["valid_tokens"]) != n_valid or int(g56["n_valid"]) != n_valid:
        raise ValueError("L1 valid token count mismatch across accuracy JSONs")

    return {
        "gpu_name": gpu_name,
        "n_valid": n_valid,
        "seed": int(e2e["seed"]),
        "passes": int(e2e["num_recycles"]) + 1,
        "samples": int(e2e["num_samples"]),
        "steps": int(e2e["num_steps"]),
        "trunk_rows": trunk_rows,
        "diff_rows": diff_rows,
    }


def extract_scaling_29393(li: dict) -> dict:
    """Extract Part A (Trunk Z) and Part B (Diffusion L) 2k-10k memory and speed data."""
    gpu_name = _doc_gpu_name(li)
    bus, exclusive_card = _extract_bus_from_scaling(li)
    allocator = str(li["allocator"])
    cfg = li["config"]
    trunk_repeats = int(cfg["trunk_repeats"])
    samples = int(cfg["num_samples"])
    steps = int(cfg["num_steps"])

    # Part A: Trunk Z real AF3 Pairformer block.
    part_a = li["part_a_trunk"]
    trunk_data: list[dict] = []
    for sz_key, short_sz in TRUNK_SIZES:
        if sz_key not in part_a:
            raise ValueError(f"29393 part_a_trunk missing size {sz_key!r}")
        td_a = part_a[sz_key]
        modes = td_a["modes"]
        raw_name = td_a.get("name")
        tname_a = str(raw_name) if raw_name else None
        tick_label_a = f"{short_sz}\n({tname_a})" if tname_a else f"{short_sz}\n(N={int(sz_key):,})"
        entry: dict = {
            "size_key": sz_key,
            "n": int(sz_key),
            "label": short_sz,
            "name": tname_a,
            "tick_label": tick_label_a,
            "modes": {},
        }
        for mode_key, _, _, _ in TRUNK_MODE_SPEC:
            if mode_key not in modes:
                raise ValueError(f"29393 part_a_trunk[{sz_key}] missing mode {mode_key!r}")
            m = modes[mode_key]
            if m["status"] != "ok":
                raise ValueError(f"unexpected non-ok status for Trunk Z {sz_key} {mode_key}: {m['status']}")
            alloc = float(m["peak_allocated_gib"])
            res = float(m["peak_reserved_gib"])
            med_s = float(m["median_s"])
            min_s = float(m["min_s"])
            max_s = float(m["max_s"])
            if alloc <= 0.0 or med_s <= 0.0 or min_s > med_s or max_s < med_s:
                raise ValueError(f"invalid Trunk Z metrics for {sz_key} {mode_key}")
            entry["modes"][mode_key] = {
                "alloc_gib": alloc,
                "reserved_gib": res,
                "gpu_z_gib": float(m["persistent_z_gpu_gib"]),
                "host_z_gib": float(m["host_z_gib"]),
                "median_s": med_s,
                "min_s": min_s,
                "max_s": max_s,
                "speedup_vs_offload_x": float(m["speedup_vs_bf16_host_offload_x"]),
                "speedup_vs_resident_x": float(m["speedup_vs_bf16_resident_x"]),
            }
        trunk_data.append(entry)

    # Part B: Production Model.sample_diffusion (5x200 steps).
    part_b = li["part_b_diffusion"]
    diff_data: list[dict] = []
    target_names: list[str] = []
    vram_limit_gib: float | None = None
    for sz_key in DIFF_SIZES:
        if sz_key not in part_b:
            raise ValueError(f"29393 part_b_diffusion missing size {sz_key!r}")
        td = part_b[sz_key]
        tname = str(td["name"])
        target_names.append(tname)
        arms = td["arms"]
        entry = {
            "size_key": sz_key,
            "name": tname,
            "tick_label": f"{sz_key}\n({tname})",
            "n_valid": int(td["n_valid"]),
            "target_n": int(td["target_n"]),
            "arms": {},
        }
        for arm_key, _, _, _ in DIFF_MODE_SPEC:
            if arm_key not in arms:
                raise ValueError(f"29393 part_b_diffusion[{sz_key}] missing arm {arm_key!r}")
            a = arms[arm_key]
            status = str(a["status"])
            if status == "oom":
                if not (sz_key == "10k" and arm_key == "bf16_resident"):
                    raise ValueError(f"unexpected OOM for Diffusion L {sz_key} {arm_key}")
                vram_limit_gib = _extract_vram_limit_gib(str(a["error"]))
                entry["arms"][arm_key] = {
                    "status": "oom",
                    "alloc_gib": float(a["diff_peak_allocated_gib"]),
                    "reserved_gib": float(a["diff_peak_reserved_gib"]),
                    "total_s": None,
                    "denoise_s": None,
                    "eager_oom": bool(a.get("eager_oom", False)),
                    "cuda_graph_oom": bool(a.get("cuda_graph_oom", False)),
                }
            elif status == "ok":
                alloc = float(a["diff_peak_allocated_gib"])
                res = float(a["diff_peak_reserved_gib"])
                tot_s = float(a["diffusion_total_s"])
                den_s = float(a["denoise_s"])
                if alloc <= 0.0 or tot_s <= 0.0:
                    raise ValueError(f"invalid Diffusion L metrics for {sz_key} {arm_key}")
                rec = {
                    "status": "ok",
                    "alloc_gib": alloc,
                    "reserved_gib": res,
                    "total_s": tot_s,
                    "denoise_s": den_s,
                    "cache_gpu_gib": float(a["cache_gpu_gib"]),
                    "cache_host_gib": float(a["cache_host_gib"]),
                    "vs_offload_x": float(a["total_speedup_vs_bf16_host_x"]),
                    "vs_resident_x": (
                        None
                        if a.get("total_speedup_vs_bf16_resident_x") is None
                        else float(a["total_speedup_vs_bf16_resident_x"])
                    ),
                }
                if arm_key == "packed_u2max_3d":
                    sess = a.get("u2max_3d_session") or {}
                    rec["tile_frac_pct"] = float(sess["mean_active_tile_frac"]) * 100.0
                    rec["slab_gpu_mib"] = float(sess["slab_gpu_mib"])
                entry["arms"][arm_key] = rec
            else:
                raise ValueError(f"unexpected status {status!r} for Diffusion L {sz_key} {arm_key}")
        diff_data.append(entry)

    if vram_limit_gib is None:
        raise ValueError("29393 part_b_diffusion 10k bf16_resident expected status='oom'")

    # Pre-compute key headline savings/speedups cleanly from JSON (all vs. BF16 GPU).
    t10 = trunk_data[-1]["modes"]
    trunk_10k_mxfp8_save = t10["bf16_resident"]["alloc_gib"] - t10["mxfp8_i4lo"]["alloc_gib"]
    trunk_10k_int4_save = t10["bf16_resident"]["alloc_gib"] - t10["int4_i8lo"]["alloc_gib"]

    d8 = diff_data[2]["arms"]
    d10 = diff_data[3]["arms"]
    diff_8k_u2_save = d8["bf16_resident"]["alloc_gib"] - d8["packed_u2max_3d"]["alloc_gib"]
    diff_int4_vs_gpu = [row["arms"]["packed_int4"]["vs_resident_x"] for row in diff_data[:3]]
    diff_2b_vs_gpu = [row["arms"]["packed_u2max_3d"]["vs_resident_x"] for row in diff_data[:3]]

    return {
        "gpu_name": gpu_name,
        "bus": bus,
        "exclusive_card_of_record": exclusive_card,
        "allocator": allocator,
        "vram_limit_gib": vram_limit_gib,
        "trunk_repeats": trunk_repeats,
        "samples": samples,
        "steps": steps,
        "target_names": target_names,
        "trunk": trunk_data,
        "diff": diff_data,
        "summary": {
            "trunk_10k_mxfp8_save_gib": trunk_10k_mxfp8_save,
            "trunk_10k_int4_save_gib": trunk_10k_int4_save,
            "trunk_10k_mxfp8_host_gib": t10["mxfp8_i4lo"]["host_z_gib"],
            "trunk_10k_int4_host_gib": t10["int4_i8lo"]["host_z_gib"],
            "diff_8k_u2_save_gib": diff_8k_u2_save,
            "diff_10k_u2_tile_pct": d10["packed_u2max_3d"]["tile_frac_pct"],
            "diff_10k_u2_slab_mib": d10["packed_u2max_3d"]["slab_gpu_mib"],
            "diff_int4_min_x": min(diff_int4_vs_gpu),
            "diff_int4_max_x": max(diff_int4_vs_gpu),
            "diff_2b_min_x": min(diff_2b_vs_gpu),
            "diff_2b_max_x": max(diff_2b_vs_gpu),
        },
    }


def _format_log_x_ticks(ax, ticks: list[float], labels: list[str]) -> None:
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter(labels))
    ax.xaxis.set_minor_formatter(NullFormatter())


def draw_accuracy_all_modes(data: dict, out_dir: Path) -> list[Path]:
    """Figure 1: Trunk Z precision sweep (left) and Diffusion L + Combined E2E broken bonds (right)."""
    fig, (ax_z, ax_l) = plt.subplots(1, 2, figsize=(15.4, 6.2))
    height = fig.get_size_inches()[1]
    fig.subplots_adjust(left=0.192, right=0.985, top=1 - 1.32 / height, bottom=0.125, wspace=0.56)

    subtitle = fs.settings(
        data["gpu_name"],
        None,
        None,
        None,
        f"AF3 L1 (N={data['n_valid']:,}), seed={data['seed']}, "
        f"{data['passes']} trunk passes (528 blks), {data['samples']}x{data['steps']} diffusion steps, CCP4 bond check",
    )
    fs.header(fig, TITLE_ACCURACY, subtitle)

    # ------------------------------------------------------------------
    # Panel (a) Left: Trunk Z precision sweep (L1 ranking confidence & mean TM).
    # ------------------------------------------------------------------
    t_rows = data["trunk_rows"]
    y_z = np.arange(len(t_rows), dtype=float)[::-1]
    ctrl_rank = next(r["rank_conf"] for r in t_rows if r["role"] == "control")
    x_min_z = 0.56

    print(f"[{STEM_ACCURACY}] Panel (a) Trunk Z precision sweep (AF3 L1):")
    ax_z.axvline(ctrl_rank, color=COLOR_DARK, linestyle="--", linewidth=1.6, zorder=2)

    role_color_z = {
        "collapse": COLOR_RED_TINT,
        "fail": COLOR_RED,
        "pass": COLOR_BLUE_SEC,
        "control": COLOR_GRAY,
    }

    for yi, r in zip(y_z, t_rows):
        ba_txt = "collapse" if r["max_bond"] is None else f"{r['max_bond']}/{r['max_angle']}"
        print(
            f"  {r['label']:32s}: rank={r['rank_conf']:8.4f}, meanTM={r['mean_tm']:.4f}, "
            f"meanLDDT={r['mean_lddt']:.4f}, b/a={ba_txt}"
        )
        if r["role"] == "collapse":
            # Distinct hatched collapse badge hugging the left spine for negative ranking score (-99.5).
            ax_z.barh(
                yi,
                0.018,
                left=x_min_z,
                height=0.60,
                color=COLOR_RED_TINT,
                edgecolor=COLOR_RED,
                linewidth=1.5,
                hatch="xxx",
                zorder=3,
            )
            ax_z.text(
                x_min_z + 0.024,
                yi,
                f"rank {r['rank_conf']:.1f}, mTM {r['mean_tm']:.3f} (collapsed)",
                fontsize=9.1,
                fontweight="bold",
                color=COLOR_RED,
                ha="left",
                va="center",
                path_effects=[pe.withStroke(linewidth=2.6, foreground="white")],
                zorder=6,
            )
        else:
            # Match Fig 2/3 palette: INT4 GPU + INT8 CPU = dark blue, MXFP8 GPU + INT4 CPU = light blue.
            bar_col = COLOR_BLUE_MAIN if r["key"] == "z_i4hi_i8lo_sub_restore" else role_color_z[r["role"]]
            ax_z.barh(
                yi,
                r["rank_conf"] - x_min_z,
                left=x_min_z,
                height=0.60,
                color=bar_col,
                edgecolor="black",
                linewidth=1.1,
                zorder=3,
            )
            txt_col = COLOR_RED if r["role"] == "fail" else (COLOR_BLUE_MAIN if r["role"] == "pass" else COLOR_DARK)
            ax_z.text(
                r["rank_conf"] + 0.004,
                yi,
                f"{r['rank_conf']:.3f}  (mTM {r['mean_tm']:.3f}, {ba_txt})",
                fontsize=9.0,
                fontweight="bold" if r["role"] in ("pass", "fail") else "normal",
                color=txt_col,
                ha="left",
                va="center",
                path_effects=[pe.withStroke(linewidth=2.6, foreground="white")],
                zorder=6,
            )

    ax_z.axhline(3.5, color=COLOR_NEUTRAL, linestyle=":", linewidth=1.2, zorder=1)
    ax_z.text(
        ctrl_rank - 0.003,
        len(t_rows) - 0.35,
        f"BF16 (GPU) {ctrl_rank:.3f}",
        fontsize=8.9,
        fontweight="bold",
        color=COLOR_DARK,
        ha="right",
        va="top",
    )

    ax_z.set_xlim(x_min_z, 0.910)
    ax_z.set_ylim(-0.65, len(t_rows) - 0.25)
    ax_z.set_yticks(y_z)
    ax_z.set_yticklabels([r["label"] for r in t_rows], fontsize=9.8)
    ax_z.set_xticks([0.60, 0.65, 0.70, 0.75])
    ax_z.set_xlabel("L1 ranking confidence (higher is better)", fontsize=11.8)
    ax_z.set_title("(a) Trunk Z (read-write 528\u00d7: needs \u226512 bits total)", loc="left", pad=10, fontsize=11.4)
    fs.light_grid(ax_z, axis="x")

    z_handles = [
        Patch(facecolor=COLOR_RED, edgecolor="black", lw=1.0, label="Fails accuracy"),
        Patch(facecolor=COLOR_BLUE_MAIN, edgecolor="black", lw=1.0, label="Residual quant (passes)"),
        Patch(facecolor=COLOR_GRAY, edgecolor="black", lw=1.0, label="BF16 (GPU)"),
    ]
    ax_z.legend(
        handles=z_handles,
        loc="upper right",
        fontsize=8.4,
        handlelength=1.4,
        labelspacing=0.22,
        borderaxespad=0.25,
        bbox_to_anchor=(1.00, 0.99),
    )

    # ------------------------------------------------------------------
    # Panel (b) Right: Diffusion L & Combined Whole-Model E2E broken covalent bonds.
    # ------------------------------------------------------------------
    d_rows = data["diff_rows"]
    y_l = np.arange(len(d_rows), dtype=float)[::-1]

    print(f"[{STEM_ACCURACY}] Panel (b) Diffusion L & Combined Whole-Model E2E (AF3 L1 broken bonds):")
    ax_l.set_xscale("symlog", linthresh=1.0, linscale=0.32)

    role_color_l = {
        "fail": COLOR_RED,
        "diff_pass": COLOR_BLUE_SEC,
        "e2e_pass": COLOR_GREEN,
        "control": COLOR_GRAY,
    }

    for yi, r in zip(y_l, d_rows):
        print(
            f"  {r['label']:32s} [{r['role']:9s}]: max_bonds={r['max_bond']}, "
            f"tot_bonds={r['total_bond']}, max_angles={r['max_angle']}, "
            f"meanTM={r['mean_tm']:.4f}, meanLDDT={r['mean_lddt']:.4f}"
        )
        col = COLOR_BLUE_MAIN if r["key"] == "real_v2_u2max_3d_tf32" else role_color_l[r["role"]]
        if r["role"] == "fail":
            ax_l.barh(
                yi,
                r["max_bond"],
                height=0.62,
                color=col,
                edgecolor="black",
                linewidth=1.1,
                zorder=3,
            )
            ax_l.text(
                r["max_bond"] * 1.25 if r["max_bond"] >= 10 else r["max_bond"] + 0.55,
                yi,
                f"{r['max_bond']:,}  (mTM {r['mean_tm']:.3f})",
                fontsize=8.9,
                fontweight="bold",
                color=COLOR_RED,
                ha="left",
                va="center",
                zorder=5,
            )
        else:
            # Crisp 0-bond marker right on the 0 tick + exact mTM & mLDDT badge.
            ax_l.scatter(
                [0.0],
                [yi],
                color=col,
                marker="o" if r["role"] != "e2e_pass" else "D",
                s=76,
                edgecolors="black",
                linewidths=0.9,
                zorder=5,
            )
            txt_col = COLOR_GREEN if r["role"] == "e2e_pass" else (COLOR_BLUE_MAIN if r["role"] == "diff_pass" else COLOR_DARK)
            ax_l.text(
                0.45,
                yi,
                f"0 bonds  (mTM {r['mean_tm']:.3f}, mLDDT {r['mean_lddt']:.3f})",
                fontsize=8.8,
                fontweight="bold" if r["role"] in ("e2e_pass", "diff_pass") else "normal",
                color=txt_col,
                ha="left",
                va="center",
                zorder=5,
            )

    # Subtle group separators between Standalone Failures, Diffusion Pass, and Combined E2E.
    ax_l.axhline(5.5, color=COLOR_NEUTRAL, linestyle=":", linewidth=1.2, zorder=1)
    ax_l.axhline(3.5, color=COLOR_NEUTRAL, linestyle=":", linewidth=1.2, zorder=1)

    ax_l.text(
        195000,
        6.05,
        "meanTM > 0.81 hides\nbroken covalent bonds",
        fontsize=8.5,
        fontweight="bold",
        color=COLOR_RED,
        ha="right",
        va="bottom",
        bbox={"facecolor": fs.tint(COLOR_RED_TINT, 0.55), "edgecolor": "none", "pad": 3.0},
        zorder=5,
    )

    ax_l.set_xlim(-0.45, 230000.0)
    ax_l.set_ylim(-0.65, len(d_rows) - 0.30)
    ax_l.set_yticks(y_l)
    ax_l.set_yticklabels([r["label"] for r in d_rows], fontsize=9.5)
    _format_log_x_ticks(ax_l, [0, 1, 10, 100, 1000, 10000], ["0", "1", "10", "100", "1,000", "10,000"])
    ax_l.set_xlabel("Broken covalent bonds (5-sample max, log scale)", fontsize=11.8)
    ax_l.set_title("(b) Diffusion L (read-only) & Combined E2E (L1 broken bonds)", loc="left", pad=10, fontsize=11.4)
    fs.light_grid(ax_l, axis="x")

    l_handles = [
        Patch(facecolor=COLOR_RED, edgecolor="black", lw=1.0, label="Standalone low-bit fail"),
        Patch(facecolor=COLOR_BLUE_MAIN, edgecolor="black", lw=1.0, label="Diffusion only (0 bonds)"),
        Patch(facecolor=COLOR_GREEN, edgecolor="black", lw=1.0, label="Combined Trunk+Diff E2E (0 bonds)"),
        Patch(facecolor=COLOR_GRAY, edgecolor="black", lw=1.0, label="BF16 (GPU, 0 bonds)"),
    ]
    ax_l.legend(
        handles=l_handles,
        loc="lower right",
        fontsize=8.0,
        handlelength=1.35,
        labelspacing=0.22,
        borderaxespad=0.25,
        bbox_to_anchor=(1.00, 0.04),
    )

    return fs.save(fig, out_dir, STEM_ACCURACY)


def draw_memory_scaling(data: dict, out_dir: Path) -> list[Path]:
    """Figure 2: Peak allocated GPU memory across 2k-10k (3 bars vs. BF16 GPU)."""
    fig, (ax_z, ax_l) = plt.subplots(1, 2, figsize=(14.4, 5.8))
    height = fig.get_size_inches()[1]
    fig.subplots_adjust(left=0.065, right=0.985, top=1 - 1.32 / height, bottom=0.145, wspace=0.21)

    t_list = ", ".join(data["target_names"])
    bus_suffix = f", fuse3 {data['bus']}" if data["bus"] != "bus unset" else ""
    subtitle = fs.settings(
        f"{data['gpu_name']} ({data['vram_limit_gib']:.1f} GiB VRAM{bus_suffix})",
        None,
        None,
        None,
        f"Both panels: {t_list} (trunk block; {data['samples']}x{data['steps']}-step diffusion)",
    )
    fs.header(fig, TITLE_MEMORY, subtitle)

    x = np.arange(4, dtype=float)
    w = 0.25
    offsets = (-w, 0.0, w)
    summ = data["summary"]

    # ------------------------------------------------------------------
    # Panel (a) Left: Trunk Z real AF3 Pairformer block (peak allocated GPU GiB).
    # ------------------------------------------------------------------
    print(f"[{STEM_MEMORY}] Panel (a) Trunk Z peak allocated GPU memory (GiB):")
    for row in data["trunk"]:
        m = row["modes"]
        print(
            f"  {row['label']:4s}: bf16_gpu={m['bf16_resident']['alloc_gib']:.3f}, "
            f"mxfp8_i4={m['mxfp8_i4lo']['alloc_gib']:.3f} (cpu={m['mxfp8_i4lo']['host_z_gib']:.1f}), "
            f"int4_i8={m['int4_i8lo']['alloc_gib']:.3f} (cpu={m['int4_i8lo']['host_z_gib']:.1f})"
        )

    z_handles: list[Patch] = []
    for (mkey, mlabel, color, hatch), off in zip(TRUNK_MODE_SPEC, offsets):
        vals = [row["modes"][mkey]["alloc_gib"] for row in data["trunk"]]
        ax_z.bar(
            x + off,
            vals,
            width=w * 0.90,
            color=color,
            edgecolor="black",
            linewidth=1.05,
            hatch=hatch,
            zorder=3,
        )
        z_handles.append(Patch(facecolor=color, edgecolor="black", lw=1.0, hatch=hatch, label=mlabel))

    # Crisp staggered 10k savings callouts vs BF16 (GPU).
    t10 = data["trunk"][-1]["modes"]
    ax_z.annotate(
        f"-{summ['trunk_10k_mxfp8_save_gib']:.1f} GiB",
        xy=(3 + offsets[1], t10["mxfp8_i4lo"]["alloc_gib"]),
        xytext=(3 + offsets[1] + 0.01, 56.5),
        fontsize=8.9,
        fontweight="bold",
        color=COLOR_BLUE_SEC,
        ha="center",
        va="bottom",
        arrowprops={"arrowstyle": "->", "color": COLOR_BLUE_SEC, "lw": 1.25, "shrinkA": 1, "shrinkB": 3},
        zorder=6,
    )
    ax_z.annotate(
        f"-{summ['trunk_10k_int4_save_gib']:.1f} GiB\nvs. BF16 (GPU)",
        xy=(3 + offsets[2], t10["int4_i8lo"]["alloc_gib"]),
        xytext=(3 + offsets[2] + 0.02, 64.8),
        fontsize=8.9,
        fontweight="bold",
        color=COLOR_BLUE_MAIN,
        ha="center",
        va="bottom",
        arrowprops={"arrowstyle": "->", "color": COLOR_BLUE_MAIN, "lw": 1.25, "shrinkA": 1, "shrinkB": 3},
        zorder=6,
    )
    ax_z.text(
        3 + offsets[0],
        t10["bf16_resident"]["alloc_gib"] + 1.2,
        f"{t10['bf16_resident']['alloc_gib']:.1f}",
        fontsize=8.6,
        fontweight="bold",
        color=COLOR_DARK,
        ha="center",
        va="bottom",
    )

    # Concise 10k savings + CPU RAM note in open mid-left space.
    t10_tag = data["trunk"][-1]["name"] or f"N={data['trunk'][-1]['n']:,}"
    ax_z.text(
        -0.42,
        41.0,
        f"At 10k ({t10_tag}): MXFP8+INT4 cuts {summ['trunk_10k_mxfp8_save_gib']:.1f} GiB\n"
        f"({summ['trunk_10k_mxfp8_host_gib']:.1f} GiB CPU RAM); INT4+INT8 cuts {summ['trunk_10k_int4_save_gib']:.1f} GiB\n"
        f"({summ['trunk_10k_int4_host_gib']:.1f} GiB CPU RAM) vs. BF16 (GPU)",
        fontsize=8.5,
        color=COLOR_INK,
        ha="left",
        va="center",
        bbox={"facecolor": fs.tint(COLOR_NEUTRAL, 0.28), "edgecolor": "none", "pad": 3.4},
        zorder=5,
    )

    ax_z.set_xlim(-0.55, 3.60)
    ax_z.set_ylim(0.0, 76.5)
    ax_z.set_xticks(x)
    ax_z.set_xticklabels([r["tick_label"] for r in data["trunk"]], fontsize=10.6)
    ax_z.set_yticks([0, 10, 20, 30, 40, 50, 60, 70])
    ax_z.set_xlabel("Target protein (sequence length)", fontsize=12.0)
    ax_z.set_ylabel("Peak allocated GPU memory (GiB)", fontsize=12.0)
    ax_z.set_title("(a) Trunk Z (read-write 528\u00d7: needs \u226512 bits)", loc="left", pad=10, fontsize=11.6)
    fs.light_grid(ax_z, axis="y")
    ax_z.legend(
        handles=z_handles,
        loc="upper left",
        ncol=1,
        fontsize=8.8,
        handlelength=1.45,
        labelspacing=0.26,
        borderaxespad=0.25,
    )

    # ------------------------------------------------------------------
    # Panel (b) Right: Diffusion L production Model.sample_diffusion (peak allocated GPU GiB).
    # ------------------------------------------------------------------
    print(f"[{STEM_MEMORY}] Panel (b) Diffusion L peak allocated GPU memory (GiB):")
    for row in data["diff"]:
        a = row["arms"]
        b_res = "OOM" if a["bf16_resident"]["status"] == "oom" else f"{a['bf16_resident']['alloc_gib']:.3f}"
        print(
            f"  {row['size_key']:4s} ({row['name']:4s}): bf16_gpu={b_res}, "
            f"int4={a['packed_int4']['alloc_gib']:.3f}, "
            f"2b_i4={a['packed_u2max_3d']['alloc_gib']:.3f} "
            f"(tiles={a['packed_u2max_3d']['tile_frac_pct']:.2f}%, slab={a['packed_u2max_3d']['slab_gpu_mib']:.1f} MiB)"
        )

    vram = data["vram_limit_gib"]
    ax_l.axhline(vram, color=COLOR_RED, linestyle="--", linewidth=1.7, zorder=2)
    ax_l.text(
        -0.46,
        vram + 1.8,
        f"{vram:.1f} GiB VRAM limit",
        fontsize=9.1,
        fontweight="bold",
        color=COLOR_RED,
        ha="left",
        va="bottom",
    )

    l_handles: list[Patch] = []
    for (akey, alabel, color, hatch), off in zip(DIFF_MODE_SPEC, offsets):
        for xi, row in enumerate(data["diff"]):
            arm = row["arms"][akey]
            if arm["status"] == "oom":
                ax_l.bar(
                    xi + off,
                    vram,
                    width=w * 0.90,
                    color=COLOR_RED_TINT,
                    edgecolor=COLOR_RED,
                    linewidth=1.5,
                    hatch="xxx",
                    zorder=3,
                )
                ax_l.text(
                    xi + off,
                    vram + 2.0,
                    f"OOM\n(>{vram:.0f} GiB)",
                    fontsize=8.6,
                    fontweight="bold",
                    color=COLOR_RED,
                    ha="center",
                    va="bottom",
                    zorder=6,
                )
            else:
                ax_l.bar(
                    xi + off,
                    arm["alloc_gib"],
                    width=w * 0.90,
                    color=color,
                    edgecolor="black",
                    linewidth=1.05,
                    hatch=hatch,
                    zorder=3,
                )
        l_handles.append(Patch(facecolor=color, edgecolor="black", lw=1.0, hatch=hatch, label=alabel))

    # Crisp 8k savings callout and 10k fitting values + tile/slab note.
    d8 = data["diff"][2]["arms"]
    d10 = data["diff"][3]["arms"]
    ax_l.annotate(
        f"-{summ['diff_8k_u2_save_gib']:.1f} GiB\nvs. BF16 (GPU)",
        xy=(2 + offsets[2], d8["packed_u2max_3d"]["alloc_gib"]),
        xytext=(2 + offsets[2] - 0.05, d8["packed_u2max_3d"]["alloc_gib"] + 22.0),
        fontsize=8.8,
        fontweight="bold",
        color=COLOR_BLUE_MAIN,
        ha="center",
        va="bottom",
        arrowprops={"arrowstyle": "->", "color": COLOR_BLUE_MAIN, "lw": 1.25, "shrinkA": 1, "shrinkB": 3},
        zorder=6,
    )
    ax_l.text(
        2 + offsets[0],
        d8["bf16_resident"]["alloc_gib"] + 1.5,
        f"{d8['bf16_resident']['alloc_gib']:.1f}",
        fontsize=8.5,
        fontweight="bold",
        color=COLOR_DARK,
        ha="center",
        va="bottom",
    )
    ax_l.text(
        3 + offsets[1],
        d10["packed_int4"]["alloc_gib"] + 1.6,
        f"{d10['packed_int4']['alloc_gib']:.1f}",
        fontsize=8.6,
        fontweight="bold",
        color=COLOR_BLUE_SEC,
        ha="center",
        va="bottom",
    )
    ax_l.text(
        3 + offsets[2],
        d10["packed_u2max_3d"]["alloc_gib"] + 1.6,
        f"{d10['packed_u2max_3d']['alloc_gib']:.1f}",
        fontsize=8.6,
        fontweight="bold",
        color=COLOR_BLUE_MAIN,
        ha="center",
        va="bottom",
    )
    ax_l.text(
        -0.42,
        52.0,
        f"10k 2-bit GPU + INT4 CPU fits at {d10['packed_u2max_3d']['alloc_gib']:.1f} GiB\n"
        f"({summ['diff_10k_u2_tile_pct']:.2f}% 3D tiles, {summ['diff_10k_u2_slab_mib']:.0f} MiB slab; INT4: {d10['packed_int4']['alloc_gib']:.1f} GiB);\n"
        "10k BF16 (GPU) OOMs (graph & eager)",
        fontsize=8.5,
        color=COLOR_INK,
        ha="left",
        va="center",
        bbox={"facecolor": fs.tint(COLOR_NEUTRAL, 0.28), "edgecolor": "none", "pad": 3.4},
        zorder=5,
    )

    ax_l.set_xlim(-0.55, 3.60)
    ax_l.set_ylim(0.0, 118.0)
    ax_l.set_xticks(x)
    ax_l.set_xticklabels([r["tick_label"] for r in data["diff"]], fontsize=10.6)
    ax_l.set_yticks([0, 20, 40, 60, 80, 100])
    ax_l.set_xlabel("Target protein (sequence length)", fontsize=12.0)
    ax_l.set_ylabel("Peak allocated GPU memory (GiB)", fontsize=12.0)
    ax_l.set_title("(b) Diffusion L (read-only: 4b GPU or 2b+4b residual)", loc="left", pad=10, fontsize=11.6)
    fs.light_grid(ax_l, axis="y")
    ax_l.legend(
        handles=l_handles,
        loc="upper left",
        ncol=1,
        fontsize=8.8,
        handlelength=1.45,
        labelspacing=0.26,
        borderaxespad=0.25,
        bbox_to_anchor=(0.012, 0.785),
    )

    return fs.save(fig, out_dir, STEM_MEMORY)


def draw_speed_scaling(data: dict, out_dir: Path) -> list[Path]:
    """Figure 3: Wall-clock speed across 2k-10k (3 bars vs. BF16 GPU)."""
    fig, (ax_z, ax_l) = plt.subplots(1, 2, figsize=(14.4, 5.8))
    height = fig.get_size_inches()[1]
    fig.subplots_adjust(left=0.068, right=0.985, top=1 - 1.32 / height, bottom=0.145, wspace=0.21)

    if data["exclusive_card_of_record"]:
        hw_tag = f"{data['gpu_name']} (exclusive fuse3 {data['bus']})"
    else:
        hw_tag = f"{data['gpu_name']} (fuse3 {data['bus']}, shared-node preliminary timing)"
    subtitle = fs.settings(
        hw_tag,
        None,
        None,
        None,
        f"Left: median s/block ({data['trunk_repeats']} rpt); Right: {data['samples']}x{data['steps']}-step total s (1 pass)",
    )
    fs.header(fig, TITLE_SPEED, subtitle)

    x = np.arange(4, dtype=float)
    w = 0.25
    offsets = (-w, 0.0, w)
    summ = data["summary"]

    # ------------------------------------------------------------------
    # Panel (a) Left: Trunk Z real AF3 Pairformer block (s/block, log scale, lower is faster).
    # ------------------------------------------------------------------
    print(f"[{STEM_SPEED}] Panel (a) Trunk Z wall-clock speed (median s/block, 3 rpt):")
    for row in data["trunk"]:
        m = row["modes"]
        print(
            f"  {row['label']:4s}: bf16_gpu={m['bf16_resident']['median_s']:.4f}s, "
            f"mxfp8_i4={m['mxfp8_i4lo']['median_s']:.4f}s ({m['mxfp8_i4lo']['speedup_vs_resident_x']:.3f}x gpu), "
            f"int4_i8={m['int4_i8lo']['median_s']:.4f}s ({m['int4_i8lo']['speedup_vs_resident_x']:.3f}x gpu)"
        )

    z_handles: list[Patch] = []
    for (mkey, mlabel, color, hatch), off in zip(TRUNK_MODE_SPEC, offsets):
        meds = [row["modes"][mkey]["median_s"] for row in data["trunk"]]
        yerr_lo = [row["modes"][mkey]["median_s"] - row["modes"][mkey]["min_s"] for row in data["trunk"]]
        yerr_hi = [row["modes"][mkey]["max_s"] - row["modes"][mkey]["median_s"] for row in data["trunk"]]
        ax_z.bar(
            x + off,
            meds,
            width=w * 0.90,
            color=color,
            edgecolor="black",
            linewidth=1.05,
            hatch=hatch,
            yerr=[yerr_lo, yerr_hi],
            error_kw={"ecolor": COLOR_INK, "elinewidth": 1.15, "capsize": 2.4, "capthick": 1.0, "zorder": 5},
            zorder=3,
        )
        z_handles.append(Patch(facecolor=color, edgecolor="black", lw=1.0, hatch=hatch, label=mlabel))

    # Crisp per-length speed-vs-BF16(GPU) tags directly above MXFP8 GPU + INT4 CPU bars.
    for xi, row in enumerate(data["trunk"]):
        mx = row["modes"]["mxfp8_i4lo"]
        sp = mx["speedup_vs_resident_x"]
        ax_z.text(
            xi + offsets[1],
            mx["max_s"] * 1.18,
            f"{_fmt_2d(sp)}\u00d7",
            fontsize=8.8,
            fontweight="bold",
            color=COLOR_BLUE_SEC,
            ha="center",
            va="bottom",
            zorder=6,
        )

    # Honest architectural note explaining narrowing gap vs. BF16 (GPU) -> epilogue fusion motivation.
    t2_sp = data["trunk"][0]["modes"]["mxfp8_i4lo"]["speedup_vs_resident_x"]
    t10_mx_sp = data["trunk"][3]["modes"]["mxfp8_i4lo"]["speedup_vs_resident_x"]
    t10_i4_sp = data["trunk"][3]["modes"]["int4_i8lo"]["speedup_vs_resident_x"]
    t10_lo, t10_hi = sorted((t10_mx_sp, t10_i4_sp))
    rem_lo = round((1.0 - t10_hi) * 100.0)
    rem_hi = round((1.0 - t10_lo) * 100.0)
    rem_txt = f"~{rem_lo}%" if rem_lo == rem_hi else f"~{rem_lo}\u2013{rem_hi}%"
    ax_z.text(
        -0.42,
        6.2,
        f"Unfused pack vs. BF16 (GPU):\n"
        f"gap narrows from {_fmt_2d(t2_sp)}\u00d7 (2k) to {_fmt_2d(t10_lo)}\u00d7\u2013{_fmt_2d(t10_hi)}\u00d7 (10k)\n"
        "as O(N\u00b3) compute dominates\n"
        f"(epilogue fusion targets that last {rem_txt})",
        fontsize=8.4,
        color=COLOR_INK,
        ha="left",
        va="center",
        bbox={"facecolor": fs.tint(COLOR_NEUTRAL, 0.28), "edgecolor": "none", "pad": 3.4},
        zorder=5,
    )

    ax_z.set_yscale("log")
    ax_z.set_xlim(-0.55, 3.58)
    ax_z.set_ylim(0.06, 55.0)
    ax_z.set_xticks(x)
    ax_z.set_xticklabels([r["tick_label"] for r in data["trunk"]], fontsize=10.6)
    ax_z.yaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1, 2, 5, 10, 20]))
    ax_z.yaxis.set_major_formatter(FixedFormatter(["0.1", "0.2", "0.5", "1", "2", "5", "10", "20"]))
    ax_z.yaxis.set_minor_formatter(NullFormatter())
    ax_z.set_xlabel("Target protein (sequence length)", fontsize=12.0)
    ax_z.set_ylabel("Median time per block (s, log scale)", fontsize=12.0)
    ax_z.set_title("(a) Trunk Z: time per block (s, lower is faster)", loc="left", pad=10, fontsize=11.6)
    fs.light_grid(ax_z, axis="y")
    ax_z.legend(
        handles=z_handles,
        loc="upper left",
        ncol=1,
        fontsize=8.8,
        handlelength=1.45,
        labelspacing=0.26,
        borderaxespad=0.25,
    )

    # ------------------------------------------------------------------
    # Panel (b) Right: Diffusion L production 5x200-step total s (lower is faster).
    # ------------------------------------------------------------------
    print(f"[{STEM_SPEED}] Panel (b) Diffusion L wall-clock speed (5x200-step total s):")
    for row in data["diff"]:
        a = row["arms"]
        b_res = "OOM" if a["bf16_resident"]["status"] == "oom" else f"{a['bf16_resident']['total_s']:.3f}s"
        i4_res = "n/a" if a["packed_int4"]["vs_resident_x"] is None else f"{a['packed_int4']['vs_resident_x']:.3f}x gpu"
        u2_res = "n/a" if a["packed_u2max_3d"]["vs_resident_x"] is None else f"{a['packed_u2max_3d']['vs_resident_x']:.3f}x gpu"
        print(
            f"  {row['size_key']:4s} ({row['name']:4s}): bf16_gpu={b_res}, "
            f"int4={a['packed_int4']['total_s']:.3f}s ({i4_res}), "
            f"2b_i4={a['packed_u2max_3d']['total_s']:.3f}s ({u2_res})"
        )

    l_handles: list[Patch] = []
    for (akey, alabel, color, hatch), off in zip(DIFF_MODE_SPEC, offsets):
        for xi, row in enumerate(data["diff"]):
            arm = row["arms"][akey]
            if arm["status"] == "oom":
                ax_l.bar(
                    xi + off,
                    32.0,
                    width=w * 0.90,
                    color=COLOR_RED_TINT,
                    edgecolor=COLOR_RED,
                    linewidth=1.4,
                    hatch="xxx",
                    zorder=3,
                )
                ax_l.text(
                    xi + off,
                    38.0,
                    "OOM",
                    fontsize=8.8,
                    fontweight="bold",
                    color=COLOR_RED,
                    ha="center",
                    va="bottom",
                    rotation=90,
                    zorder=6,
                )
            else:
                ax_l.bar(
                    xi + off,
                    arm["total_s"],
                    width=w * 0.90,
                    color=color,
                    edgecolor="black",
                    linewidth=1.05,
                    hatch=hatch,
                    zorder=3,
                )
        l_handles.append(Patch(facecolor=color, edgecolor="black", lw=1.0, hatch=hatch, label=alabel))

    # Crisp 8k speedup-vs-BF16(GPU) tags and 10k exact times directly from JSON.
    d8 = data["diff"][2]["arms"]
    d10 = data["diff"][3]["arms"]
    ax_l.text(
        2 + offsets[0],
        d8["bf16_resident"]["total_s"] + 6.0,
        f"{d8['bf16_resident']['total_s']:.0f}s",
        fontsize=8.5,
        fontweight="bold",
        color=COLOR_DARK,
        ha="center",
        va="bottom",
    )
    ax_l.text(
        2 + offsets[1],
        d8["packed_int4"]["total_s"] + 6.0,
        f"{_fmt_2d(d8['packed_int4']['vs_resident_x'])}\u00d7",
        fontsize=8.7,
        fontweight="bold",
        color=COLOR_BLUE_SEC,
        ha="center",
        va="bottom",
    )
    ax_l.text(
        2 + offsets[2],
        d8["packed_u2max_3d"]["total_s"] + 6.0,
        f"{_fmt_2d(d8['packed_u2max_3d']['vs_resident_x'])}\u00d7",
        fontsize=8.7,
        fontweight="bold",
        color=COLOR_BLUE_MAIN,
        ha="center",
        va="bottom",
    )
    ax_l.text(
        3 + offsets[1],
        d10["packed_int4"]["total_s"] + 6.0,
        f"{d10['packed_int4']['total_s']:.0f}s",
        fontsize=8.8,
        fontweight="bold",
        color=COLOR_BLUE_SEC,
        ha="center",
        va="bottom",
    )
    ax_l.text(
        3 + offsets[2],
        d10["packed_u2max_3d"]["total_s"] + 6.0,
        f"{d10['packed_u2max_3d']['total_s']:.0f}s",
        fontsize=8.8,
        fontweight="bold",
        color=COLOR_BLUE_MAIN,
        ha="center",
        va="bottom",
    )

    # Summary callout box in open mid-left sky above 2k/4k bars.
    ax_l.text(
        -0.42,
        255.0,
        f"2k\u20138k: INT4 GPU ({_fmt_2d(summ['diff_int4_min_x'])}\u00d7\u2013{_fmt_2d(summ['diff_int4_max_x'])}\u00d7) &\n"
        f"2-bit GPU + INT4 CPU ({_fmt_2d(summ['diff_2b_min_x'])}\u00d7\u2013{_fmt_2d(summ['diff_2b_max_x'])}\u00d7)\n"
        "both beat BF16 (GPU) in less VRAM\n"
        f"10k: BF16 (GPU) OOMs; both finish in {d10['packed_int4']['total_s']:.0f}\u2013{d10['packed_u2max_3d']['total_s']:.0f}s",
        fontsize=8.5,
        color=COLOR_INK,
        ha="left",
        va="center",
        bbox={"facecolor": fs.tint(COLOR_NEUTRAL, 0.28), "edgecolor": "none", "pad": 3.5},
        zorder=5,
    )

    ax_l.set_xlim(-0.55, 3.58)
    ax_l.set_ylim(0.0, 420.0)
    ax_l.set_xticks(x)
    ax_l.set_xticklabels([r["tick_label"] for r in data["diff"]], fontsize=10.6)
    ax_l.set_yticks([0, 100, 200, 300, 400])
    ax_l.set_xlabel("Target protein (sequence length)", fontsize=12.0)
    ax_l.set_ylabel("Total diffusion wall time (s, lower is faster)", fontsize=12.0)
    ax_l.set_title("(b) Diffusion L: total 5x200-step time (s, lower is faster)", loc="left", pad=10, fontsize=11.6)
    fs.light_grid(ax_l, axis="y")
    ax_l.legend(
        handles=l_handles,
        loc="upper left",
        ncol=1,
        fontsize=8.8,
        handlelength=1.45,
        labelspacing=0.26,
        borderaxespad=0.25,
    )

    return fs.save(fig, out_dir, STEM_SPEED)


def render_all(data_root: Path, out_dir: Path) -> list[Path]:
    """Load the seven audited JSONs under ``data_root`` and write all three PNG + PDF pairs."""
    root = Path(data_root)
    g57a = load_json(root / GATE57A_REL)
    g52a = load_json(root / GATE52A_REL)
    g51 = load_json(root / GATE51_REL)
    g52b = load_json(root / GATE52B_REL)
    g56 = load_json(root / GATE56_REL)
    e2e = load_json(root / E2E_29333_REL)
    li = load_json(root / SCALING_29393_REL)

    acc_data = extract_accuracy_all_modes(g57a, g52a, g51, g52b, g56, e2e)
    scale_data = extract_scaling_29393(li)

    fs.apply()
    paths: list[Path] = []
    paths.extend(draw_accuracy_all_modes(acc_data, out_dir))
    paths.extend(draw_memory_scaling(scale_data, out_dir))
    paths.extend(draw_speed_scaling(scale_data, out_dir))
    return paths


def main(argv: list[str] | None = None) -> list[Path]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="directory containing Gate 51/52/56/57, e2e-split-mantissa, and long-input-split-mantissa JSONs (default: %(default)s)",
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
