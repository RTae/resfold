"""Plot the 3-panel real-model AlphaFold 3 pair-activation symmetry heatmap.

Reads an audited `.npz` snapshot dumped by
``benchmarks/accuracy/virtualfold_layer_symmetry_probe.py --dump-heatmap-npz``
and renders one ``figures4papers``-styled 300 dpi PNG (with header) and
header-free vector PDF pair into ``--out-dir``:

- ``fig-empirical-virtualfold-layer-heatmap.{png,pdf}`` (default stem):
  - Panel (a): Signed PC1 of Layer ``k`` pair activations ``Z`` in flat entity
    order with dashed entity-quadrant dividers.
  - Panel (b): Exact same tensor and shared PC1 color scale in permuted unit
    order ``U_0..U_{M-1}``, highlighting the unique reference strip ``Row U0``
    and subtle unit-block boundaries.
  - Panel (c): ``M x M`` cyclic block relative RMSE (%) of ``Block(U_u, U_v)``
    against ``Block(U_0, U_{(v - u) mod M})`` with ``Row U0`` as the ``0.0%``
    reference.

Strict provenance invariants enforced by construction:
- Enforces ``schema_version == 1``, ``probe == "virtualfold_layer_symmetry_heatmap"``,
  ``timing_claims_permitted is False``, ``exact_full_grid is True``, and full
  shape/boundary agreement against ``metadata_json``.
- Derives all titles, settings, axis ticks, and color limits from the `.npz`
  data and metadata with zero hardcoded GPU, length, or PDB constants.
- Never prints or draws hostnames, job IDs, commit hashes, timing fields, or
  local file paths.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import string
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import figstyle as fs  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA = REPO / "benchmarks" / "result-data" / "virtualfold_layer_heatmap_h100.npz"
DEFAULT_OUT_DIR = REPO / "benchmarks" / "figures" / "out"

DEFAULT_STEM = "fig-empirical-virtualfold-layer-heatmap"
TITLE = "Inter-copy pair repetition in AlphaFold 3"
FIG_SIZE = (14.6, 5.15)

EXPECTED_SCHEMA_VERSION = 1
EXPECTED_PROBE = "virtualfold_layer_symmetry_heatmap"

REQUIRED_ARRAYS: tuple[str, ...] = (
    "flat_pc1",
    "permuted_pc1",
    "flat_l2",
    "permuted_l2",
    "cyclic_block_rel_rmse",
    "cyclic_block_max_abs",
    "flat_pixel_boundaries",
    "entity_token_boundaries",
    "metadata_json",
)

REQUIRED_METADATA_KEYS: tuple[str, ...] = (
    "schema_version",
    "probe",
    "timing_claims_permitted",
    "exact_full_grid",
    "case",
    "pdb_id",
    "mode",
    "phase",
    "layer_idx",
    "m_copies",
    "unit_len",
    "n_valid",
    "n_pad",
    "channels",
    "bins_per_unit",
    "grid_size",
    "entity_copy_counts",
    "flat_run_entity_ids",
    "flat_run_chain_counts",
    "flat_run_token_counts",
    "recycles",
    "seed",
    "dtype",
    "execution",
    "commit",
    "gpu_name",
    "pc1_explained_var_ratio",
    "pc1_asymmetry_ratio",
    "orbit_rel_rmse",
    "non_row0_max_rel_rmse",
    "non_row0_mean_rel_rmse",
)


def _nice_ceil(val: float, step: float) -> float:
    return float(math.ceil(max(val, step) / step) * step)


def _format_gpu_label(gpu_name: str) -> str:
    """Return a clean GPU label with GiB units and no hostname."""
    label = str(gpu_name).strip()
    label = re.sub(r"\b80\s*GB\b", "80 GiB", label)
    if "H100" in label and "GB" not in label and "GiB" not in label:
        return f"{label} 80 GiB"
    return label


def _format_mode_label(mode: str) -> str:
    """Map internal probe mode tag to plain-English wording."""
    low = str(mode).strip().lower()
    if low == "canonical_dedup":
        return "copy-aligned input"
    if low == "cyclic_relpos":
        return "cyclic-offset input"
    if low == "raw":
        return "unaligned input"
    return low.replace("_", " ")


def _format_phase_label(phase: str) -> str:
    """Map internal phase tag to clean display capitalization."""
    low = str(phase).strip().lower()
    if low == "trunk":
        return "Trunk"
    if low == "diffusion":
        return "Diffusion"
    if low == "conf_init":
        return "Confidence init"
    if low == "confidence":
        return "Confidence"
    return low.replace("_", " ").capitalize()


def _format_dtype_label(dtype: str) -> str:
    """Format dtype string cleanly for the settings line."""
    low = str(dtype).strip().lower()
    if low in ("bfloat16", "bf16"):
        return "BF16"
    if low in ("float32", "fp32"):
        return "FP32"
    if low in ("float16", "fp16"):
        return "FP16"
    return str(dtype).strip().upper()


def _parse_metadata_json(raw: Any) -> dict[str, Any]:
    """Decode the 0-d unicode numpy scalar holding JSON metadata."""
    arr = np.asarray(raw)
    if arr.ndim != 0:
        raise ValueError(f"metadata_json must be a 0-d scalar array, got shape {arr.shape}")
    scalar = arr.item()
    if isinstance(scalar, bytes):
        scalar = scalar.decode("utf-8")
    if not isinstance(scalar, str):
        raise ValueError(f"metadata_json must decode to str, got {type(scalar).__name__}")
    try:
        meta = json.loads(scalar)
    except json.JSONDecodeError as exc:
        raise ValueError(f"metadata_json is not valid JSON: {exc}") from exc
    if not isinstance(meta, dict):
        raise ValueError(f"metadata_json must decode to a JSON object, got {type(meta).__name__}")
    return meta


def _require_array(
    arrays: Mapping[str, Any],
    name: str,
    *,
    expected_shape: tuple[int, ...],
    non_negative: bool = False,
) -> np.ndarray:
    if name not in arrays:
        raise ValueError(f"Missing required array {name!r}")
    arr = np.asarray(arrays[name], dtype=np.float64)
    if arr.shape != expected_shape:
        raise ValueError(f"{name} shape mismatch: expected {expected_shape}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    if non_negative and np.any(arr < 0.0):
        raise ValueError(f"{name} contains negative values")
    return arr


def _require_boundaries(
    arrays: Mapping[str, Any],
    name: str,
    *,
    expected_len: int,
    expected_end: int | None = None,
) -> np.ndarray:
    if name not in arrays:
        raise ValueError(f"Missing required array {name!r}")
    raw = np.asarray(arrays[name])
    if raw.ndim != 1 or raw.shape[0] != expected_len:
        raise ValueError(f"{name} shape mismatch: expected ({expected_len},), got {raw.shape}")
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"{name} must have integer dtype, got {raw.dtype}")
    arr = raw.astype(np.int64, copy=False)
    if int(arr[0]) != 0:
        raise ValueError(f"{name} must start at 0, got {int(arr[0])}")
    if np.any(np.diff(arr) <= 0):
        raise ValueError(f"{name} must be strictly increasing, got {arr.tolist()}")
    if expected_end is not None and int(arr[-1]) != expected_end:
        raise ValueError(f"{name} must end at {expected_end}, got {int(arr[-1])}")
    return arr


def validate_heatmap_data(arrays: Mapping[str, Any], meta: Mapping[str, Any]) -> dict[str, Any]:
    """Validate `.npz` arrays against `metadata_json` and enforce provenance guards."""
    missing_meta = [k for k in REQUIRED_METADATA_KEYS if k not in meta]
    if missing_meta:
        raise ValueError(f"metadata_json missing required keys: {missing_meta}")

    if meta.get("schema_version") != EXPECTED_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported schema_version {meta.get('schema_version')!r}; expected {EXPECTED_SCHEMA_VERSION}"
        )
    if meta.get("probe") != EXPECTED_PROBE:
        raise ValueError(f"Unexpected probe {meta.get('probe')!r}; expected {EXPECTED_PROBE!r}")
    if meta.get("timing_claims_permitted") is not False:
        raise ValueError("Audited heatmap snapshot must explicitly set timing_claims_permitted=False")
    if meta.get("exact_full_grid") is not True:
        raise ValueError("Audited heatmap snapshot must explicitly set exact_full_grid=True")

    m_copies = int(meta["m_copies"])
    bins_per_unit = int(meta["bins_per_unit"])
    grid_size = int(meta["grid_size"])
    unit_len = int(meta["unit_len"])
    n_valid = int(meta["n_valid"])
    n_pad = int(meta["n_pad"])
    channels = int(meta["channels"])
    layer_idx = int(meta["layer_idx"])
    recycles = int(meta["recycles"])

    if m_copies < 2:
        raise ValueError(f"m_copies must be >= 2, got {m_copies}")
    if bins_per_unit < 1:
        raise ValueError(f"bins_per_unit must be >= 1, got {bins_per_unit}")
    if grid_size != m_copies * bins_per_unit:
        raise ValueError(f"grid_size ({grid_size}) != m_copies * bins_per_unit ({m_copies * bins_per_unit})")
    if unit_len < 1 or n_valid < 1 or n_pad < n_valid or channels < 1:
        raise ValueError(
            f"Invalid shape metadata: unit_len={unit_len}, n_valid={n_valid}, n_pad={n_pad}, channels={channels}"
        )
    if layer_idx < 0 or recycles < 0:
        raise ValueError(f"Invalid layer/recycle metadata: layer_idx={layer_idx}, recycles={recycles}")

    entity_copy_counts = meta["entity_copy_counts"]
    if not isinstance(entity_copy_counts, (list, dict)) or len(entity_copy_counts) == 0:
        raise ValueError("entity_copy_counts must be a non-empty list or dict")

    flat_run_entity_ids = list(meta["flat_run_entity_ids"])
    flat_run_chain_counts = [int(v) for v in meta["flat_run_chain_counts"]]
    flat_run_token_counts = [int(v) for v in meta["flat_run_token_counts"]]
    num_runs = len(flat_run_entity_ids)
    if num_runs < 1:
        raise ValueError("flat_run_entity_ids must be non-empty")
    if len(flat_run_chain_counts) != num_runs or len(flat_run_token_counts) != num_runs:
        raise ValueError(
            "flat_run_entity_ids, flat_run_chain_counts, and flat_run_token_counts must have equal length"
        )
    if any(c <= 0 for c in flat_run_chain_counts) or any(t <= 0 for t in flat_run_token_counts):
        raise ValueError("flat_run_chain_counts and flat_run_token_counts must be positive")

    for scalar_key in (
        "pc1_explained_var_ratio",
        "pc1_asymmetry_ratio",
        "orbit_rel_rmse",
        "non_row0_max_rel_rmse",
        "non_row0_mean_rel_rmse",
    ):
        val = float(meta[scalar_key])
        if not math.isfinite(val):
            raise ValueError(f"metadata_json[{scalar_key!r}] must be finite, got {meta[scalar_key]!r}")

    flat_pc1 = _require_array(arrays, "flat_pc1", expected_shape=(grid_size, grid_size))
    permuted_pc1 = _require_array(arrays, "permuted_pc1", expected_shape=(grid_size, grid_size))
    flat_l2 = _require_array(arrays, "flat_l2", expected_shape=(grid_size, grid_size), non_negative=True)
    permuted_l2 = _require_array(arrays, "permuted_l2", expected_shape=(grid_size, grid_size), non_negative=True)
    cyclic_block_rel_rmse = _require_array(
        arrays,
        "cyclic_block_rel_rmse",
        expected_shape=(m_copies, m_copies),
        non_negative=True,
    )
    cyclic_block_max_abs = _require_array(
        arrays,
        "cyclic_block_max_abs",
        expected_shape=(m_copies, m_copies),
        non_negative=True,
    )
    if float(np.max(np.abs(cyclic_block_rel_rmse[0]))) > 1e-9:
        raise ValueError(
            f"cyclic_block_rel_rmse Row 0 must be 0.0 reference, got max {float(np.max(np.abs(cyclic_block_rel_rmse[0]))):.3e}"
        )

    flat_pixel_boundaries = _require_boundaries(
        arrays,
        "flat_pixel_boundaries",
        expected_len=num_runs + 1,
        expected_end=grid_size,
    )
    entity_token_boundaries = _require_boundaries(
        arrays,
        "entity_token_boundaries",
        expected_len=num_runs + 1,
        expected_end=sum(flat_run_token_counts),
    )
    if not np.array_equal(np.diff(entity_token_boundaries), np.asarray(flat_run_token_counts, dtype=np.int64)):
        raise ValueError("entity_token_boundaries diffs disagree with metadata flat_run_token_counts")

    return {
        "meta": dict(meta),
        "flat_pc1": flat_pc1,
        "permuted_pc1": permuted_pc1,
        "flat_l2": flat_l2,
        "permuted_l2": permuted_l2,
        "cyclic_block_rel_rmse": cyclic_block_rel_rmse,
        "cyclic_block_max_abs": cyclic_block_max_abs,
        "flat_pixel_boundaries": flat_pixel_boundaries,
        "entity_token_boundaries": entity_token_boundaries,
    }


def load_heatmap_npz(path: Path) -> dict[str, Any]:
    """Load and validate an audited layer-symmetry heatmap `.npz` snapshot."""
    npz_path = Path(path)
    with np.load(npz_path, allow_pickle=False) as zf:
        missing_arrays = [name for name in REQUIRED_ARRAYS if name not in zf.files]
        if missing_arrays:
            raise ValueError(f"Heatmap archive missing required arrays: {missing_arrays}")
        arrays = {name: np.array(zf[name], copy=True) for name in REQUIRED_ARRAYS}
    meta = _parse_metadata_json(arrays["metadata_json"])
    return validate_heatmap_data(arrays, meta)


def compute_pc1_vmax(flat_pc1: np.ndarray, permuted_pc1: np.ndarray) -> float:
    """Compute the shared symmetric 99th-percentile diverging limit across Panels (a) and (b)."""
    p99_flat = float(np.percentile(np.abs(flat_pc1), 99.0))
    p99_perm = float(np.percentile(np.abs(permuted_pc1), 99.0))
    return max(p99_flat, p99_perm, 1e-6)


def compute_err_vmax(cyclic_block_rel_rmse: np.ndarray) -> float:
    """Compute the upper color limit (%) for Panel (c), keeping 1-3% errors well contrasted."""
    max_err_pct = float(np.max(cyclic_block_rel_rmse)) * 100.0
    return max(3.5, _nice_ceil(max_err_pct * 1.15, 0.5))


def _unit_tick_indices(m_copies: int) -> list[int]:
    """Select uncluttered unit indices: all units for M <= 6, stepped cleanly for larger M."""
    if m_copies <= 6:
        return list(range(m_copies))
    if m_copies <= 10:
        return list(range(0, m_copies, 2))
    if m_copies <= 16:
        return list(range(0, m_copies, 3))
    step = max(1, math.ceil(m_copies / 5))
    return list(range(0, m_copies, step))


def _build_flat_run_labels(
    entity_ids: list[Any],
    chain_counts: list[int],
) -> list[str]:
    """Derive concise flat-order entity tick labels such as ``A1–A12``, ``B1–B12``."""
    entity_letters: dict[str, str] = {}
    next_letter_idx = 0
    seen_chain_offset: dict[str, int] = {}
    labels: list[str] = []

    for ent_raw, count in zip(entity_ids, chain_counts, strict=True):
        key = str(ent_raw).strip()
        if key not in entity_letters:
            if len(key) == 1 and key.upper() in string.ascii_uppercase and key.upper() not in entity_letters.values():
                entity_letters[key] = key.upper()
            else:
                while (
                    next_letter_idx < len(string.ascii_uppercase)
                    and string.ascii_uppercase[next_letter_idx] in entity_letters.values()
                ):
                    next_letter_idx += 1
                if next_letter_idx < len(string.ascii_uppercase):
                    entity_letters[key] = string.ascii_uppercase[next_letter_idx]
                    next_letter_idx += 1
                else:
                    entity_letters[key] = f"E{len(entity_letters) + 1}"
            seen_chain_offset[key] = 0

        letter = entity_letters[key]
        start_idx = seen_chain_offset[key] + 1
        end_idx = start_idx + int(count) - 1
        seen_chain_offset[key] = end_idx
        if start_idx == end_idx:
            labels.append(f"{letter}{start_idx}")
        else:
            labels.append(f"{letter}{start_idx}\u2013{letter}{end_idx}")
    return labels


def _symmetric_cbar_ticks(vmax: float) -> list[float]:
    """Return 5 clean symmetric diverging colorbar ticks spanning [-vmax, +vmax] with 0 included."""
    target = vmax / 2.0
    exp = math.floor(math.log10(max(target, 1e-12)))
    base = 10.0**exp
    best_step: float | None = None
    for mult in (8.0, 7.5, 6.0, 5.0, 4.0, 3.0, 2.5, 2.0, 1.5, 1.0, 0.8, 0.75, 0.5):
        cand = mult * base
        if 2.0 * cand <= vmax * (1.0 + 1e-9):
            best_step = cand
            break
    if best_step is None or best_step <= 0.0:
        return [-vmax, 0.0, vmax]
    return [-2.0 * best_step, -best_step, 0.0, best_step, 2.0 * best_step]


def _style_heatmap_axes(ax: plt.Axes) -> None:
    """Preserve heavy figures4papers left/bottom spines with crisp thin top/right frame."""
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(2.0)
        ax.spines[side].set_edgecolor("black")
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(0.95)
        ax.spines[side].set_edgecolor(fs.PALETTE["ink"])
    ax.tick_params(axis="both", labelsize=11.0, width=1.6, length=4.5, pad=4.0)


def _highlight_row0_frame(
    ax: plt.Axes,
    width: float,
    height: float,
    *,
    total_extent: float,
    lw: float = 2.1,
) -> None:
    """Draw a high-contrast gold-and-ink highlight frame inset cleanly inside Row U0."""
    inset = 0.006 * total_extent
    rect = Rectangle(
        (-0.5 + inset, -0.5 + inset),
        width - 2.0 * inset,
        height - 2.0 * inset,
        facecolor="none",
        edgecolor=fs.PALETTE["highlight"],
        linewidth=lw,
        joinstyle="miter",
        zorder=6,
        clip_on=True,
    )
    rect.set_path_effects([pe.Stroke(linewidth=lw + 1.8, foreground=fs.PALETTE["ink"]), pe.Normal()])
    ax.add_patch(rect)


def build_subtitle(meta: Mapping[str, Any]) -> str:
    """Build the single settings line from snapshot metadata via ``figstyle.settings``."""
    gpu = _format_gpu_label(str(meta["gpu_name"]))
    passes = int(meta["recycles"]) + 1
    pdb_id = str(meta["pdb_id"]).strip().upper()
    mode_label = _format_mode_label(str(meta["mode"]))
    phase_label = _format_phase_label(str(meta["phase"]))
    layer_idx = int(meta["layer_idx"])
    m_copies = int(meta["m_copies"])
    unit_len = int(meta["unit_len"])
    n_valid = int(meta["n_valid"])
    dtype_label = _format_dtype_label(str(meta["dtype"]))
    detail = (
        f"AF3 {pdb_id} ({mode_label}, M={m_copies}, unit L={unit_len}, N={n_valid:,}), "
        f"{phase_label} layer {layer_idx} {dtype_label}"
    )
    return fs.settings(gpu, None, passes, None, detail)


def _print_audited_summary(
    data: dict[str, Any],
    *,
    stem: str,
    pc1_vmax: float,
    err_vmax: float,
) -> None:
    """Print recomputed heatmap statistics to stdout without hostnames, paths, or timings."""
    meta = data["meta"]
    err_pct = data["cyclic_block_rel_rmse"] * 100.0
    row0_ref_max = float(np.max(np.abs(err_pct[0])))
    non_row0 = err_pct[1:]
    non_row0_min = float(np.min(non_row0))
    non_row0_mean = float(np.mean(non_row0))
    non_row0_median = float(np.median(non_row0))
    non_row0_max = float(np.max(non_row0))

    pdb_id = str(meta["pdb_id"]).strip().upper()
    mode_label = _format_mode_label(str(meta["mode"]))
    phase_label = _format_phase_label(str(meta["phase"]))
    dtype_label = _format_dtype_label(str(meta["dtype"]))
    pc1_var_pct = float(meta["pc1_explained_var_ratio"]) * 100.0
    pc1_asym = float(meta["pc1_asymmetry_ratio"])
    orbit_pct = float(meta["orbit_rel_rmse"]) * 100.0

    print(
        f"[{stem}] PDB={pdb_id} ({mode_label}) phase={phase_label} layer={int(meta['layer_idx'])} "
        f"M={int(meta['m_copies'])} L_u={int(meta['unit_len'])} N={int(meta['n_valid'])} "
        f"grid={int(meta['grid_size'])}x{int(meta['grid_size'])} ({int(meta['bins_per_unit'])} bins/unit) "
        f"dtype={dtype_label} recycles={int(meta['recycles'])}"
    )
    print(
        f"  PC1: explained_var={pc1_var_pct:.2f}% | asymmetry_ratio={pc1_asym:.4f} | "
        f"shared_vmax={pc1_vmax:.4f}"
    )
    print(
        f"  Cyclic block rel RMSE (%): row0_ref_max={row0_ref_max:.4f}% | "
        f"non_row0 min={non_row0_min:.3f}% mean={non_row0_mean:.3f}% "
        f"median={non_row0_median:.3f}% max={non_row0_max:.3f}% | "
        f"err_vmax={err_vmax:.2f}% | orbit_rel_rmse={orbit_pct:.3f}%"
    )


def draw(
    data: Mapping[str, Any] | Path | str,
    out_dir: Path,
    *,
    stem: str = DEFAULT_STEM,
) -> list[Path]:
    """Render the 3-panel empirical layer-symmetry heatmap figure (PNG + header-free PDF)."""
    loaded = load_heatmap_npz(Path(data)) if isinstance(data, (Path, str)) else dict(data)
    meta = loaded["meta"]
    flat_pc1 = loaded["flat_pc1"]
    permuted_pc1 = loaded["permuted_pc1"]
    cyclic_block_rel_rmse = loaded["cyclic_block_rel_rmse"]
    flat_pixel_boundaries = loaded["flat_pixel_boundaries"]

    m_copies = int(meta["m_copies"])
    bins_per_unit = int(meta["bins_per_unit"])
    grid_size = int(meta["grid_size"])
    layer_idx = int(meta["layer_idx"])

    pc1_vmax = compute_pc1_vmax(flat_pc1, permuted_pc1)
    err_vmax = compute_err_vmax(cyclic_block_rel_rmse)
    err_pct = cyclic_block_rel_rmse * 100.0

    _print_audited_summary(loaded, stem=stem, pc1_vmax=pc1_vmax, err_vmax=err_vmax)

    fs.apply()

    # Manual inch-exact square layout so aspect="equal" fills 100% of every panel
    # and both vertical colorbars align edge-to-edge with their panels.
    fig_w, fig_h = FIG_SIZE
    side = 2.98
    y0 = 0.80
    cbar_w = 0.17
    cbar_gap = 0.12

    x_a = 1.02
    x_b = 5.36
    x_cab = x_b + side + cbar_gap
    x_c = 10.42
    x_cc = x_c + side + cbar_gap

    fig = plt.figure(figsize=(fig_w, fig_h))
    subtitle = build_subtitle(meta)
    fs.header(fig, TITLE, subtitle)

    def _rect(x_in: float, y_in: float, w_in: float, h_in: float) -> list[float]:
        return [x_in / fig_w, y_in / fig_h, w_in / fig_w, h_in / fig_h]

    ax_a = fig.add_axes(_rect(x_a, y0, side, side))
    ax_b = fig.add_axes(_rect(x_b, y0, side, side))
    cax_ab = fig.add_axes(_rect(x_cab, y0, cbar_w, side))
    ax_c = fig.add_axes(_rect(x_c, y0, side, side))
    cax_c = fig.add_axes(_rect(x_cc, y0, cbar_w, side))

    title_kw = {"loc": "left", "fontsize": 13.0, "fontweight": "bold", "pad": 10.0}
    xlabel_kw = {"fontsize": 12.2, "labelpad": 6.0}
    ylabel_kw = {"fontsize": 12.2, "labelpad": 4.0}

    # ------------------------------------------------------------------
    # Panel (a): Flat entity order (Layer k)
    # ------------------------------------------------------------------
    ax_a.imshow(
        flat_pc1,
        cmap="RdBu_r",
        vmin=-pc1_vmax,
        vmax=pc1_vmax,
        origin="upper",
        interpolation="nearest",
        aspect="equal",
    )
    _style_heatmap_axes(ax_a)

    for boundary in flat_pixel_boundaries[1:-1]:
        pos = float(boundary) - 0.5
        ax_a.axhline(pos, color=fs.PALETTE["ink"], linestyle="--", linewidth=1.3, zorder=4)
        ax_a.axvline(pos, color=fs.PALETTE["ink"], linestyle="--", linewidth=1.3, zorder=4)

    run_centers = [
        0.5 * (float(flat_pixel_boundaries[i]) + float(flat_pixel_boundaries[i + 1])) - 0.5
        for i in range(len(flat_pixel_boundaries) - 1)
    ]
    run_labels = _build_flat_run_labels(
        list(meta["flat_run_entity_ids"]),
        [int(c) for c in meta["flat_run_chain_counts"]],
    )
    ax_a.set_xticks(run_centers)
    ax_a.set_xticklabels(run_labels)
    ax_a.set_yticks(run_centers)
    ax_a.set_yticklabels(run_labels)
    ax_a.set_xlabel("Flat chain order", **xlabel_kw)
    ax_a.set_ylabel("Flat chain order", **ylabel_kw)
    ax_a.set_title(f"(a) Flat entity order (Layer {layer_idx})", **title_kw)

    # ------------------------------------------------------------------
    # Panel (b): Permuted units U0..U_{M-1} (shared PC1 scale + Row U0)
    # ------------------------------------------------------------------
    im_b = ax_b.imshow(
        permuted_pc1,
        cmap="RdBu_r",
        vmin=-pc1_vmax,
        vmax=pc1_vmax,
        origin="upper",
        interpolation="nearest",
        aspect="equal",
    )
    _style_heatmap_axes(ax_b)

    for k in range(1, m_copies):
        pos = float(k * bins_per_unit) - 0.5
        ax_b.axhline(pos, color=fs.PALETTE["ink"], linestyle="-", linewidth=0.55, alpha=0.28, zorder=3)
        ax_b.axvline(pos, color=fs.PALETTE["ink"], linestyle="-", linewidth=0.55, alpha=0.28, zorder=3)

    _highlight_row0_frame(ax_b, width=float(grid_size), height=float(bins_per_unit), total_extent=float(grid_size), lw=2.1)

    unit_indices = _unit_tick_indices(m_copies)
    unit_centers = [(float(u) + 0.5) * float(bins_per_unit) - 0.5 for u in unit_indices]
    unit_xlabels = [f"U{u}" for u in unit_indices]
    unit_ylabels = ["Row U0" if u == 0 else f"U{u}" for u in unit_indices]
    ax_b.set_xticks(unit_centers)
    ax_b.set_xticklabels(unit_xlabels)
    ax_b.set_yticks(unit_centers)
    ax_b.set_yticklabels(unit_ylabels)
    for tick_lbl, u in zip(ax_b.get_yticklabels(), unit_indices, strict=True):
        if u == 0:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(fs.PALETTE["blue_main"])
    ax_b.set_xlabel("Permuted unit", **xlabel_kw)
    ax_b.set_ylabel("Permuted unit", **ylabel_kw)
    ax_b.set_title(f"(b) Permuted units U0\u2013U{m_copies - 1}", **title_kw)

    # Shared vertical diverging colorbar right beside Panel (b).
    cbar_ab = fig.colorbar(im_b, cax=cax_ab)
    cbar_ab.set_ticks(_symmetric_cbar_ticks(pc1_vmax))
    cbar_ab.ax.tick_params(labelsize=10.5, width=1.2, length=3.8, pad=3.0)
    cbar_ab.set_label("Pair PC1 activation (a.u.)", fontsize=11.6, labelpad=5.0)
    cbar_ab.outline.set_linewidth(1.1)
    cbar_ab.outline.set_edgecolor(fs.PALETTE["ink"])

    # ------------------------------------------------------------------
    # Panel (c): Cyclic block error vs. Row U0 (%)
    # ------------------------------------------------------------------
    im_c = ax_c.imshow(
        err_pct,
        cmap="Blues",
        vmin=0.0,
        vmax=err_vmax,
        origin="upper",
        interpolation="nearest",
        aspect="equal",
    )
    _style_heatmap_axes(ax_c)

    for k in range(1, m_copies):
        pos = float(k) - 0.5
        ax_c.axhline(pos, color="white", linestyle="-", linewidth=0.65, alpha=0.65, zorder=3)
        ax_c.axvline(pos, color="white", linestyle="-", linewidth=0.65, alpha=0.65, zorder=3)

    _highlight_row0_frame(ax_c, width=float(m_copies), height=1.0, total_extent=float(m_copies), lw=2.0)
    ax_c.text(
        (float(m_copies) - 1.0) * 0.5,
        0.0,
        "Row U0 reference (0.0%)",
        fontsize=9.4,
        fontweight="bold",
        color=fs.PALETTE["ink"],
        ha="center",
        va="center",
        zorder=7,
    )

    ax_c.set_xticks(unit_indices)
    ax_c.set_xticklabels(unit_xlabels)
    ax_c.set_yticks(unit_indices)
    ax_c.set_yticklabels(unit_ylabels)
    for tick_lbl, u in zip(ax_c.get_yticklabels(), unit_indices, strict=True):
        if u == 0:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(fs.PALETTE["blue_main"])
    ax_c.set_xlabel("Column unit", **xlabel_kw)
    ax_c.set_ylabel("Row unit", **ylabel_kw)
    ax_c.set_title("(c) Cyclic block error vs. Row U0", **title_kw)

    # Dedicated vertical sequential colorbar right beside Panel (c).
    cbar_c = fig.colorbar(im_c, cax=cax_c)
    cbar_c.locator = MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10])
    cbar_c.update_ticks()
    cbar_c.ax.tick_params(labelsize=10.5, width=1.2, length=3.8, pad=3.0)
    cbar_c.set_label("Relative RMSE (%)", fontsize=11.6, labelpad=5.0)
    cbar_c.outline.set_linewidth(1.1)
    cbar_c.outline.set_edgecolor(fs.PALETTE["ink"])

    return fs.save(fig, out_dir, stem)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help="Path to audited layer-symmetry heatmap `.npz` file.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for PNG and PDF.",
    )
    parser.add_argument(
        "--stem",
        type=str,
        default=DEFAULT_STEM,
        help=f"Output filename stem (default: {DEFAULT_STEM}).",
    )
    args = parser.parse_args(argv)

    data = load_heatmap_npz(args.data)
    draw(data, args.out_dir, stem=args.stem)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
