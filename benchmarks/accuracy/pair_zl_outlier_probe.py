"""Standard ML-quantization outlier diagnostic & LLM-baseline probe on AF3 persistent 2D pair tables.

Directly probes AlphaFold 3's two persistent O(N^2) pair tables — trunk pair state ``Z [N, N, 128]``
and diffusion pair logits ``L [24, 16, N, N]`` — with ZERO edits to ``src/``:

  - Part A (Standard Outlier Anatomy on real ``Z`` and ``L``):
      1. Trunk ``Z [N_valid, N_valid, 128]`` during a clean BF16 11-pass (528-block) trunk run at
         ``(p0, b0)``, ``(p0, b47)``, ``(p5, b47)``, and ``(p10, b47)``: SmoothQuant/LLM.int8()/KIVI
         channel vs. spatial statistics, within-channel spatial dynamic range, global ``|z| > 6.0``
         and ``6 sigma`` fractions, raw kurtosis ``E[((x-mu)/sigma)^4]``, final ``64 x 128`` 2D
         magnitude slice, cross-pass channel stability (``p0 -> p10``), and step-180 3D contact vs.
         distant ``|Z|`` comparison (``<= 12 A`` vs ``> 12 A``).
      2. Diffusion ``L [24, 16, N_valid, N_valid]`` at low-noise step 180 (``t_hat <= 2 A``):
         streaming 64-bin signed histograms and signed quantile tables for ``all``, ``contact_12A``,
         and ``distant_12A``, plus a direct LLM.int8()/KVQuant ``|L|`` outlier-detector audit against
         exact real softmax weights ``P = softmax(QK^T / sqrt(d) + L)`` across all 384 heads.

  - Part B (Direct Standard LLM Quantization Baselines on real ``Z`` and ``L``):
      1. Trunk ``Z`` (11 passes x 48 blocks = 528 blocks, strict 5x/blk = 2,640 sublayer hooks,
         identical pre-drawn ``msa_pass_permutations``): cumulative L2 drift vs ``clean_bf16`` and
         final distogram ``12 A`` contact Pearson ``dgram_r`` for ``mxfp8_plain``, ``mxfp8_per_channel``,
         ``mxfp8_hadamard``, ``mxfp8_sparse_abs_1pct``, ``mxfp8_sparse_abs_5pct``, ``int4_plain``,
         ``int4_per_channel``, ``int4_hadamard``, ``int4_sparse_abs_5pct``, and ``mxfp8_int4_ef``.
      2. Diffusion ``L`` (all 24 blocks x 16 heads = 384 heads at step 180, ``t_hat <= 2 A``): exact
         attention output MSE and row-peak logit MAE for ``mxfp4_plain``, ``int4_plain``,
         ``u2_max_plain``, ``mxfp4_sparse_abs_{1,5}pct``, ``u2_max_sparse_abs_{1,5}pct``,
         ``mxfp4_hadamard_32``, ``int4_hadamard_32``, and ``u2_max_3d_int4_{15,25}pct``.
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

    if not any(name in os.environ for name in VARIABLES):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections.abc import Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

_BENCH_RUN_DIR = str(Path(__file__).resolve().parents[1] / "run")
if _BENCH_RUN_DIR not in sys.path:
    sys.path.insert(0, _BENCH_RUN_DIR)

from official_model import load_batch as load_af3_batch  # noqa: E402
from official_model import padded_batch  # noqa: E402

from benchmarks.accuracy import gate51_mx_decdec_diff_probe as g51  # noqa: E402
from benchmarks.accuracy import gate52_split_mantissa_probe as g52  # noqa: E402
from benchmarks.accuracy import gate57_trunk_split_mantissa_probe as g57  # noqa: E402
from benchmarks.accuracy import gate58_common as g58  # noqa: E402
from benchmarks.accuracy import gate58_diffusion_probe as g58_diff  # noqa: E402
from benchmarks.accuracy import gate58_trunk_probe as g58t  # noqa: E402
from benchmarks.accuracy.attention_input_error import E4M3_MAX  # noqa: E402
from benchmarks.accuracy.gate49_blackwell_mx_probe import _bf16_ceil  # noqa: E402
from benchmarks.accuracy.pair_outlier_precision_probe import (  # noqa: E402
    _repo_clean_state,
    _round_e4m3,
    quant_mxfp4,
)
from src.kernels.primitives import full_float32_matmul  # noqa: E402
from src.models.af3 import OfficialAF3Config, PrecisionPolicy, load_official_params  # noqa: E402
from src.models.af3 import diffusion as af3_diffusion  # noqa: E402
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS, pairformer_block  # noqa: E402
from src.models.af3.features import batch_from_arrays  # noqa: E402
from src.models.af3.model import Model, msa_pass_permutations  # noqa: E402
from src.models.af3.trunk import TRUNK_PAIRFORMER_SCOPE, _layers  # noqa: E402
from src.models.af3.weights import ParamScope  # noqa: E402
from src.ops import attention as attention_ops  # noqa: E402
from src.runtime.memory import working_copy  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu  # noqa: E402

GIB = 1024**3
DEFAULT_TARGETS = "7NU0,R2,L1"
DEFAULT_SURFACE_TARGETS = "7NU0,L1"
DEFAULT_DRIFT_TARGETS = "7NU0,L1"
CONTACT_RADIUS_A = 12.0
HIST_NUM_BINS = 64
SPATIAL_SLICE_POINTS = 64
SURFACE_WINDOW = 64
MAX_QUANTILE_SAMPLES = 4_000_000
MAX_EXACT_SPARSE_ELEMS = 2_000_000
SPARSE_SAMPLE_TARGET = 524_288
Z_ROW_CHUNK = 512
HADAMARD_ROW_CHUNK = 512


@dataclass(frozen=True)
class TrunkBaselineArm:
    name: str
    kind: str  # "plain" | "per_channel" | "hadamard" | "sparse_abs" | "split_ef"
    hi_fmt: str  # "mxfp8_e4m3_1x32" | "int4_1x32"
    lo_fmt: str | None = None
    keep_frac: float = 0.0


TRUNK_BASELINE_ARMS: tuple[TrunkBaselineArm, ...] = (
    TrunkBaselineArm("mxfp8_plain", kind="plain", hi_fmt="mxfp8_e4m3_1x32"),
    TrunkBaselineArm("mxfp8_per_channel", kind="per_channel", hi_fmt="mxfp8_e4m3_1x32"),
    TrunkBaselineArm("mxfp8_hadamard", kind="hadamard", hi_fmt="mxfp8_e4m3_1x32"),
    TrunkBaselineArm("mxfp8_sparse_abs_1pct", kind="sparse_abs", hi_fmt="mxfp8_e4m3_1x32", keep_frac=0.01),
    TrunkBaselineArm("mxfp8_sparse_abs_5pct", kind="sparse_abs", hi_fmt="mxfp8_e4m3_1x32", keep_frac=0.05),
    TrunkBaselineArm("int4_plain", kind="plain", hi_fmt="int4_1x32"),
    TrunkBaselineArm("int4_per_channel", kind="per_channel", hi_fmt="int4_1x32"),
    TrunkBaselineArm("int4_hadamard", kind="hadamard", hi_fmt="int4_1x32"),
    TrunkBaselineArm("int4_sparse_abs_5pct", kind="sparse_abs", hi_fmt="int4_1x32", keep_frac=0.05),
    TrunkBaselineArm("mxfp8_int4_ef", kind="split_ef", hi_fmt="mxfp8_e4m3_1x32", lo_fmt="int4_1x32"),
)

DIFFUSION_BASELINE_NAMES: tuple[str, ...] = (
    "mxfp4_plain",
    "int4_plain",
    "u2_max_plain",
    "mxfp4_sparse_abs_1pct",
    "mxfp4_sparse_abs_5pct",
    "u2_max_sparse_abs_1pct",
    "u2_max_sparse_abs_5pct",
    "mxfp4_hadamard_32",
    "int4_hadamard_32",
    "u2_max_3d_int4_15pct",
    "u2_max_3d_int4_25pct",
)


# ------------------------------------------------------------------ Shared JSON, Target & Math Helpers


def atomic_write_json(path: Path, payload: dict) -> None:
    """Write strict JSON (no NaN/Infinity) atomically via sibling temp file + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def resolve_target(tid: str) -> dict[str, str]:
    """Look up an AF3 target spec from ``gate58_common.GATE58_AF3_TARGETS``."""
    if tid not in g58.GATE58_AF3_TARGETS:
        raise ValueError(f"unknown target {tid!r}; choices: {sorted(g58.GATE58_AF3_TARGETS)}")
    return g58.GATE58_AF3_TARGETS[tid]


def walsh_hadamard_matrix(
    n: int,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build exact orthonormal ``n x n`` Walsh-Hadamard matrix (``n`` a power of 2)."""
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"Walsh-Hadamard size must be a positive power of 2, got {n}")
    h = torch.ones((1, 1), dtype=torch.float64)
    while h.shape[0] < n:
        top = torch.cat([h, h], dim=1)
        bot = torch.cat([h, -h], dim=1)
        h = torch.cat([top, bot], dim=0)
    h = h / math.sqrt(float(n))
    return h.to(device=device, dtype=dtype).contiguous()


def assert_hadamard_orthonormal(h: torch.Tensor, *, atol: float = 1e-5) -> float:
    """Assert ``||H @ H.T - I||_inf <= atol`` in IEEE FP32 and return the max deviation."""
    if h.ndim != 2 or h.shape[0] != h.shape[1]:
        raise ValueError(f"expected square Hadamard matrix, got {tuple(h.shape)}")
    eye = torch.eye(h.shape[0], device=h.device, dtype=torch.float32)
    with full_float32_matmul():
        prod = h.float() @ h.float().T
    err = float((prod - eye).abs().max().item())
    if not math.isfinite(err) or err > atol:
        raise AssertionError(f"Hadamard matrix of order {h.shape[0]} failed orthogonality: max_err={err} > {atol}")
    return err


def _quantiles_from_sorted(sorted_vals: torch.Tensor, qs: Sequence[float]) -> list[float]:
    """Linearly interpolated quantiles from a 1D sorted tensor (no PyTorch 2^24 quantile cap)."""
    m = int(sorted_vals.numel())
    if m == 0:
        return [0.0 for _ in qs]
    if m == 1:
        v = float(sorted_vals[0].item())
        return [v for _ in qs]
    out: list[float] = []
    for q in qs:
        pos = max(0.0, min(1.0, float(q))) * (m - 1)
        lo = int(math.floor(pos))
        hi = min(m - 1, int(math.ceil(pos)))
        frac = pos - lo
        v_lo = float(sorted_vals[lo].item())
        v_hi = float(sorted_vals[hi].item())
        out.append(v_lo * (1.0 - frac) + v_hi * frac)
    return out


def _quantiles_from_sorted_2d(sorted_rows: torch.Tensor, q: float) -> torch.Tensor:
    """Linearly interpolated quantile along dim=-1 of a 2D sorted tensor ``[K, M]``."""
    m = int(sorted_rows.shape[-1])
    if m == 0:
        return torch.zeros((sorted_rows.shape[0],), device=sorted_rows.device, dtype=torch.float32)
    if m == 1:
        return sorted_rows[:, 0].float()
    pos = max(0.0, min(1.0, float(q))) * (m - 1)
    lo = int(math.floor(pos))
    hi = min(m - 1, int(math.ceil(pos)))
    frac = pos - lo
    return sorted_rows[:, lo].float() * (1.0 - frac) + sorted_rows[:, hi].float() * frac


def _average_ranks(vals: Sequence[float]) -> list[float]:
    """Assign average ranks (1-based) with exact tie handling for Spearman correlation."""
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and vals[order[j]] == vals[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            ranks[order[k]] = avg_r
        i = j
    return ranks


def spearman_corr(a: Sequence[float], b: Sequence[float]) -> float:
    """Tie-aware Spearman rank correlation between two equal-length sequences."""
    if len(a) != len(b):
        raise ValueError(f"spearman_corr length mismatch: {len(a)} vs {len(b)}")
    if len(a) < 2:
        return 1.0
    ra = torch.tensor(_average_ranks(a), dtype=torch.float64)
    rb = torch.tensor(_average_ranks(b), dtype=torch.float64)
    return float(g58.pearson_corr(ra, rb))


def compute_valid_centroid_dist(
    centroids: torch.Tensor,
    tok_valid: torch.Tensor,
    valid_2d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute pairwise 3D Euclidean centroid distances ``[N, N]`` and valid 3D mask ``[N, N]``."""
    c = centroids.float()
    if c.ndim == 3:
        if c.shape[0] != 1:
            raise ValueError(f"expected single-sample centroids [N, 3] or [1, N, 3], got {tuple(c.shape)}")
        c = c[0]
    if c.ndim != 2 or c.shape[1] != 3:
        raise ValueError(f"centroids must be [N, 3], got {tuple(centroids.shape)}")
    dist = torch.cdist(c, c)
    tv = tok_valid.to(device=dist.device, dtype=torch.bool)
    v2 = valid_2d.to(device=dist.device, dtype=torch.bool)
    valid_3d = tv[:, None] & tv[None, :] & v2
    return dist, valid_3d


def _valid_pair_3d_masks(
    centroids: torch.Tensor,
    tok_valid: torch.Tensor,
    valid_2d: torch.Tensor,
    *,
    radius_a: float = CONTACT_RADIUS_A,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(valid_3d, contact_mask, distant_mask)`` of shape ``[N, N]`` from 3D token centroids."""
    dist, valid_3d = compute_valid_centroid_dist(centroids, tok_valid, valid_2d)
    contact = valid_3d & (dist <= float(radius_a))
    distant = valid_3d & (dist > float(radius_a))
    return valid_3d, contact, distant


def _contiguous_window(center: int, width: int, n_total: int) -> list[int]:
    """Return a contiguous index window of exact length ``width`` centered at ``center`` in ``[0, n_total)``."""
    if n_total < width:
        raise ValueError(f"need at least {width} valid tokens for {width}-wide surface window, got {n_total}")
    start = max(0, min(n_total - width, center - width // 2))
    return list(range(start, start + width))


def _round_2d(tensor: torch.Tensor, decimals: int = 4) -> list[list[float]]:
    return [[round(float(v), decimals) for v in row] for row in tensor.detach().cpu().tolist()]


@torch.no_grad()
def extract_z_surfaces(
    z: torch.Tensor,
    centroids: torch.Tensor,
    tok_valid: torch.Tensor,
    valid_2d: torch.Tensor,
    *,
    radius_a: float = CONTACT_RADIUS_A,
    window: int = SURFACE_WINDOW,
    row_chunk: int = Z_ROW_CHUNK,
) -> dict[str, object]:
    """Extract SmoothQuant-Fig-4-style 64x128 magnitude surfaces from final Trunk ``Z [N, N, C]``.

    Returns four surfaces keyed as ``z_mid_local_64x128``, ``z_peak_local_64x128``, ``z_mid_mixed_64x128``,
    and ``z_ij_wide_64x64`` (matching ``extract_l_surfaces``'s 32 local + 32 global ``(i, j)`` token grid).
    """
    if z.ndim != 3 or z.shape[0] != z.shape[1]:
        raise ValueError(f"expected [N, N, C] trunk pair state Z, got {tuple(z.shape)}")
    device = z.device
    c = int(z.shape[2])
    dist, valid_3d = compute_valid_centroid_dist(
        centroids.to(device=device),
        tok_valid.to(device=device),
        valid_2d.to(device=device),
    )
    valid_idx = torch.nonzero(valid_3d.any(dim=1), as_tuple=False).reshape(-1)
    n_v = int(valid_idx.numel())
    if n_v < window:
        raise ValueError(f"extract_z_surfaces needs at least {window} valid tokens, got {n_v}")

    # 1. z_mid_local_64x128: contiguous 64-col window centered at row = N_valid // 2.
    mid_v = n_v // 2
    mid_row_idx = int(valid_idx[mid_v].item())
    mid_cols_v = _contiguous_window(mid_v, window, n_v)
    mid_cols_t = valid_idx[torch.tensor(mid_cols_v, device=device, dtype=torch.long)]
    mid_abs_z = z[mid_row_idx, mid_cols_t, :].abs().float()
    mid_dists = [float(x) for x in dist[mid_row_idx, mid_cols_t].float().cpu().tolist()]
    z_mid_local = {
        "abs_z": _round_2d(mid_abs_z, 4),
        "row_idx": mid_row_idx,
        "col_indices": [int(x) for x in mid_cols_t.cpu().tolist()],
        "col_dist_a": [round(d, 4) for d in mid_dists],
        "contact_12a_mask": [bool(d <= radius_a) for d in mid_dists],
    }

    # 2. z_peak_local_64x128: contiguous 64-col window centered on global |Z| peak (row_peak, col_peak).
    global_max = -1.0
    peak_r_v = 0
    peak_c_v = 0
    peak_ch = 0
    for r0 in range(0, n_v, row_chunk):
        r1 = min(n_v, r0 + row_chunk)
        r_ids = valid_idx[r0:r1]
        chunk_abs = z[r_ids][:, valid_idx].abs().float()  # [R, n_v, C]
        chunk_v3 = valid_3d[r_ids][:, valid_idx]
        pair_max, ch_idx = chunk_abs.max(dim=-1)  # [R, n_v]
        pair_max = pair_max.masked_fill(~chunk_v3, -1.0)
        flat_pos = int(pair_max.reshape(-1).argmax().item())
        local_r = flat_pos // n_v
        local_c = flat_pos % n_v
        cand_max = float(pair_max[local_r, local_c].item())
        if cand_max > global_max:
            global_max = cand_max
            peak_r_v = r0 + local_r
            peak_c_v = local_c
            peak_ch = int(ch_idx[local_r, local_c].item())

    peak_row_idx = int(valid_idx[peak_r_v].item())
    peak_col_idx = int(valid_idx[peak_c_v].item())
    peak_cols_v = _contiguous_window(peak_c_v, window, n_v)
    peak_cols_t = valid_idx[torch.tensor(peak_cols_v, device=device, dtype=torch.long)]
    peak_abs_z = z[peak_row_idx, peak_cols_t, :].abs().float()
    peak_dists = [float(x) for x in dist[peak_row_idx, peak_cols_t].float().cpu().tolist()]
    z_peak_local = {
        "abs_z": _round_2d(peak_abs_z, 4),
        "row_idx": peak_row_idx,
        "col_peak": peak_col_idx,
        "peak_channel": peak_ch,
        "col_indices": [int(x) for x in peak_cols_t.cpu().tolist()],
        "col_dist_a": [round(d, 4) for d in peak_dists],
        "contact_12a_mask": [bool(d <= radius_a) for d in peak_dists],
        "global_max": round(global_max, 5),
    }

    # 3. z_mid_mixed_64x128: on row = N_valid // 2, 32 closest (by dist_a) + 32 evenly strided distant (> 12 A).
    half = window // 2
    row_dists = dist[mid_row_idx, valid_idx].float()
    row_valid = valid_3d[mid_row_idx, valid_idx]
    row_dists_safe = row_dists.masked_fill(~row_valid, math.inf)
    order = torch.argsort(row_dists_safe, stable=True)
    close_v = [int(x) for x in order[:half].cpu().tolist()]
    close_set = set(close_v)

    distant_pool = [
        i
        for i in range(n_v)
        if (i not in close_set) and bool(row_valid[i].item()) and float(row_dists[i].item()) > float(radius_a)
    ]
    if len(distant_pool) >= half:
        pos = torch.linspace(0, len(distant_pool) - 1, half).round().long().tolist()
        far_v = [distant_pool[p] for p in pos]
    else:
        # Fallback if a tiny synthetic conformation has < 32 pairs beyond radius_a: take farthest remaining.
        rem = [int(x) for x in order[half:].cpu().tolist()]
        far_v = rem[-half:]

    mixed_cols_v = close_v + far_v
    mixed_cols_t = valid_idx[torch.tensor(mixed_cols_v, device=device, dtype=torch.long)]
    mixed_abs_z = z[mid_row_idx, mixed_cols_t, :].abs().float()
    mixed_dists = [float(x) for x in dist[mid_row_idx, mixed_cols_t].float().cpu().tolist()]
    mixed_contact_mask = [bool(d <= radius_a) for d in mixed_dists]
    z_mid_mixed = {
        "abs_z": _round_2d(mixed_abs_z, 4),
        "row_idx": mid_row_idx,
        "col_indices": [int(x) for x in mixed_cols_t.cpu().tolist()],
        "col_dist_a": [round(d, 4) for d in mixed_dists],
        "contact_12a_mask": mixed_contact_mask,
        "n_contacts_in_slice": sum(1 for flag in mixed_contact_mask if flag),
    }

    # 4. z_ij_wide_64x64: 64x64 (i, j) pair matrix on the exact 32 local + 32 global tokens as Diffusion L.
    local32_v = _contiguous_window(mid_v, half, n_v)
    local32_set = set(local32_v)
    global_pool = [i for i in range(n_v) if i not in local32_set]
    pos_g = torch.linspace(0, len(global_pool) - 1, half).round().long().tolist()
    global32_v = [global_pool[p] for p in pos_g]
    wide_v = local32_v + global32_v
    wide_t = valid_idx[torch.tensor(wide_v, device=device, dtype=torch.long)]
    z_wide_abs = z[wide_t][:, wide_t, :].abs().float()  # [64, 64, C]
    z_ij_max = z_wide_abs.amax(dim=-1)
    z_ij_rms = torch.sqrt((z_wide_abs * z_wide_abs).mean(dim=-1))
    z_ij_wide = {
        "max_abs_z": _round_2d(z_ij_max, 4),
        "rms_z": _round_2d(z_ij_rms, 4),
        "dist_a_64x64": _round_2d(dist[wide_t][:, wide_t].float(), 4),
        "token_indices": [int(x) for x in wide_t.cpu().tolist()],
    }

    return {
        "valid_tokens": n_v,
        "n_channels": c,
        "radius_a": float(radius_a),
        "z_mid_local_64x128": z_mid_local,
        "z_peak_local_64x128": z_peak_local,
        "z_mid_mixed_64x128": z_mid_mixed,
        "z_ij_wide_64x64": z_ij_wide,
    }


@torch.no_grad()
def extract_l_surfaces(
    raw_blocks: Sequence[torch.Tensor],
    qkv_per_block: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    centroids: torch.Tensor,
    tok_valid: torch.Tensor,
    seq_mask: torch.Tensor,
    *,
    radius_a: float = CONTACT_RADIUS_A,
    window: int = SURFACE_WINDOW,
) -> dict[str, object]:
    """Extract 64x64 signed Diffusion ``L`` surfaces (local & wide) for 3 representative head views.

    Deterministically selects:
      - ``head_max_spread``: ``(block, head)`` with largest ``p99 - p01`` on valid entries,
      - ``head_contact_contrast``: ``(block, head)`` with largest ``mean(L[contact_12A]) - mean(L[distant_12A])``,
      - ``head_mean``: arithmetic mean across all ``num_blocks x num_heads`` heads.
    """
    if not raw_blocks or len(raw_blocks) != len(qkv_per_block):
        raise ValueError(f"block count mismatch: {len(raw_blocks)} vs {len(qkv_per_block)}")
    device = raw_blocks[0].device
    num_blocks = len(raw_blocks)
    num_heads = int(raw_blocks[0].shape[0])
    n = int(seq_mask.shape[0])

    sm = seq_mask.to(device=device, dtype=torch.bool)
    v2 = sm[:, None] & sm[None, :]
    valid_seq_idx = torch.nonzero(sm, as_tuple=False).reshape(-1)
    dist, valid_3d = compute_valid_centroid_dist(
        centroids.to(device=device),
        tok_valid.to(device=device),
        v2,
    )
    contact_m = valid_3d & (dist <= float(radius_a))
    distant_m = valid_3d & (dist > float(radius_a))
    has_contact = bool(contact_m.any())
    has_distant = bool(distant_m.any())

    valid_idx = torch.nonzero(valid_3d.any(dim=1), as_tuple=False).reshape(-1)
    n_v = int(valid_idx.numel())
    if n_v < window:
        raise ValueError(f"extract_l_surfaces needs at least {window} valid tokens, got {n_v}")

    mid_v = n_v // 2
    local_v = _contiguous_window(mid_v, window, n_v)
    local_t = valid_idx[torch.tensor(local_v, device=device, dtype=torch.long)]

    half = window // 2
    local32_v = _contiguous_window(mid_v, half, n_v)
    local32_set = set(local32_v)
    global_pool = [i for i in range(n_v) if i not in local32_set]
    pos = torch.linspace(0, len(global_pool) - 1, half).round().long().tolist()
    global32_v = [global_pool[p] for p in pos]
    wide_v = local32_v + global32_v
    wide_t = valid_idx[torch.tensor(wide_v, device=device, dtype=torch.long)]

    local_token_indices = [int(x) for x in local_t.cpu().tolist()]
    wide_token_indices = [int(x) for x in wide_t.cpu().tolist()]
    local_dist_64 = _round_2d(dist[local_t][:, local_t].float(), 4)
    wide_dist_64 = _round_2d(dist[wide_t][:, wide_t].float(), 4)

    # Map wide_t into positions inside valid_seq_idx so exact full-row softmax slices cleanly.
    seq_pos = torch.full((n,), -1, device=device, dtype=torch.long)
    seq_pos[valid_seq_idx] = torch.arange(len(valid_seq_idx), device=device, dtype=torch.long)
    wide_in_seq = seq_pos[wide_t]
    if bool((wide_in_seq < 0).any()):
        raise RuntimeError("wide_64x64 token index fell outside valid seq_mask")

    def _wide_attn_weights(l_h: torch.Tensor, q_cur: torch.Tensor, k_cur: torch.Tensor, hidx: int) -> torch.Tensor:
        q_w = q_cur[wide_t, hidx, :].float()  # [64, D]
        k_all = k_cur[valid_seq_idx, hidx, :].float()  # [N_seq, D]
        l_w_all = l_h[wide_t][:, valid_seq_idx].float()  # [64, N_seq]
        with full_float32_matmul():
            logits_w = q_w @ k_all.T + l_w_all
        p_w_all = torch.softmax(logits_w, dim=-1)
        return p_w_all[:, wide_in_seq]

    best_spread_val = -math.inf
    best_spread_meta: dict[str, object] = {}
    best_spread_local_l: torch.Tensor | None = None
    best_spread_wide_l: torch.Tensor | None = None
    best_spread_wide_w: torch.Tensor | None = None

    best_contrast_val = -math.inf
    best_contrast_meta: dict[str, object] = {}
    best_contrast_local_l: torch.Tensor | None = None
    best_contrast_wide_l: torch.Tensor | None = None
    best_contrast_wide_w: torch.Tensor | None = None

    mean_local_l = torch.zeros((window, window), device=device, dtype=torch.float64)
    mean_wide_l = torch.zeros((window, window), device=device, dtype=torch.float64)
    mean_wide_w = torch.zeros((window, window), device=device, dtype=torch.float64)
    total_slices = num_blocks * num_heads

    for bidx, (blk, (q_s, k_t, _)) in enumerate(zip(raw_blocks, qkv_per_block, strict=True)):
        q_cur = q_s[0] if q_s.ndim == 4 else q_s
        k_cur = k_t[0] if k_t.ndim == 4 else k_t
        blk_f = blk.float()

        for hidx in range(num_heads):
            l_h = blk_f[hidx]
            vals = l_h[valid_3d]
            if vals.numel() > 4_000_000:
                stride = max(1, (int(vals.numel()) // 2_000_000) | 1)
                vals_s = torch.sort(vals[::stride]).values
            else:
                vals_s = torch.sort(vals).values
            p01, p99 = _quantiles_from_sorted(vals_s, (0.01, 0.99))
            spread = p99 - p01
            std = float(vals.std(unbiased=False).item())
            mean_c = float(l_h[contact_m].mean().item()) if has_contact else 0.0
            mean_d = float(l_h[distant_m].mean().item()) if has_distant else 0.0
            contrast = mean_c - mean_d

            loc_patch = l_h[local_t][:, local_t]
            wide_patch = l_h[wide_t][:, wide_t]
            wide_w = _wide_attn_weights(l_h, q_cur, k_cur, hidx)

            mean_local_l += loc_patch.double()
            mean_wide_l += wide_patch.double()
            mean_wide_w += wide_w.double()

            if spread > best_spread_val:
                best_spread_val = spread
                best_spread_meta = {
                    "block_idx": bidx,
                    "head_idx": hidx,
                    "spread_p99_minus_p01": round(spread, 5),
                    "p01": round(p01, 5),
                    "p99": round(p99, 5),
                    "std": round(std, 5),
                    "mean_contact_12A": round(mean_c, 5),
                    "mean_distant_12A": round(mean_d, 5),
                    "contact_minus_distant": round(contrast, 5),
                }
                best_spread_local_l = loc_patch.detach().clone()
                best_spread_wide_l = wide_patch.detach().clone()
                best_spread_wide_w = wide_w.detach().clone()

            if contrast > best_contrast_val:
                best_contrast_val = contrast
                best_contrast_meta = {
                    "block_idx": bidx,
                    "head_idx": hidx,
                    "spread_p99_minus_p01": round(spread, 5),
                    "p01": round(p01, 5),
                    "p99": round(p99, 5),
                    "std": round(std, 5),
                    "mean_contact_12A": round(mean_c, 5),
                    "mean_distant_12A": round(mean_d, 5),
                    "contact_minus_distant": round(contrast, 5),
                }
                best_contrast_local_l = loc_patch.detach().clone()
                best_contrast_wide_l = wide_patch.detach().clone()
                best_contrast_wide_w = wide_w.detach().clone()

        del blk_f

    assert best_spread_local_l is not None and best_spread_wide_l is not None and best_spread_wide_w is not None
    assert best_contrast_local_l is not None and best_contrast_wide_l is not None and best_contrast_wide_w is not None

    def _pack_head(
        meta: dict[str, object],
        loc_l: torch.Tensor,
        wide_l: torch.Tensor,
        wide_w: torch.Tensor,
        attn_def: str,
    ) -> dict[str, object]:
        return {
            **meta,
            "local_64x64": {
                "signed_l": _round_2d(loc_l, 4),
                "token_indices": local_token_indices,
                "dist_a_64x64": local_dist_64,
            },
            "wide_64x64": {
                "signed_l": _round_2d(wide_l, 4),
                "token_indices": wide_token_indices,
                "dist_a_64x64": wide_dist_64,
                "attn_w_64x64": _round_2d(wide_w, 6),
                "attn_w_definition": attn_def,
                "row_mass_captured_mean": round(float(wide_w.sum(dim=-1).mean().item()), 6),
                "local_count": half,
                "global_count": half,
            },
        }

    return {
        "num_blocks": num_blocks,
        "num_heads": num_heads,
        "num_slices": total_slices,
        "valid_tokens": n_v,
        "radius_a": float(radius_a),
        "head_max_spread": _pack_head(
            best_spread_meta,
            best_spread_local_l,
            best_spread_wide_l,
            best_spread_wide_w,
            "exact_full_row_softmax_sliced_to_64x64",
        ),
        "head_contact_contrast": _pack_head(
            best_contrast_meta,
            best_contrast_local_l,
            best_contrast_wide_l,
            best_contrast_wide_w,
            "exact_full_row_softmax_sliced_to_64x64",
        ),
        "head_mean": _pack_head(
            {"num_slices_averaged": total_slices},
            mean_local_l / float(total_slices),
            mean_wide_l / float(total_slices),
            mean_wide_w / float(total_slices),
            "mean_over_all_heads_exact_full_row_softmax_sliced_to_64x64",
        ),
    }


# ------------------------------------------------------------------ Part A.1: Trunk Z Outlier Anatomy


@torch.no_grad()
def compute_z_outlier_anatomy(
    z: torch.Tensor,
    valid_2d: torch.Tensor,
    *,
    include_spatial_slice: bool = False,
    row_chunk: int = Z_ROW_CHUNK,
    ch_chunk: int = 8,
) -> dict[str, object]:
    """Compute SmoothQuant / LLM.int8() / KIVI channel-vs-spatial and global outlier stats on ``Z [N, N, C]``."""
    if z.ndim != 3 or z.shape[0] != z.shape[1]:
        raise ValueError(f"expected [N, N, C] trunk pair state Z, got {tuple(z.shape)}")
    n, _, c = z.shape
    device = z.device
    v2 = valid_2d.to(device=device, dtype=torch.bool)
    n_pairs = int(v2.sum().item())
    n_entries = n_pairs * c
    if n_pairs == 0:
        raise ValueError("compute_z_outlier_anatomy received zero valid token pairs")

    # Streaming pass 1: exact per-channel amax/sum_sq, per-pair amax, global mean, and global |z| > 6.0.
    ch_amax = torch.zeros((c,), device=device, dtype=torch.float32)
    ch_sum_sq = torch.zeros((c,), device=device, dtype=torch.float64)
    pair_amax_parts: list[torch.Tensor] = []
    global_sum = torch.zeros((), device=device, dtype=torch.float64)
    gt_6_0_cnt = 0

    for r0 in range(0, n, row_chunk):
        r1 = min(n, r0 + row_chunk)
        vm = v2[r0:r1]
        if not bool(vm.any()):
            continue
        xv = z[r0:r1][vm].float()  # [M_chunk, C]
        axv = xv.abs()
        ch_amax = torch.maximum(ch_amax, axv.amax(dim=0))
        ch_sum_sq += (xv.double() * xv.double()).sum(dim=0)
        pair_amax_parts.append(axv.amax(dim=-1))
        global_sum += xv.sum(dtype=torch.float64)
        gt_6_0_cnt += int((axv > 6.0).sum().item())

    mean = float((global_sum / float(n_entries)).item())
    ch_rms_t = torch.sqrt((ch_sum_sq / float(n_pairs)).clamp_min(0.0)).float()

    # Streaming pass 2: exact central variance, 4th moment (raw kurtosis), |z - mean| > 6*std, and global |z| sample.
    m2_sum = torch.zeros((), device=device, dtype=torch.float64)
    m4_sum = torch.zeros((), device=device, dtype=torch.float64)
    abs_stride = max(1, (n_entries // MAX_QUANTILE_SAMPLES) | 1) if n_entries > MAX_QUANTILE_SAMPLES else 1
    abs_samples: list[torch.Tensor] = []
    for r0 in range(0, n, row_chunk):
        r1 = min(n, r0 + row_chunk)
        vm = v2[r0:r1]
        if not bool(vm.any()):
            continue
        xv = z[r0:r1][vm].float()
        diff = xv.double() - mean
        d2 = diff * diff
        m2_sum += d2.sum()
        m4_sum += (d2 * d2).sum()
        flat_abs = xv.abs().reshape(-1)
        abs_samples.append(flat_abs[::abs_stride].cpu())

    var = float((m2_sum / float(n_entries)).item())
    std = math.sqrt(max(var, 0.0))
    kurtosis_raw = float((m4_sum / float(n_entries)).item()) / (std**4) if std > 1e-12 else 0.0

    gt_6sigma_cnt = 0
    six_sigma = 6.0 * std
    if std > 1e-12:
        for r0 in range(0, n, row_chunk):
            r1 = min(n, r0 + row_chunk)
            vm = v2[r0:r1]
            if not bool(vm.any()):
                continue
            xv = z[r0:r1][vm].float()
            gt_6sigma_cnt += int(((xv - mean).abs() > six_sigma).sum().item())

    # Exact per-channel p50 and p99 (streamed in small channel chunks so peak VRAM stays tiny).
    pair_stride = max(1, n_pairs // 4_000_000) if n_pairs > 8_000_000 else 1
    ch_p50_t = torch.zeros((c,), device=device, dtype=torch.float32)
    ch_p99_t = torch.zeros((c,), device=device, dtype=torch.float32)
    for c0 in range(0, c, ch_chunk):
        c1 = min(c, c0 + ch_chunk)
        col_parts: list[torch.Tensor] = []
        for r0 in range(0, n, row_chunk):
            r1 = min(n, r0 + row_chunk)
            vm = v2[r0:r1]
            if not bool(vm.any()):
                continue
            sub = z[r0:r1, :, c0:c1][vm].abs().float()  # [M_chunk, cc]
            if pair_stride > 1:
                sub = sub[::pair_stride]
            col_parts.append(sub)
        cols = torch.cat(col_parts, dim=0).transpose(0, 1).contiguous()  # [cc, M]
        sorted_cols = torch.sort(cols, dim=-1).values
        ch_p50_t[c0:c1] = _quantiles_from_sorted_2d(sorted_cols, 0.50)
        ch_p99_t[c0:c1] = _quantiles_from_sorted_2d(sorted_cols, 0.99)
        del col_parts, cols, sorted_cols

    # Spatial pair_amax exact quantiles over all valid (i, j) pairs.
    pair_amax_all = torch.cat(pair_amax_parts, dim=0)
    if pair_amax_all.numel() > 8_000_000:
        pair_amax_sort = torch.sort(pair_amax_all[::pair_stride]).values
    else:
        pair_amax_sort = torch.sort(pair_amax_all).values
    pa_p50, pa_p90, pa_p99, pa_p999 = _quantiles_from_sorted(pair_amax_sort, (0.50, 0.90, 0.99, 0.999))
    pa_max = float(pair_amax_all.amax().item())
    del pair_amax_parts, pair_amax_all, pair_amax_sort

    # Global |Z| quantiles from deterministic strided sample (exact when <= 4M entries).
    abs_samp_sorted = torch.sort(torch.cat(abs_samples, dim=0)).values
    abs_p50, abs_p90, abs_p99, abs_p999 = _quantiles_from_sorted(abs_samp_sorted, (0.50, 0.90, 0.99, 0.999))
    abs_max = float(ch_amax.amax().item())
    del abs_samples, abs_samp_sorted

    ch_amax_list = [float(x) for x in ch_amax.cpu().tolist()]
    ch_p99_list = [float(x) for x in ch_p99_t.cpu().tolist()]
    ch_p50_list = [float(x) for x in ch_p50_t.cpu().tolist()]
    ch_rms_list = [float(x) for x in ch_rms_t.cpu().tolist()]

    ch_amax_max = max(ch_amax_list)
    ch_amax_med = statistics.median(ch_amax_list)
    ch_rms_max = max(ch_rms_list)
    ch_rms_med = statistics.median(ch_rms_list)
    within_ch_ratios = [am / max(p50, 1e-8) for am, p50 in zip(ch_amax_list, ch_p50_list, strict=True)]

    out: dict[str, object] = {
        "n_valid_pairs": n_pairs,
        "n_channels": c,
        "n_valid_entries": n_entries,
        "ch_amax": [round(x, 5) for x in ch_amax_list],
        "ch_p99": [round(x, 5) for x in ch_p99_list],
        "ch_p50": [round(x, 5) for x in ch_p50_list],
        "ch_rms": [round(x, 5) for x in ch_rms_list],
        "ch_amax_max": round(ch_amax_max, 5),
        "ch_amax_med": round(ch_amax_med, 5),
        "ch_amax_max_over_med": round(ch_amax_max / max(ch_amax_med, 1e-12), 4),
        "ch_rms_max_over_med": round(ch_rms_max / max(ch_rms_med, 1e-12), 4),
        "frac_ch_gt_6x_med": round(sum(1 for x in ch_amax_list if x > 6.0 * ch_amax_med) / c, 5),
        "frac_ch_gt_10x_med": round(sum(1 for x in ch_amax_list if x > 10.0 * ch_amax_med) / c, 5),
        "within_ch_max_over_p50_med": round(statistics.median(within_ch_ratios), 4),
        "within_ch_max_over_p50_max": round(max(within_ch_ratios), 4),
        "pair_amax_p50": round(pa_p50, 5),
        "pair_amax_p90": round(pa_p90, 5),
        "pair_amax_p99": round(pa_p99, 5),
        "pair_amax_p999": round(pa_p999, 5),
        "pair_amax_max": round(pa_max, 5),
        "pair_amax_max_over_med": round(pa_max / max(pa_p50, 1e-12), 4),
        "mean": round(mean, 6),
        "std": round(std, 6),
        "kurtosis_raw": round(kurtosis_raw, 4),
        "frac_abs_gt_6_0": round(gt_6_0_cnt / n_entries, 7),
        "frac_abs_gt_6sigma": round(gt_6sigma_cnt / n_entries, 7),
        "abs_p50": round(abs_p50, 5),
        "abs_p90": round(abs_p90, 5),
        "abs_p99": round(abs_p99, 5),
        "abs_p999": round(abs_p999, 5),
        "abs_max": round(abs_max, 5),
        "max_over_p99": round(abs_max / max(abs_p99, 1e-12), 4),
    }

    if include_spatial_slice:
        valid_rows = torch.nonzero(v2.any(dim=1), as_tuple=False).reshape(-1)
        row_idx = int(valid_rows[len(valid_rows) // 2].item())
        valid_cols = torch.nonzero(v2[row_idx], as_tuple=False).reshape(-1)
        pos = torch.linspace(0, len(valid_cols) - 1, SPATIAL_SLICE_POINTS, device=device).round().long()
        pos = pos.clamp(0, len(valid_cols) - 1)
        col_indices = valid_cols[pos]
        slice_vals = z[row_idx, col_indices, :].abs().float().cpu().tolist()
        out["spatial_slice_64x128"] = [[round(float(v), 4) for v in row] for row in slice_vals]
        out["spatial_slice_meta"] = {
            "row_token_idx": row_idx,
            "col_token_indices": [int(x) for x in col_indices.cpu().tolist()],
            "shape": [SPATIAL_SLICE_POINTS, c],
        }
    return out


@torch.no_grad()
def compute_z_contact_vs_distant(
    z: torch.Tensor,
    centroids: torch.Tensor,
    tok_valid: torch.Tensor,
    valid_2d: torch.Tensor,
    *,
    radius_a: float = CONTACT_RADIUS_A,
    row_chunk: int = Z_ROW_CHUNK,
) -> dict[str, object]:
    """Compare final trunk ``|Z|`` magnitudes on 3D contacts (``<= 12 A``) vs distant pairs (``> 12 A``)."""
    n, _, c = z.shape
    valid_3d, contact_m, distant_m = _valid_pair_3d_masks(centroids, tok_valid, valid_2d, radius_a=radius_a)
    n_total_pairs = int(valid_3d.sum().item())

    def _summarize_mask(mask_2d: torch.Tensor) -> dict[str, object]:
        n_pairs = int(mask_2d.sum().item())
        if n_pairs == 0:
            return {"pair_count": 0, "pair_frac": 0.0}
        n_entries = n_pairs * c
        stride = max(1, (n_entries // 2_000_000) | 1) if n_entries > 2_000_000 else 1
        abs_sum = 0.0
        sq_sum = 0.0
        abs_max = 0.0
        abs_parts: list[torch.Tensor] = []
        pa_parts: list[torch.Tensor] = []
        pl2_parts: list[torch.Tensor] = []

        for r0 in range(0, n, row_chunk):
            r1 = min(n, r0 + row_chunk)
            vm = mask_2d[r0:r1]
            if not bool(vm.any()):
                continue
            xv = z[r0:r1][vm].float()  # [M, C]
            axv = xv.abs()
            abs_sum += float(axv.sum(dtype=torch.float64).item())
            sq_sum += float((xv.double() * xv.double()).sum().item())
            abs_max = max(abs_max, float(axv.amax().item()))
            abs_parts.append(axv.reshape(-1)[::stride].cpu())
            pa_parts.append(axv.amax(dim=-1).cpu())
            pl2_parts.append(xv.pow(2).sum(dim=-1).sqrt().cpu())

        abs_sorted = torch.sort(torch.cat(abs_parts, dim=0)).values
        a_p50, a_p90, a_p99 = _quantiles_from_sorted(abs_sorted, (0.50, 0.90, 0.99))
        pa_all = torch.cat(pa_parts, dim=0)
        pa_sorted = torch.sort(pa_all).values
        pa_p50, pa_p99 = _quantiles_from_sorted(pa_sorted, (0.50, 0.99))
        pl2_all = torch.cat(pl2_parts, dim=0)
        pl2_sorted = torch.sort(pl2_all).values
        l2_p50, l2_p99 = _quantiles_from_sorted(pl2_sorted, (0.50, 0.99))

        return {
            "pair_count": n_pairs,
            "pair_frac": round(n_pairs / max(1, n_total_pairs), 5),
            "abs_z_mean": round(abs_sum / n_entries, 5),
            "abs_z_rms": round(math.sqrt(sq_sum / n_entries), 5),
            "abs_z_p50": round(a_p50, 5),
            "abs_z_p90": round(a_p90, 5),
            "abs_z_p99": round(a_p99, 5),
            "abs_z_max": round(abs_max, 5),
            "pair_amax_mean": round(float(pa_all.mean().item()), 5),
            "pair_amax_p50": round(pa_p50, 5),
            "pair_amax_p99": round(pa_p99, 5),
            "pair_amax_max": round(float(pa_all.amax().item()), 5),
            "pair_l2_mean": round(float(pl2_all.mean().item()), 5),
            "pair_l2_p50": round(l2_p50, 5),
            "pair_l2_p99": round(l2_p99, 5),
        }

    c_stat = _summarize_mask(contact_m)
    d_stat = _summarize_mask(distant_m)
    ratios: dict[str, float | None] = {}
    if c_stat["pair_count"] and d_stat["pair_count"]:
        ratios = {
            "contact_over_distant_abs_mean": round(
                float(c_stat["abs_z_mean"]) / max(float(d_stat["abs_z_mean"]), 1e-12), 4
            ),
            "contact_over_distant_rms": round(
                float(c_stat["abs_z_rms"]) / max(float(d_stat["abs_z_rms"]), 1e-12), 4
            ),
            "contact_over_distant_pair_l2_mean": round(
                float(c_stat["pair_l2_mean"]) / max(float(d_stat["pair_l2_mean"]), 1e-12), 4
            ),
        }
    return {
        "radius_a": float(radius_a),
        "total_valid_3d_pairs": n_total_pairs,
        "contact_12A": c_stat,
        "distant_12A": d_stat,
        "ratios": ratios,
    }


# ------------------------------------------------------------------ Part A.2: Diffusion L Anatomy & |L| Audit


@torch.no_grad()
def compute_l_signed_distribution(
    raw_blocks: Sequence[torch.Tensor],
    centroids: torch.Tensor,
    tok_valid: torch.Tensor,
    valid_2d: torch.Tensor,
    *,
    radius_a: float = CONTACT_RADIUS_A,
    num_bins: int = HIST_NUM_BINS,
) -> dict[str, object]:
    """Stream signed quantiles, moments, raw kurtosis, and 64-bin histograms over all Diffusion ``L`` blocks."""
    if not raw_blocks:
        raise ValueError("raw_blocks must be non-empty")
    device = raw_blocks[0].device
    num_blocks = len(raw_blocks)
    num_heads = int(raw_blocks[0].shape[0])
    valid_3d, contact_m, distant_m = _valid_pair_3d_masks(
        centroids.to(device=device),
        tok_valid.to(device=device),
        valid_2d.to(device=device),
        radius_a=radius_a,
    )
    cat_masks = {
        "all": valid_3d,
        "contact_12A": contact_m,
        "distant_12A": distant_m,
    }
    cat_pair_counts = {k: int(m.sum().item()) for k, m in cat_masks.items()}
    cat_total_entries = {k: cnt * num_blocks * num_heads for k, cnt in cat_pair_counts.items()}
    cat_strides = {
        k: (max(1, (tot // 2_000_000) | 1) if tot > 2_000_000 else 1)
        for k, tot in cat_total_entries.items()
    }

    # Pass 1: exact count, sum, min, max, and strided samples for quantiles.
    sums = {k: 0.0 for k in cat_masks}
    mins = {k: math.inf for k in cat_masks}
    maxs = {k: -math.inf for k in cat_masks}
    samples: dict[str, list[torch.Tensor]] = {k: [] for k in cat_masks}

    for blk in raw_blocks:
        blk_f = blk.float()
        for k, m2d in cat_masks.items():
            if cat_pair_counts[k] == 0:
                continue
            vals = blk_f[:, m2d]  # [H, M]
            sums[k] += float(vals.sum(dtype=torch.float64).item())
            mins[k] = min(mins[k], float(vals.amin().item()))
            maxs[k] = max(maxs[k], float(vals.amax().item()))
            flat = vals.reshape(-1)
            samples[k].append(flat[:: cat_strides[k]].cpu())
        del blk_f

    means = {
        k: (sums[k] / cat_total_entries[k] if cat_total_entries[k] > 0 else 0.0)
        for k in cat_masks
    }

    # Quantiles per category from deterministic strided samples.
    q_grid = (0.0001, 0.01, 0.05, 0.10, 0.50, 0.90, 0.95, 0.99, 0.9999)
    q_names = ("p0001", "p01", "p05", "p10", "p50", "p90", "p95", "p99", "p9999")
    cat_quants: dict[str, dict[str, float]] = {}
    for k in cat_masks:
        if not samples[k]:
            cat_quants[k] = {qn: 0.0 for qn in q_names}
            continue
        s_all = torch.sort(torch.cat(samples[k], dim=0)).values
        qvals = _quantiles_from_sorted(s_all, q_grid)
        cat_quants[k] = dict(zip(q_names, qvals, strict=True))
        del s_all
    del samples

    non_empty_cats = [k for k in cat_masks if cat_total_entries[k] > 0]
    min_bin = float(math.floor(min(cat_quants[k]["p0001"] for k in non_empty_cats)))
    max_bin = float(math.ceil(max(cat_quants[k]["p9999"] for k in non_empty_cats)))
    if max_bin <= min_bin:
        max_bin = min_bin + 1.0
    bin_width = (max_bin - min_bin) / float(num_bins)
    bin_edges = [round(min_bin + i * bin_width, 6) for i in range(num_bins + 1)]

    # Pass 2: exact central moments (std, kurtosis_raw) + per-head streaming 64-bin histograms.
    # Looping per head keeps each torch.histc call <= N_valid^2 (<= 3.5M << 2^24 FP32 exact integer limit).
    m2_sums = {k: 0.0 for k in cat_masks}
    m4_sums = {k: 0.0 for k in cat_masks}
    hist_counts = {k: torch.zeros((num_bins,), dtype=torch.float64) for k in cat_masks}

    for blk in raw_blocks:
        blk_f = blk.float()
        for k, m2d in cat_masks.items():
            if cat_pair_counts[k] == 0:
                continue
            for h in range(num_heads):
                vals = blk_f[h][m2d].reshape(-1)
                diff = vals.double() - means[k]
                d2 = diff * diff
                m2_sums[k] += float(d2.sum().item())
                m4_sums[k] += float((d2 * d2).sum().item())
                hc = torch.histc(vals, bins=num_bins, min=min_bin, max=max_bin).cpu().double()
                hist_counts[k] += hc
        del blk_f

    quantiles_out: dict[str, dict[str, float | int]] = {}
    hist_densities: dict[str, list[float]] = {}
    hist_in_range: dict[str, float] = {}
    hist_in_range_counts: dict[str, int] = {}
    for k in cat_masks:
        tot = cat_total_entries[k]
        if tot == 0:
            quantiles_out[k] = {"count": 0}
            hist_densities[k] = [0.0] * num_bins
            hist_in_range[k] = 0.0
            hist_in_range_counts[k] = 0
            continue
        std = math.sqrt(max(m2_sums[k] / tot, 0.0))
        kurt_raw = (m4_sums[k] / tot) / (std**4) if std > 1e-12 else 0.0
        q_rec = cat_quants[k]
        quantiles_out[k] = {
            "count": tot,
            "pair_frac": round(cat_pair_counts[k] / max(1, cat_pair_counts["all"]), 5),
            "min": round(mins[k], 5),
            "p01": round(q_rec["p01"], 5),
            "p05": round(q_rec["p05"], 5),
            "p10": round(q_rec["p10"], 5),
            "p50": round(q_rec["p50"], 5),
            "p90": round(q_rec["p90"], 5),
            "p95": round(q_rec["p95"], 5),
            "p99": round(q_rec["p99"], 5),
            "max": round(maxs[k], 5),
            "mean": round(means[k], 5),
            "std": round(std, 5),
            "kurtosis_raw": round(kurt_raw, 4),
        }
        in_range = float(hist_counts[k].sum().item())
        hist_in_range_counts[k] = int(round(in_range))
        hist_in_range[k] = round(in_range / tot, 6)
        if in_range > 0.0:
            dens = (hist_counts[k] / (in_range * bin_width)).tolist()
            hist_densities[k] = [round(float(x), 6) for x in dens]
        else:
            hist_densities[k] = [0.0] * num_bins

    return {
        "num_blocks": num_blocks,
        "num_heads": num_heads,
        "radius_a": float(radius_a),
        "signed_quantiles": quantiles_out,
        "histogram": {
            "num_bins": num_bins,
            "min_bin": min_bin,
            "max_bin": max_bin,
            "bin_width": round(bin_width, 6),
            "bin_edges": bin_edges,
            "hist_all": hist_densities["all"],
            "hist_contact_12A": hist_densities["contact_12A"],
            "hist_distant_12A": hist_densities["distant_12A"],
            "frac_in_range": hist_in_range,
            "count_in_range": hist_in_range_counts,
        },
    }


@torch.no_grad()
def audit_l_abs_outlier_detector(
    raw_blocks: Sequence[torch.Tensor],
    qkv_per_block: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    centroids: torch.Tensor,
    tok_valid: torch.Tensor,
    seq_mask: torch.Tensor,
    *,
    radius_a: float = CONTACT_RADIUS_A,
    top_k_pcts: tuple[float, ...] = (0.01, 0.05),
) -> dict[str, object]:
    """Direct LLM.int8()/KVQuant ``|L|`` outlier-detector audit against exact softmax weights ``P``."""
    if len(raw_blocks) != len(qkv_per_block):
        raise ValueError(f"block count mismatch: {len(raw_blocks)} vs {len(qkv_per_block)}")
    device = raw_blocks[0].device
    sm = seq_mask.to(device=device, dtype=torch.bool)
    v2 = sm[:, None] & sm[None, :]
    valid_seq_idx = torch.nonzero(sm, as_tuple=False).reshape(-1)
    n_seq_valid = int(valid_seq_idx.numel())

    valid_3d, contact_m, distant_m = _valid_pair_3d_masks(
        centroids.to(device=device),
        tok_valid.to(device=device),
        v2,
        radius_a=radius_a,
    )
    # Restrict 3D masks to the [N_seq_valid, N_seq_valid] valid-token submatrix where exact softmax runs.
    v3_sub = valid_3d[valid_seq_idx][:, valid_seq_idx]
    contact_sub = contact_m[valid_seq_idx][:, valid_seq_idx]
    distant_sub = distant_m[valid_seq_idx][:, valid_seq_idx]
    v3_flat = v3_sub.reshape(-1)
    contact_v = contact_sub.reshape(-1)[v3_flat]
    distant_v = distant_sub.reshape(-1)[v3_flat]
    n_valid_pairs = int(v3_flat.sum().item())
    if n_valid_pairs == 0:
        raise ValueError("audit_l_abs_outlier_detector received zero valid 3D token pairs")

    def _new_acc() -> dict[str, float]:
        return {
            "count": 0.0,
            "neg_count": 0.0,
            "distant_count": 0.0,
            "softmax_mass": 0.0,
            "signed_l_sum": 0.0,
            "abs_l_sum": 0.0,
        }

    pct_keys = {pct: f"top_{int(round(pct * 100))}pct_abs_L" for pct in top_k_pcts}
    accs: dict[str, dict[str, float]] = {k: _new_acc() for k in pct_keys.values()}
    accs["top_1pct_positive_L"] = _new_acc()
    accs["contact_12A"] = _new_acc()
    accs["distant_12A"] = _new_acc()

    total_softmax_mass = 0.0
    total_valid_entries = 0
    num_heads = int(raw_blocks[0].shape[0])
    num_blocks = len(raw_blocks)

    def _add_selection(acc: dict[str, float], l_sel: torch.Tensor, p_sel: torch.Tensor, dist_sel: torch.Tensor) -> None:
        cnt = int(l_sel.numel())
        if cnt == 0:
            return
        acc["count"] += float(cnt)
        acc["neg_count"] += float((l_sel < 0.0).sum().item())
        acc["distant_count"] += float(dist_sel.sum().item())
        acc["softmax_mass"] += float(p_sel.sum(dtype=torch.float64).item())
        acc["signed_l_sum"] += float(l_sel.sum(dtype=torch.float64).item())
        acc["abs_l_sum"] += float(l_sel.abs().sum(dtype=torch.float64).item())

    k_1pct = max(1, min(n_valid_pairs, int(round(0.01 * n_valid_pairs))))
    k_by_pct = {pct: max(1, min(n_valid_pairs, int(round(pct * n_valid_pairs)))) for pct in top_k_pcts}

    for blk, (q_s, k_t, _) in zip(raw_blocks, qkv_per_block, strict=True):
        q_cur = q_s[0] if q_s.ndim == 4 else q_s
        k_cur = k_t[0] if k_t.ndim == 4 else k_t
        q_v = q_cur[valid_seq_idx].float()  # [N_v, H, D]
        k_v = k_cur[valid_seq_idx].float()  # [N_v, H, D]
        l_blk = blk.float()  # [H, N, N]

        for h in range(num_heads):
            l_h = l_blk[h][valid_seq_idx][:, valid_seq_idx]  # [N_v, N_v]
            with full_float32_matmul():
                logits_h = q_v[:, h, :] @ k_v[:, h, :].T + l_h
            p_h = torch.softmax(logits_h, dim=-1)

            l_v = l_h.reshape(-1)[v3_flat]
            p_v = p_h.reshape(-1)[v3_flat]
            total_softmax_mass += float(p_v.sum(dtype=torch.float64).item())
            total_valid_entries += n_valid_pairs

            abs_l = l_v.abs()
            for pct, key in pct_keys.items():
                idx = torch.topk(abs_l, k=k_by_pct[pct], largest=True, sorted=False).indices
                _add_selection(accs[key], l_v[idx], p_v[idx], distant_v[idx])

            # Top 1% largest positive L (L > 0 peaks)
            pos_idx_all = torch.nonzero(l_v > 0.0, as_tuple=False).reshape(-1)
            n_pos = int(pos_idx_all.numel())
            if n_pos > 0:
                k_pos = min(k_1pct, n_pos)
                pos_top_local = torch.topk(l_v[pos_idx_all], k=k_pos, largest=True, sorted=False).indices
                pos_idx = pos_idx_all[pos_top_local]
                _add_selection(accs["top_1pct_positive_L"], l_v[pos_idx], p_v[pos_idx], distant_v[pos_idx])

            # 3D contact vs distant groups
            _add_selection(accs["contact_12A"], l_v[contact_v], p_v[contact_v], distant_v[contact_v])
            _add_selection(accs["distant_12A"], l_v[distant_v], p_v[distant_v], distant_v[distant_v])

        del q_v, k_v, l_blk

    def _finalize(acc: dict[str, float]) -> dict[str, float]:
        cnt = acc["count"]
        if cnt <= 0.0:
            return {
                "elem_frac": 0.0,
                "frac_negative": 0.0,
                "frac_distant_gt12A": 0.0,
                "mean_softmax_weight": 0.0,
                "share_of_total_softmax_mass": 0.0,
                "mean_signed_L": 0.0,
                "mean_abs_L": 0.0,
            }
        return {
            "elem_frac": round(cnt / max(1, total_valid_entries), 6),
            "frac_negative": round(acc["neg_count"] / cnt, 6),
            "frac_distant_gt12A": round(acc["distant_count"] / cnt, 6),
            "mean_softmax_weight": round(acc["softmax_mass"] / cnt, 8),
            "share_of_total_softmax_mass": round(acc["softmax_mass"] / max(total_softmax_mass, 1e-30), 6),
            "mean_signed_L": round(acc["signed_l_sum"] / cnt, 5),
            "mean_abs_L": round(acc["abs_l_sum"] / cnt, 5),
        }

    return {
        "num_blocks": num_blocks,
        "num_heads": num_heads,
        "num_slices": num_blocks * num_heads,
        "n_valid_tokens": n_seq_valid,
        "n_valid_pairs_per_head": n_valid_pairs,
        "total_softmax_mass": round(total_softmax_mass, 4),
        "radius_a": float(radius_a),
        "groups": {name: _finalize(acc) for name, acc in accs.items()},
    }


# ------------------------------------------------------------------ Part B.1: Trunk Z LLM Baselines


@torch.no_grad()
def quant_per_channel_z(
    z: torch.Tensor,
    *,
    hi_fmt: str,
    valid_2d: torch.Tensor,
    row_chunk: int = Z_ROW_CHUNK,
) -> tuple[torch.Tensor, float]:
    """KIVI / SmoothQuant upper-bound per-channel (``c = 0..C-1``) absmax scaling on ``Z [N, N, C]``."""
    if hi_fmt not in ("mxfp8_e4m3_1x32", "int4_1x32"):
        raise ValueError(f"unsupported per-channel format {hi_fmt!r}")
    n, _, c = z.shape
    device = z.device
    v2 = valid_2d.to(device=device, dtype=torch.bool)

    ch_amax = torch.zeros((c,), device=device, dtype=torch.float32)
    for r0 in range(0, n, row_chunk):
        r1 = min(n, r0 + row_chunk)
        vm = v2[r0:r1]
        if bool(vm.any()):
            ch_amax = torch.maximum(ch_amax, z[r0:r1][vm].abs().float().amax(dim=0))

    nz = ch_amax > 0.0
    qmax = E4M3_MAX if hi_fmt == "mxfp8_e4m3_1x32" else 7.0
    scale = torch.where(nz, ch_amax / qmax, torch.ones_like(ch_amax)).clamp_min(1e-30)

    z_out = torch.empty_like(z)
    ref_sq = torch.zeros((), device=device, dtype=torch.float64)
    err_sq = torch.zeros((), device=device, dtype=torch.float64)

    for r0 in range(0, n, row_chunk):
        r1 = min(n, r0 + row_chunk)
        vc = v2[r0:r1, :, None]
        xf = z[r0:r1].float()
        if hi_fmt == "mxfp8_e4m3_1x32":
            dec = _round_e4m3(xf / scale) * scale
        else:
            dec = torch.clamp(torch.round(xf / scale), -7.0, 7.0) * scale
        dec = torch.where(nz[None, None, :], dec, torch.zeros_like(dec))
        qh = torch.where(vc, dec, xf)
        z_out[r0:r1] = qh.to(z.dtype)

        xv = torch.where(vc, xf, torch.zeros_like(xf))
        ev = torch.where(vc, xf - qh, torch.zeros_like(xf))
        ref_sq += (xv * xv).sum(dtype=torch.float64)
        err_sq += (ev * ev).sum(dtype=torch.float64)

    denom = math.sqrt(max(float(ref_sq.item()), 1e-30))
    return z_out, math.sqrt(float(err_sq.item())) / denom


@torch.no_grad()
def quant_hadamard_z(
    z: torch.Tensor,
    *,
    hi_fmt: str | None,
    valid_2d: torch.Tensor,
    h_mat: torch.Tensor | None = None,
    row_chunk: int = HADAMARD_ROW_CHUNK,
) -> tuple[torch.Tensor, float]:
    """QuaRot / SpinQuant-style orthonormal Walsh-Hadamard rotation along ``C`` before ``1x32`` quant.

    When ``hi_fmt is None``, performs an unquantized forward + inverse transform (lossless sanity check).
    """
    n, _, c = z.shape
    device = z.device
    v2 = valid_2d.to(device=device, dtype=torch.bool)
    h = walsh_hadamard_matrix(c, device=device, dtype=torch.float32) if h_mat is None else h_mat.to(device=device, dtype=torch.float32)
    h_t = h.T.contiguous()

    z_out = torch.empty_like(z)
    ref_sq = torch.zeros((), device=device, dtype=torch.float64)
    err_sq = torch.zeros((), device=device, dtype=torch.float64)

    for r0 in range(0, n, row_chunk):
        r1 = min(n, r0 + row_chunk)
        vc = v2[r0:r1, :, None]
        xf = z[r0:r1].float()
        clean = torch.where(vc, xf, torch.zeros_like(xf))
        with full_float32_matmul():
            z_rot = clean @ h
        if hi_fmt is not None:
            z_rot_q = g57._quant_tensor(z_rot, hi_fmt, vc)
        else:
            z_rot_q = z_rot
        with full_float32_matmul():
            z_hat = z_rot_q @ h_t
        qh = torch.where(vc, z_hat, xf)
        z_out[r0:r1] = qh.to(z.dtype)

        xv = torch.where(vc, xf, torch.zeros_like(xf))
        ev = torch.where(vc, xf - qh, torch.zeros_like(xf))
        ref_sq += (xv * xv).sum(dtype=torch.float64)
        err_sq += (ev * ev).sum(dtype=torch.float64)

    denom = math.sqrt(max(float(ref_sq.item()), 1e-30))
    return z_out, math.sqrt(float(err_sq.item())) / denom


@torch.no_grad()
def quant_sparse_abs_z(
    z: torch.Tensor,
    *,
    hi_fmt: str,
    keep_frac: float,
    valid_2d: torch.Tensor,
    row_chunk: int = Z_ROW_CHUNK,
) -> tuple[torch.Tensor, float, float]:
    """LLM.int8() / KVQuant-style sparse outlier preservation (exact BF16 on top ``keep_frac`` ``|Z|``).

    Outliers are excluded from ``1x32`` group scales of the remaining entries (strongest LLM.int8() baseline).
    Returns ``(z_out, rel_l2, actual_kept_frac)``.
    """
    n, _, c = z.shape
    device = z.device
    v2 = valid_2d.to(device=device, dtype=torch.bool)
    n_pairs = int(v2.sum().item())
    n_entries = n_pairs * c
    if n_entries == 0:
        return z.clone(), 0.0, 0.0

    z_out = torch.empty_like(z)
    ref_sq = torch.zeros((), device=device, dtype=torch.float64)
    err_sq = torch.zeros((), device=device, dtype=torch.float64)
    kept_cnt = 0

    if n_entries <= MAX_EXACT_SPARSE_ELEMS:
        # Exact top-k selection on small tensors / unit tests (guarantees exact count and preservation).
        valid_vals = z[v2].float()  # [n_pairs, c]
        k = max(1, min(n_entries, int(round(float(keep_frac) * n_entries))))
        top_idx = torch.topk(valid_vals.abs().reshape(-1), k=k, largest=True, sorted=False).indices
        keep_flat = torch.zeros((n_entries,), device=device, dtype=torch.bool)
        keep_flat[top_idx] = True
        keep_3d = torch.zeros((n, n, c), device=device, dtype=torch.bool)
        keep_3d[v2] = keep_flat.view(n_pairs, c)

        for r0 in range(0, n, row_chunk):
            r1 = min(n, r0 + row_chunk)
            vc = v2[r0:r1, :, None]
            kc = keep_3d[r0:r1] & vc
            q_valid = vc & (~kc)
            xf = z[r0:r1].float()
            q_non = g57._quant_tensor(xf, hi_fmt, q_valid)
            bf16_orig = z[r0:r1].to(torch.bfloat16)
            out_c = torch.where(kc, bf16_orig.to(z.dtype), q_non.to(z.dtype))
            z_out[r0:r1] = out_c
            kept_cnt += int(kc.sum().item())

            xv = torch.where(vc, xf, torch.zeros_like(xf))
            ev = torch.where(vc, xf - out_c.float(), torch.zeros_like(xf))
            ref_sq += (xv * xv).sum(dtype=torch.float64)
            err_sq += (ev * ev).sum(dtype=torch.float64)

        denom = math.sqrt(max(float(ref_sq.item()), 1e-30))
        return z_out, math.sqrt(float(err_sq.item())) / denom, kept_cnt / n_entries

    # Large-tensor fast GPU threshold: sample 64 evenly spaced valid rows across all valid columns & channels.
    valid_rows = torch.nonzero(v2.any(dim=1), as_tuple=False).reshape(-1)
    valid_cols = torch.nonzero(v2.any(dim=0), as_tuple=False).reshape(-1)
    n_s_rows = min(len(valid_rows), 64)
    r_pos = torch.linspace(0, len(valid_rows) - 1, n_s_rows, device=device).round().long()
    r_idx = valid_rows[r_pos]
    sub = z[r_idx][:, valid_cols]  # [n_s_rows, N_v, C]
    sub_v = v2[r_idx][:, valid_cols]
    sub_flat = sub[sub_v].reshape(-1)
    stride = max(1, (int(sub_flat.numel()) // SPARSE_SAMPLE_TARGET) | 1)
    samp = sub_flat[::stride].abs().float()
    k_s = max(1, min(int(samp.numel()), int(round(float(keep_frac) * int(samp.numel())))))
    thresh = float(torch.kthvalue(samp, int(samp.numel()) - k_s + 1).values.item())
    del sub, sub_v, sub_flat, samp

    for r0 in range(0, n, row_chunk):
        r1 = min(n, r0 + row_chunk)
        vc = v2[r0:r1, :, None]
        xf = z[r0:r1].float()
        kc = ((xf.abs() >= thresh) if thresh > 0.0 else (xf.abs() > 0.0)) & vc
        q_valid = vc & (~kc)
        q_non = g57._quant_tensor(xf, hi_fmt, q_valid)
        bf16_orig = z[r0:r1].to(torch.bfloat16)
        out_c = torch.where(kc, bf16_orig.to(z.dtype), q_non.to(z.dtype))
        z_out[r0:r1] = out_c
        kept_cnt += int(kc.sum().item())

        xv = torch.where(vc, xf, torch.zeros_like(xf))
        ev = torch.where(vc, xf - out_c.float(), torch.zeros_like(xf))
        ref_sq += (xv * xv).sum(dtype=torch.float64)
        err_sq += (ev * ev).sum(dtype=torch.float64)

    denom = math.sqrt(max(float(ref_sq.item()), 1e-30))
    return z_out, math.sqrt(float(err_sq.item())) / denom, kept_cnt / n_entries


# ------------------------------------------------------------------ Part B.2: Diffusion L LLM Baselines


@torch.no_grad()
def quant_u2_max_masked_1x32(
    bias: torch.Tensor,
    valid_mask_3d: torch.Tensor,
) -> torch.Tensor:
    """2-bit peak-anchored ``u2_max (1x32)`` over an arbitrary ``[H, N, M]`` valid mask.

    Matches ``gate52_split_mantissa_probe.quant_u_max_anchored_1x32(..., bits=2)`` bit-for-bit when
    ``valid_mask_3d`` broadcasts a 1D ``valid_k`` mask, while allowing outlier elements to be excluded
    from group ``hi``/``lo`` statistics and preserved untouched.
    """
    if bias.ndim != 3:
        raise ValueError(f"bias must be [H, N, M], got {tuple(bias.shape)}")
    orig_dtype = bias.dtype
    h, n, m = bias.shape
    group = 32
    qmax = 3.0
    pad = (-m) % group

    bf = bias.to(torch.bfloat16).to(torch.float32)
    vm = valid_mask_3d.to(device=bias.device, dtype=torch.bool).expand(h, n, m)
    if pad:
        bf = F.pad(bf, (0, pad), value=0.0)
        vm_p = F.pad(vm, (0, pad), value=False)
    else:
        vm_p = vm
    ng = bf.shape[-1] // group
    g = bf.view(h, n, ng, group)
    vm_g = vm_p.view(h, n, ng, group)

    has_valid = vm_g.any(dim=-1, keepdim=True)
    hi = g.masked_fill(~vm_g, -math.inf).amax(dim=-1, keepdim=True)
    lo = g.masked_fill(~vm_g, math.inf).amin(dim=-1, keepdim=True)
    hi = torch.where(has_valid, hi, torch.zeros_like(hi))
    lo = torch.where(has_valid, lo, torch.zeros_like(lo))

    step = _bf16_ceil(((hi - lo) / qmax).clamp_min(1e-30))
    for _ in range(4):
        short = (hi - qmax * step) > lo
        if not bool(short.any()):
            break
        step = torch.where(short, _bf16_ceil(step * (1.0 + 2.0**-8)), step)

    g_safe = torch.where(vm_g, g, hi)
    codes = torch.clamp(torch.round((hi - g_safe) / step), 0.0, qmax)
    rec = (hi - codes * step).view(h, n, ng * group)
    if pad:
        rec = rec[..., :m]
    out = torch.where(vm, rec, bias.to(torch.float32))
    return out.to(orig_dtype)


@torch.no_grad()
def _select_per_head_top_abs_mask(
    blk_bf16: torch.Tensor,
    valid_2d: torch.Tensor,
    keep_frac: float,
) -> tuple[torch.Tensor, float]:
    """Build exact ``[H, N, N]`` boolean mask selecting top ``keep_frac`` largest ``|L|`` per head."""
    h, n, m = blk_bf16.shape
    v2 = valid_2d.to(device=blk_bf16.device, dtype=torch.bool)
    n_valid = int(v2.sum().item())
    keep_3d = torch.zeros((h, n, m), device=blk_bf16.device, dtype=torch.bool)
    if n_valid == 0 or keep_frac <= 0.0:
        return keep_3d, 0.0
    k = max(1, min(n_valid, int(round(float(keep_frac) * n_valid))))
    for head in range(h):
        vals = blk_bf16[head][v2].abs().float()
        top_idx = torch.topk(vals, k=k, largest=True, sorted=False).indices
        hm = torch.zeros((n_valid,), device=blk_bf16.device, dtype=torch.bool)
        hm[top_idx] = True
        keep_3d[head][v2] = hm
    return keep_3d, float(k) / float(n_valid)


@torch.no_grad()
def quant_sparse_abs_l_block(
    blk_bf16: torch.Tensor,
    valid_2d: torch.Tensor,
    *,
    base_fmt: str,
    keep_frac: float,
) -> tuple[torch.Tensor, float]:
    """LLM.int8() / KVQuant baseline on one ``[H, N, N]`` Diffusion block: exact BF16 on top ``|L|``."""
    v2 = valid_2d.to(device=blk_bf16.device, dtype=torch.bool)
    keep_3d, actual_frac = _select_per_head_top_abs_mask(blk_bf16, v2, keep_frac)
    q_valid = v2[None] & (~keep_3d)
    if base_fmt == "mxfp4_1x32":
        q_blk = quant_mxfp4(blk_bf16.float(), group_size=32, valid=q_valid).to(torch.bfloat16)
    elif base_fmt == "u2_max_1x32":
        q_blk = quant_u2_max_masked_1x32(blk_bf16, q_valid).to(torch.bfloat16)
    else:
        raise ValueError(f"unsupported sparse-abs L base_fmt {base_fmt!r}")
    out = torch.where(keep_3d, blk_bf16, q_blk)
    return out, actual_frac


@torch.no_grad()
def quant_hadamard_32_l_block(
    blk_bf16: torch.Tensor,
    valid_2d: torch.Tensor,
    *,
    base_fmt: str | None,
    h32: torch.Tensor | None = None,
) -> torch.Tensor:
    """QuaRot-style orthonormal ``32 x 32`` Walsh-Hadamard rotation along each ``1x32`` key group.

    When ``base_fmt is None``, runs an unquantized forward + inverse rotation (lossless sanity check).
    """
    if blk_bf16.ndim != 3:
        raise ValueError(f"expected [H, N, M] block logits, got {tuple(blk_bf16.shape)}")
    device = blk_bf16.device
    h, n, m = blk_bf16.shape
    group = 32
    pad = (-m) % group

    hm = walsh_hadamard_matrix(group, device=device, dtype=torch.float32) if h32 is None else h32.to(device=device, dtype=torch.float32)
    hm_t = hm.T.contiguous()

    xf = blk_bf16.float()
    v2 = valid_2d.to(device=device, dtype=torch.bool)
    vm = v2[None].expand(h, n, m)
    if pad:
        xf_p = F.pad(xf, (0, pad), value=0.0)
        vm_p = F.pad(vm, (0, pad), value=False)
    else:
        xf_p = xf
        vm_p = vm

    grp = xf_p.unflatten(-1, (-1, group))
    mask_g = vm_p.unflatten(-1, (-1, group))
    clean = torch.where(mask_g, grp, torch.zeros_like(grp))

    with full_float32_matmul():
        rot = clean @ hm
    if base_fmt == "mxfp4_1x32":
        rot_q = quant_mxfp4(rot.flatten(-2), group_size=group, valid=None).unflatten(-1, (-1, group))
    elif base_fmt == "int4_1x32":
        rot_q = g52.quant_int_sym_any(rot.flatten(-2), 4, group_size=group, valid=None).unflatten(-1, (-1, group))
    elif base_fmt is None:
        rot_q = rot
    else:
        raise ValueError(f"unsupported Hadamard-32 base_fmt {base_fmt!r}")
    with full_float32_matmul():
        dec = rot_q @ hm_t

    out_g = torch.where(mask_g, dec, grp)
    out = out_g.flatten(-2)
    if pad:
        out = out[..., :m]
    return out.to(blk_bf16.dtype)


@torch.no_grad()
def evaluate_diffusion_l_baselines(
    *,
    raw_blocks: Sequence[torch.Tensor],
    qkv_per_block: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    centroids: torch.Tensor,
    tok_valid: torch.Tensor,
    seq_mask: torch.Tensor,
    backend: str,
    seed: int = 1,
) -> dict[str, object]:
    """Evaluate all 11 Diffusion ``L`` baselines block-by-block at step 180 (``t_hat <= 2 A``)."""
    device = raw_blocks[0].device
    n = int(seq_mask.shape[0])
    sm = seq_mask.to(device=device, dtype=torch.bool)
    sm_f = sm.to(torch.float32)
    v2 = sm[:, None] & sm[None, :]
    vt_grid = g51.valid_tile_grid(v2, g58.DEFAULT_TILE_SIZE)
    n_valid_tiles = int(vt_grid.sum().item())

    c_dev = centroids.to(device=device)
    tv_dev = tok_valid.to(device=device)
    d_min = g58.tile_min_3d_dist_grid(c_dev, tv_dev, tile_size=g58.DEFAULT_TILE_SIZE)
    h32 = walsh_hadamard_matrix(32, device=device, dtype=torch.float32)
    assert_hadamard_orthonormal(h32)

    # Precompute pure 3D geometry tile masks at 15% and 25% (shared across blocks since 3D coords are fixed at step 180).
    tmask_15 = g58.select_diffusion_tiles_for_curve(
        "geom_3d",
        valid_tiles=vt_grid,
        dist_tile_min=d_min,
        res_tile_score=torch.ones_like(d_min),
        mag_tile_score=torch.ones_like(d_min),
        target_frac=0.15,
        seed=seed,
    )
    tmask_25 = g58.select_diffusion_tiles_for_curve(
        "geom_3d",
        valid_tiles=vt_grid,
        dist_tile_min=d_min,
        res_tile_score=torch.ones_like(d_min),
        mag_tile_score=torch.ones_like(d_min),
        target_frac=0.25,
        seed=seed,
    )
    af_15 = float((tmask_15 & vt_grid).sum().item()) / max(1, n_valid_tiles)
    af_25 = float((tmask_25 & vt_grid).sum().item()) / max(1, n_valid_tiles)
    m2d_15 = g51.expand_tile_mask(tmask_15, n, v2, g58.DEFAULT_TILE_SIZE)
    m2d_25 = g51.expand_tile_mask(tmask_25, n, v2, g58.DEFAULT_TILE_SIZE)

    acc: dict[str, dict[str, list[float]]] = {
        name: {"mse": [], "rel_mse": [], "peak_mae": [], "logit_rel_l2": [], "keep_frac": []}
        for name in DIFFUSION_BASELINE_NAMES
    }

    for blk, (q_s, k_t, v_t) in zip(raw_blocks, qkv_per_block, strict=True):
        ref_b = blk.to(torch.bfloat16)
        ref_out = attention_ops.flash_self_attention(q_s, k_t, v_t, sm_f, ref_b, backend, mask_mode="additive")
        ref_sq = float(ref_out[sm].float().pow(2).sum().item())
        ref_l_norm = math.sqrt(max(float(ref_b.float()[:, v2].pow(2).sum(dtype=torch.float64).item()), 1e-30))

        u2_b, u2_rest, _, _ = g58.quant_block_split_with_res_scales(
            ref_b, v2, base_fmt="u2_max_1x32", res_fmt="int4_1x32", tile_size=g58.DEFAULT_TILE_SIZE
        )
        assert u2_rest is not None
        mx4_b, _, _, _ = g58.quant_block_split_with_res_scales(ref_b, v2, base_fmt="mxfp4_1x32", res_fmt="none")
        i4_b, _, _, _ = g58.quant_block_split_with_res_scales(ref_b, v2, base_fmt="int4_1x32", res_fmt="none")

        mx4_s1, af_mx1 = quant_sparse_abs_l_block(ref_b, v2, base_fmt="mxfp4_1x32", keep_frac=0.01)
        mx4_s5, af_mx5 = quant_sparse_abs_l_block(ref_b, v2, base_fmt="mxfp4_1x32", keep_frac=0.05)
        u2_s1, af_u21 = quant_sparse_abs_l_block(ref_b, v2, base_fmt="u2_max_1x32", keep_frac=0.01)
        u2_s5, af_u25 = quant_sparse_abs_l_block(ref_b, v2, base_fmt="u2_max_1x32", keep_frac=0.05)
        mx4_h32 = quant_hadamard_32_l_block(ref_b, v2, base_fmt="mxfp4_1x32", h32=h32)
        i4_h32 = quant_hadamard_32_l_block(ref_b, v2, base_fmt="int4_1x32", h32=h32)
        u2_3d_15 = torch.where(m2d_15[None], u2_rest, u2_b)
        u2_3d_25 = torch.where(m2d_25[None], u2_rest, u2_b)

        candidates: tuple[tuple[str, torch.Tensor, float], ...] = (
            ("mxfp4_plain", mx4_b, 0.0),
            ("int4_plain", i4_b, 0.0),
            ("u2_max_plain", u2_b, 0.0),
            ("mxfp4_sparse_abs_1pct", mx4_s1, af_mx1),
            ("mxfp4_sparse_abs_5pct", mx4_s5, af_mx5),
            ("u2_max_sparse_abs_1pct", u2_s1, af_u21),
            ("u2_max_sparse_abs_5pct", u2_s5, af_u25),
            ("mxfp4_hadamard_32", mx4_h32, 0.0),
            ("int4_hadamard_32", i4_h32, 0.0),
            ("u2_max_3d_int4_15pct", u2_3d_15, af_15),
            ("u2_max_3d_int4_25pct", u2_3d_25, af_25),
        )
        for name, cand_b, kfrac in candidates:
            mse, rel_mse, peak_mae = g58_diff._eval_attn_and_peak_err(
                q_s, k_t, v_t, sm_f, ref_out, ref_sq, ref_b, cand_b, sm, v2, backend
            )
            diff_l_sq = float((cand_b.float() - ref_b.float())[:, v2].pow(2).sum(dtype=torch.float64).item())
            l_rel = math.sqrt(diff_l_sq) / ref_l_norm
            rec = acc[name]
            rec["mse"].append(mse)
            rec["rel_mse"].append(rel_mse)
            rec["peak_mae"].append(peak_mae)
            rec["logit_rel_l2"].append(l_rel)
            rec["keep_frac"].append(kfrac)

        del ref_b, ref_out, u2_b, u2_rest, mx4_b, i4_b, mx4_s1, mx4_s5, u2_s1, u2_s5, mx4_h32, i4_h32, u2_3d_15, u2_3d_25

    summary_out: dict[str, dict[str, object]] = {}
    for name in DIFFUSION_BASELINE_NAMES:
        rec = acc[name]
        summary_out[name] = {
            "mean_attn_mse": round(statistics.mean(rec["mse"]), 8),
            "median_block_attn_mse": round(statistics.median(rec["mse"]), 8),
            "mean_attn_rel_mse": round(statistics.mean(rec["rel_mse"]), 8),
            "mean_peak_logit_mae": round(statistics.mean(rec["peak_mae"]), 5),
            "mean_logit_rel_l2": round(statistics.mean(rec["logit_rel_l2"]), 5),
            "mean_keep_frac": round(statistics.mean(rec["keep_frac"]), 5),
            "per_block_attn_mse": [round(x, 8) for x in rec["mse"]],
        }
    return {
        "num_blocks": len(raw_blocks),
        "num_heads": int(raw_blocks[0].shape[0]),
        "n_valid_tiles": n_valid_tiles,
        "baselines": summary_out,
    }


# ------------------------------------------------------------------ Full-Model Trunk & Diffusion Runners


@torch.no_grad()
def _run_clean_trunk_with_z_anatomy(
    model: Model,
    base_ops,
    fast_pol: FastPolicy,
    batch: dict,
    msa_perms: list[torch.Tensor],
    valid_2d: torch.Tensor,
    seq_mask: torch.Tensor,
    *,
    collect_drift_refs: bool,
    sample_row_idx: torch.Tensor,
) -> dict[str, object]:
    """Run clean BF16 11-pass trunk capturing Part A.1 ``Z`` outlier snapshots + optional drift refs."""
    n_passes = len(msa_perms)
    n_v = int(seq_mask.sum().item())
    v2 = valid_2d.to(dtype=torch.bool)
    s_idx_dev = sample_row_idx.to(device=seq_mask.device)

    pass_counter = {"idx": 0}
    z_snapshots: dict[str, dict[str, object]] = {}
    ref_block_rows: dict[tuple[int, int], torch.Tensor] = {}
    ref_pass_pairs: dict[int, torch.Tensor] = {}
    final_dgram12: list[torch.Tensor | None] = [None]

    def traced_pairformer_stack(p_params, pair, single, pair_mask, s_mask, *, scope=TRUNK_PAIRFORMER_SCOPE, num_layers=None):
        if scope != TRUNK_PAIRFORMER_SCOPE:
            return base_ops.pairformer_stack(
                p_params, pair, single, pair_mask, s_mask, scope=scope, num_layers=num_layers
            )
        pidx = pass_counter["idx"]
        pass_counter["idx"] += 1

        blocks = [
            pairformer_block(ParamScope(p_params, scope, layer_idx), single=True)
            for layer_idx in _layers(p_params, scope, num_layers)
        ]
        n_blks = len(blocks)
        last_blk = n_blks - 1
        snap_points = {
            (0, 0): "p0_b0",
            (0, last_blk): f"p0_b{last_blk}",
            (n_passes // 2, last_blk): f"p{n_passes // 2}_b{last_blk}",
            (n_passes - 1, last_blk): f"p{n_passes - 1}_b{last_blk}",
        }

        z_cur = working_copy(pair, fast_pol.dtype, inplace=True)
        single_w = working_copy(single, fast_pol.single_track_dtype, inplace=False)

        for blk_idx, w_blk in enumerate(blocks):
            z_cur = g58t._run_pairformer_subops(w_blk, z_cur, pair_mask, fast_pol, lambda z_in, _s: z_in)

            snap_key = snap_points.get((pidx, blk_idx))
            if snap_key is not None:
                is_final = (pidx == n_passes - 1) and (blk_idx == last_blk)
                anat = compute_z_outlier_anatomy(z_cur, v2, include_spatial_slice=is_final)
                anat["pass"] = pidx
                anat["block"] = blk_idx
                z_snapshots[snap_key] = anat

            if collect_drift_refs and (blk_idx == 0 or blk_idx % 8 == 7 or blk_idx == last_blk):
                ref_block_rows[(pidx, blk_idx)] = (
                    z_cur[s_idx_dev, :n_v].detach().to(device="cpu", dtype=torch.bfloat16)
                )

            pair_logits = gpu._single_pair_logits(w_blk, z_cur, fast_pol, AF3_TRUNK_CONVENTIONS)
            single_w = gpu.single_attention(
                w_blk.single_attention, single_w, s_mask, pair_logits, fast_pol, AF3_TRUNK_CONVENTIONS
            )
            del pair_logits
            single_w = gpu.transition(w_blk.single_transition, single_w, fast_pol, AF3_TRUNK_CONVENTIONS)

        return z_cur, single_w

    def on_pass(pidx: int, embeddings: dict[str, torch.Tensor]) -> None:
        if not collect_drift_refs:
            return
        pair_full = embeddings["pair"]
        ref_pass_pairs[pidx] = pair_full[:n_v, :n_v].detach().to(device="cpu", dtype=torch.bfloat16)
        if pidx == n_passes - 1:
            p12 = g58.compute_distogram_contact_probs(
                model.distogram_scope, pair_full, seq_mask, threshold=CONTACT_RADIUS_A, band_rows=g58.Z_ROW_CHUNK
            )
            final_dgram12[0] = p12[:n_v, :n_v].detach().cpu()
            del p12

    device = seq_mask.device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    model.trunk_ops = dataclasses.replace(base_ops, pairformer_stack=traced_pairformer_stack)
    try:
        emb = model.run_trunk(batch, num_recycles=n_passes - 1, msa_permutations=msa_perms, on_pass=on_pass)
    finally:
        model.trunk_ops = base_ops
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = round(time.perf_counter() - t0, 2)
    peak_alloc = round(torch.cuda.max_memory_allocated(device) / GIB, 3) if device.type == "cuda" else 0.0
    peak_res = round(torch.cuda.max_memory_reserved(device) / GIB, 3) if device.type == "cuda" else 0.0

    # Cross-pass channel stability between (pass 0, last_blk) and (final_pass, last_blk).
    p0_key = next((k for k in z_snapshots if k.startswith("p0_b") and k != "p0_b0"), None)
    pfin_key = f"p{n_passes - 1}_b47"
    if pfin_key not in z_snapshots:
        pfin_key = sorted(z_snapshots.keys())[-1]
    cross_pass_stability: dict[str, object] = {}
    if p0_key is not None and pfin_key in z_snapshots:
        ch0 = z_snapshots[p0_key]["ch_amax"]
        ch10 = z_snapshots[pfin_key]["ch_amax"]
        assert isinstance(ch0, list) and isinstance(ch10, list)
        cross_pass_stability = {
            "from_snapshot": p0_key,
            "to_snapshot": pfin_key,
            "spearman_rho_p0_p10": round(spearman_corr(ch0, ch10), 5),
            "pearson_r_p0_p10": round(
                g58.pearson_corr(torch.tensor(ch0, dtype=torch.float64), torch.tensor(ch10, dtype=torch.float64)), 5
            ),
        }

    return {
        "wall_s": wall_s,
        "peak_allocated_gib": peak_alloc,
        "peak_reserved_gib": peak_res,
        "snapshots": z_snapshots,
        "cross_pass_channel_stability": cross_pass_stability,
        "_embeddings": emb,
        "_ref_block_rows": ref_block_rows,
        "_ref_pass_pairs": ref_pass_pairs,
        "_ref_final_dgram12": final_dgram12[0],
    }


@torch.no_grad()
def _capture_step180_snapshot(
    model: Model,
    batch: dict,
    embeddings: dict[str, torch.Tensor],
    static: af3_diffusion.DiffusionStatic,
    gathers,
    rng_after_trunk: torch.Tensor,
    seq_mask: torch.Tensor,
    *,
    num_steps: int = 200,
) -> dict[str, object]:
    """Run 1-sample clean BF16 Diffusion capturing real step-180 (``t_hat <= 2 A``) denoiser snapshot."""
    rep_steps = g58_diff.pick_representative_window_steps(num_steps)
    le2_meta = rep_steps["le2"]
    target_step = int(le2_meta["step"])
    device = seq_mask.device

    orig_static = af3_diffusion.diffusion_static
    orig_head = af3_diffusion.diffusion_head
    orig_sa = af3_diffusion.self_attention

    state: dict[str, object] = {
        "step_idx": 0,
        "capturing": False,
        "blk_idx": 0,
        "prev_centroids": None,
        "tok_valid": None,
    }
    snap: dict[str, object] = {}

    def _wrapped_static(*args, **kwargs):
        return static

    def _wrapped_head(p, positions_noisy, noise_level, b, emb, *args, **kwargs):
        sidx = int(state["step_idx"])
        state["step_idx"] = sidx + 1
        is_target = sidx == target_step
        state["capturing"] = is_target
        state["blk_idx"] = 0
        if is_target:
            if state["prev_centroids"] is not None and state["tok_valid"] is not None:
                c = state["prev_centroids"]
                tv = state["tok_valid"]
            else:
                c, tv = g51.token_centroids_3d(positions_noisy, b["pred_dense_atom_mask"], seq_mask)
            snap["step"] = sidx
            snap["t_hat"] = float(noise_level.item()) if isinstance(noise_level, torch.Tensor) else float(noise_level)
            snap["centroids_cpu"] = c.detach().cpu()  # type: ignore[union-attr]
            snap["tok_valid_cpu"] = tv.detach().cpu()  # type: ignore[union-attr]
            snap["blocks"] = {}
        denoised = orig_head(p, positions_noisy, noise_level, b, emb, *args, **kwargs)
        c_den, tv_den = g51.token_centroids_3d(denoised, b["pred_dense_atom_mask"], seq_mask)
        state["prev_centroids"] = c_den.detach()
        state["tok_valid"] = tv_den
        state["capturing"] = False
        return denoised

    def _wrapped_sa(p, x, mask, pair_logits=None, *, num_head=16, key_dim=None, single_cond=None, name="", **kwargs):
        if bool(state["capturing"]) and name == "transformer" and single_cond is not None:
            bidx = int(state["blk_idx"])
            state["blk_idx"] = bidx + 1
            snap["blocks"][bidx] = {  # type: ignore[index]
                "scope": p,
                "act_cpu": x.detach().cpu(),
                "single_cond_cpu": single_cond.detach().cpu(),
                "num_head": int(num_head),
                "name": name,
            }
        return orig_sa(
            p, x, mask, pair_logits, num_head=num_head, key_dim=key_dim, single_cond=single_cond, name=name, **kwargs
        )

    g_cap = torch.Generator(device=device)
    g_cap.set_state(rng_after_trunk)
    af3_diffusion.diffusion_static = _wrapped_static
    af3_diffusion.diffusion_head = _wrapped_head
    af3_diffusion.self_attention = _wrapped_sa
    try:
        model.sample_diffusion(
            batch,
            dict(embeddings),
            num_steps=num_steps,
            num_samples=1,
            generator=g_cap,
            gathers=gathers,
            cache_pair_logits=True,
            cache_pair_cond=True,
            cache_static=True,
        )
    finally:
        af3_diffusion.diffusion_static = orig_static
        af3_diffusion.diffusion_head = orig_head
        af3_diffusion.self_attention = orig_sa

    if "blocks" not in snap or len(snap["blocks"]) != 24:  # type: ignore[arg-type]
        raise RuntimeError(f"step-{target_step} snapshot captured {len(snap.get('blocks', {}))}/24 Diffusion blocks")
    return snap


@torch.no_grad()
def _run_trunk_baseline_arm(
    model: Model,
    base_ops,
    fast_pol: FastPolicy,
    batch: dict,
    msa_perms: list[torch.Tensor],
    valid_2d: torch.Tensor,
    seq_mask: torch.Tensor,
    *,
    arm: TrunkBaselineArm,
    sample_row_idx: torch.Tensor,
    ref_block_rows: dict[tuple[int, int], torch.Tensor],
    ref_pass_pairs: dict[int, torch.Tensor],
    ref_final_dgram12: torch.Tensor | None,
    h128: torch.Tensor,
) -> dict[str, object]:
    """Run one 11-pass (528-block, 2,640-sublayer) Trunk ``Z`` LLM quantization baseline vs clean BF16."""
    n_passes = len(msa_perms)
    n_v = int(seq_mask.sum().item())
    v2 = valid_2d.to(dtype=torch.bool)
    s_idx_dev = sample_row_idx.to(device=seq_mask.device)

    pass_counter = {"idx": 0}
    sublayer_hooks = {"count": 0}
    quant_rels: list[float] = []
    sparse_kept_fracs: list[float] = []
    block_drift_trace: list[dict[str, object]] = []
    pass_trace: list[dict[str, object]] = []

    def _apply_quant_step(
        z_in: torch.Tensor,
        z_lo: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if arm.kind == "plain":
            zn, rel = g58t.quant_sub_no_ef_z(z_in, hi_fmt=arm.hi_fmt, valid_2d=v2)
            quant_rels.append(rel)
            return zn, None
        if arm.kind == "per_channel":
            zn, rel = quant_per_channel_z(z_in, hi_fmt=arm.hi_fmt, valid_2d=v2)
            quant_rels.append(rel)
            return zn, None
        if arm.kind == "hadamard":
            zn, rel = quant_hadamard_z(z_in, hi_fmt=arm.hi_fmt, valid_2d=v2, h_mat=h128)
            quant_rels.append(rel)
            return zn, None
        if arm.kind == "sparse_abs":
            zn, rel, kept_f = quant_sparse_abs_z(z_in, hi_fmt=arm.hi_fmt, keep_frac=arm.keep_frac, valid_2d=v2)
            quant_rels.append(rel)
            sparse_kept_fracs.append(kept_f)
            return zn, None
        if arm.kind == "split_ef":
            assert arm.lo_fmt is not None
            zn, zl, hr, _ = g58t.split_mantissa_sub_ef_fixed_mask_z(
                z_in, z_lo, hi_fmt=arm.hi_fmt, lo_fmt=arm.lo_fmt, valid_2d=v2, active_2d=None
            )
            quant_rels.append(hr)
            return zn, zl
        raise ValueError(f"unsupported trunk baseline kind {arm.kind!r}")

    def traced_pairformer_stack(p_params, pair, single, pair_mask, s_mask, *, scope=TRUNK_PAIRFORMER_SCOPE, num_layers=None):
        if scope != TRUNK_PAIRFORMER_SCOPE:
            return base_ops.pairformer_stack(
                p_params, pair, single, pair_mask, s_mask, scope=scope, num_layers=num_layers
            )
        pidx = pass_counter["idx"]
        pass_counter["idx"] += 1

        blocks = [
            pairformer_block(ParamScope(p_params, scope, layer_idx), single=True)
            for layer_idx in _layers(p_params, scope, num_layers)
        ]
        pair_w = working_copy(pair, fast_pol.dtype, inplace=True)
        single_w = working_copy(single, fast_pol.single_track_dtype, inplace=False)

        z_cur, z_lo = _apply_quant_step(pair_w, None)
        del pair_w

        def _after_subop(z_in: torch.Tensor, _sname: str) -> torch.Tensor:
            nonlocal z_lo
            sublayer_hooks["count"] += 1
            zn, z_lo = _apply_quant_step(z_in, z_lo)
            return zn

        for blk_idx, w_blk in enumerate(blocks):
            z_cur = g58t._run_pairformer_subops(w_blk, z_cur, pair_mask, fast_pol, _after_subop)
            pair_logits = gpu._single_pair_logits(w_blk, z_cur, fast_pol, AF3_TRUNK_CONVENTIONS)
            single_w = gpu.single_attention(
                w_blk.single_attention, single_w, s_mask, pair_logits, fast_pol, AF3_TRUNK_CONVENTIONS
            )
            del pair_logits
            single_w = gpu.transition(w_blk.single_transition, single_w, fast_pol, AF3_TRUNK_CONVENTIONS)

            if (pidx, blk_idx) in ref_block_rows:
                ref_r = ref_block_rows[(pidx, blk_idx)].to(device=z_cur.device, dtype=torch.float32)
                if z_lo is not None:
                    cur_r = z_cur[s_idx_dev, :n_v].float() + z_lo[s_idx_dev, :n_v].float()
                else:
                    cur_r = z_cur[s_idx_dev, :n_v].float()
                diff_r = cur_r - ref_r
                rel = float(diff_r.pow(2).sum().sqrt().item() / ref_r.pow(2).sum().sqrt().clamp_min(1e-12).item())
                block_drift_trace.append(
                    {
                        "global_block": pidx * len(blocks) + blk_idx,
                        "pass": pidx,
                        "block": blk_idx,
                        "rel_l2_sampled": round(rel, 5),
                    }
                )
                del ref_r, cur_r, diff_r

        if arm.kind == "split_ef" and z_lo is not None:
            pair_out = (z_cur.float() + z_lo.float()).to(z_cur.dtype)
            del z_cur, z_lo
        else:
            pair_out = z_cur
            del z_lo
        return pair_out, single_w

    def on_pass(pidx: int, embeddings: dict[str, torch.Tensor]) -> None:
        pair_full = embeddings["pair"]
        pair_v = pair_full[:n_v, :n_v]
        row: dict[str, object] = {"pass": pidx}
        if pidx in ref_pass_pairs:
            ref_cpu = ref_pass_pairs[pidx]
            err_sq = 0.0
            ref_sq = 0.0
            for r0 in range(0, n_v, 256):
                r1 = min(n_v, r0 + 256)
                rb = ref_cpu[r0:r1].to(device=pair_v.device, dtype=torch.float32)
                cb = pair_v[r0:r1].float()
                err_sq += float((cb - rb).pow(2).sum(dtype=torch.float64).item())
                ref_sq += float(rb.pow(2).sum(dtype=torch.float64).item())
            row["exact_pass_drift_rel_l2"] = round(math.sqrt(err_sq) / math.sqrt(max(ref_sq, 1e-30)), 5)
            if pidx == n_passes - 1 and ref_final_dgram12 is not None:
                p12 = g58.compute_distogram_contact_probs(
                    model.distogram_scope, pair_full, seq_mask, threshold=CONTACT_RADIUS_A, band_rows=g58.Z_ROW_CHUNK
                )
                p12_v = p12[:n_v, :n_v].detach().cpu()
                row["final_dgram12_pearson_r"] = round(g58.pearson_corr(p12_v, ref_final_dgram12), 5)
                row["final_dgram12_pair_jaccard"] = round(
                    g58.jaccard_bool(p12_v > 0.05, ref_final_dgram12 > 0.05), 5
                )
                del p12, p12_v
        pass_trace.append(row)

    device = seq_mask.device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    model.trunk_ops = dataclasses.replace(base_ops, pairformer_stack=traced_pairformer_stack)
    try:
        emb = model.run_trunk(batch, num_recycles=n_passes - 1, msa_permutations=msa_perms, on_pass=on_pass)
    finally:
        model.trunk_ops = base_ops
    del emb
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = round(time.perf_counter() - t0, 2)
    peak_alloc = round(torch.cuda.max_memory_allocated(device) / GIB, 3) if device.type == "cuda" else 0.0
    peak_res = round(torch.cuda.max_memory_reserved(device) / GIB, 3) if device.type == "cuda" else 0.0

    expected_hooks = n_passes * 48 * len(g58t.PAIR_SUBOP_NAMES)
    if sublayer_hooks["count"] != expected_hooks:
        raise RuntimeError(
            f"HOOK FAILURE on {arm.name}: expected {expected_hooks} sublayer hooks, fired {sublayer_hooks['count']}"
        )

    last_p = pass_trace[-1] if pass_trace else {}
    return {
        "arm": arm.name,
        "kind": arm.kind,
        "hi_fmt": arm.hi_fmt,
        "lo_fmt": arm.lo_fmt,
        "keep_frac_requested": arm.keep_frac if arm.kind == "sparse_abs" else None,
        "mean_sparse_kept_frac": round(statistics.mean(sparse_kept_fracs), 6) if sparse_kept_fracs else None,
        "min_sparse_kept_frac": round(min(sparse_kept_fracs), 6) if sparse_kept_fracs else None,
        "max_sparse_kept_frac": round(max(sparse_kept_fracs), 6) if sparse_kept_fracs else None,
        "sublayer_hooks_fired": sublayer_hooks["count"],
        "mean_sublayer_quant_rel_l2": round(statistics.mean(quant_rels), 5) if quant_rels else None,
        "final_drift_rel_l2": last_p.get("exact_pass_drift_rel_l2"),
        "final_dgram12_pearson_r": last_p.get("final_dgram12_pearson_r"),
        "final_dgram12_pair_jaccard": last_p.get("final_dgram12_pair_jaccard"),
        "wall_s": wall_s,
        "peak_allocated_gib": peak_alloc,
        "peak_reserved_gib": peak_res,
        "pass_trace": pass_trace,
        "block_drift_trace": block_drift_trace,
    }


# ------------------------------------------------------------------ Dry-Run & CLI Entry Point


def run_dry(args: argparse.Namespace, commit: str) -> int:
    """Fast CPU self-test exercising Part A, Part B, or ``--surfaces-only`` helpers on synthetic tensors."""
    g = torch.Generator().manual_seed(5901)
    if args.surfaces_only:
        n, n_valid, c = 80, 72, 128
        seq_mask = torch.arange(n) < n_valid
        v2 = seq_mask[:, None] & seq_mask[None, :]
        z = torch.randn((n, n, c), generator=g, dtype=torch.bfloat16) * 1.5
        z[10, 15, 42] = torch.tensor(45.0, dtype=torch.bfloat16)
        z[~v2] = 1e4
        idx = torch.arange(n, dtype=torch.float32)
        centroids = torch.stack([4.0 * idx, torch.zeros_like(idx), torch.zeros_like(idx)], dim=-1)
        _, contact_m, distant_m = _valid_pair_3d_masks(centroids, seq_mask, v2)

        h_dry, d_dry = 4, 16
        raw_blocks = []
        qkv_list = []
        for _ in range(2):
            blk = torch.zeros((h_dry, n, n), dtype=torch.float32)
            blk[:, distant_m] = -14.0 + torch.randn((h_dry, int(distant_m.sum().item())), generator=g) * 3.0
            blk[:, contact_m] = 3.0 + torch.randn((h_dry, int(contact_m.sum().item())), generator=g) * 1.2
            blk[:, ~v2] = 1e4
            raw_blocks.append(blk.to(torch.bfloat16))
            q_s = torch.randn((n, h_dry, d_dry), generator=g, dtype=torch.float32) * (d_dry**-0.5)
            k_t = torch.randn((n, h_dry, d_dry), generator=g, dtype=torch.float32)
            v_t = torch.randn((n, h_dry, d_dry), generator=g, dtype=torch.bfloat16)
            qkv_list.append((q_s, k_t, v_t))

        z_surf = extract_z_surfaces(z, centroids, seq_mask, v2)
        l_surf = extract_l_surfaces(raw_blocks, qkv_list, centroids, seq_mask, seq_mask)
        payload: dict[str, object] = {
            "probe": "pair_zl_outlier_probe",
            "mode": "dry-run",
            "surfaces_only": True,
            "commit": commit,
            "thread_audit": g58.thread_audit(),
            "targets_requested": [x.strip() for x in args.targets.replace(":", ",").split(",") if x.strip()],
            "dry": {
                "z_surfaces_shapes": {
                    **{
                        k: [len(z_surf[k]["abs_z"]), len(z_surf[k]["abs_z"][0])]  # type: ignore[index]
                        for k in ("z_mid_local_64x128", "z_peak_local_64x128", "z_mid_mixed_64x128")
                    },
                    "z_ij_wide_64x64": [
                        len(z_surf["z_ij_wide_64x64"]["max_abs_z"]),  # type: ignore[index]
                        len(z_surf["z_ij_wide_64x64"]["max_abs_z"][0]),  # type: ignore[index]
                    ],
                },
                "z_peak_global_max": z_surf["z_peak_local_64x128"]["global_max"],  # type: ignore[index]
                "z_mid_mixed_n_contacts": z_surf["z_mid_mixed_64x128"]["n_contacts_in_slice"],  # type: ignore[index]
                "l_head_max_spread": {
                    "block_idx": l_surf["head_max_spread"]["block_idx"],  # type: ignore[index]
                    "head_idx": l_surf["head_max_spread"]["head_idx"],  # type: ignore[index]
                    "spread_p99_minus_p01": l_surf["head_max_spread"]["spread_p99_minus_p01"],  # type: ignore[index]
                },
                "l_head_contact_contrast": {
                    "block_idx": l_surf["head_contact_contrast"]["block_idx"],  # type: ignore[index]
                    "head_idx": l_surf["head_contact_contrast"]["head_idx"],  # type: ignore[index]
                    "contact_minus_distant": l_surf["head_contact_contrast"]["contact_minus_distant"],  # type: ignore[index]
                },
            },
        }
        if args.out_json is not None:
            atomic_write_json(args.out_json, payload)
            print(f"[pair_zl_outlier_probe dry-run --surfaces-only] ok -> {args.out_json}", flush=True)
        else:
            print(json.dumps(payload["dry"], indent=2, allow_nan=False), flush=True)
        return 0

    h32 = walsh_hadamard_matrix(32)
    h128 = walsh_hadamard_matrix(128)
    h32_err = assert_hadamard_orthonormal(h32)
    h128_err = assert_hadamard_orthonormal(h128)

    n, n_valid, c = 48, 40, 128
    seq_mask = torch.arange(n) < n_valid
    v2 = seq_mask[:, None] & seq_mask[None, :]
    z = torch.randn((n, n, c), generator=g, dtype=torch.bfloat16) * 1.5
    z[:, :, 7] *= 5.0  # synthetic mild channel spike
    z[~v2] = 1e4  # masked padding stress test

    _, had_lossless_rel = quant_hadamard_z(z.float(), hi_fmt=None, valid_2d=v2, h_mat=h128)
    z_anat = compute_z_outlier_anatomy(z, v2, include_spatial_slice=True)

    # Synthetic 3D centroids (chain along a compact curve so ~25% are <= 12 A contacts).
    t = torch.linspace(0.0, 2.0 * math.pi, n)
    centroids = torch.stack([10.0 * torch.cos(t), 10.0 * torch.sin(t), 2.0 * t], dim=-1)
    z_cd = compute_z_contact_vs_distant(z, centroids, seq_mask, v2)

    trunk_dry: dict[str, dict[str, float | None]] = {}
    for arm in TRUNK_BASELINE_ARMS:
        if arm.kind == "plain":
            _, rel = g58t.quant_sub_no_ef_z(z, hi_fmt=arm.hi_fmt, valid_2d=v2)
            trunk_dry[arm.name] = {"step_rel_l2": round(rel, 5)}
        elif arm.kind == "per_channel":
            _, rel = quant_per_channel_z(z, hi_fmt=arm.hi_fmt, valid_2d=v2)
            trunk_dry[arm.name] = {"step_rel_l2": round(rel, 5)}
        elif arm.kind == "hadamard":
            _, rel = quant_hadamard_z(z, hi_fmt=arm.hi_fmt, valid_2d=v2, h_mat=h128)
            trunk_dry[arm.name] = {"step_rel_l2": round(rel, 5)}
        elif arm.kind == "sparse_abs":
            _, rel, kf = quant_sparse_abs_z(z, hi_fmt=arm.hi_fmt, keep_frac=arm.keep_frac, valid_2d=v2)
            trunk_dry[arm.name] = {"step_rel_l2": round(rel, 5), "kept_frac": round(kf, 5)}
        elif arm.kind == "split_ef":
            assert arm.lo_fmt is not None
            _, _, hr, lr = g58t.split_mantissa_sub_ef_fixed_mask_z(
                z, None, hi_fmt=arm.hi_fmt, lo_fmt=arm.lo_fmt, valid_2d=v2, active_2d=None
            )
            trunk_dry[arm.name] = {"hi_rel_l2": round(hr, 5), "lo_rel_l2": round(lr, 5)}

    # Synthetic skewed Diffusion L: large negative distant logits vs smaller positive contact peaks.
    _, contact_m, distant_m = _valid_pair_3d_masks(centroids, seq_mask, v2)
    h_dry, d_dry = 4, 16
    raw_blocks = []
    qkv_list = []
    for _ in range(2):
        blk = torch.randn((h_dry, n, n), generator=g, dtype=torch.float32) * 1.0
        blk[:, distant_m] = -14.0 + torch.randn((h_dry, int(distant_m.sum().item())), generator=g) * 3.0
        blk[:, contact_m] = 2.5 + torch.randn((h_dry, int(contact_m.sum().item())), generator=g) * 1.2
        blk[:, ~v2] = 1e4
        raw_blocks.append(blk.to(torch.bfloat16))
        q_s = torch.randn((n, h_dry, d_dry), generator=g, dtype=torch.float32) * (d_dry**-0.5)
        k_t = torch.randn((n, h_dry, d_dry), generator=g, dtype=torch.float32)
        v_t = torch.randn((n, h_dry, d_dry), generator=g, dtype=torch.bfloat16)
        qkv_list.append((q_s, k_t, v_t))

    h32_rt = quant_hadamard_32_l_block(raw_blocks[0].float(), v2, base_fmt=None, h32=h32)
    h32_rt_err = float((h32_rt[:, v2] - raw_blocks[0].float()[:, v2]).abs().max().item())
    l_dist = compute_l_signed_distribution(raw_blocks, centroids, seq_mask, v2)
    l_audit = audit_l_abs_outlier_detector(raw_blocks, qkv_list, centroids, seq_mask, seq_mask)
    l_base = evaluate_diffusion_l_baselines(
        raw_blocks=raw_blocks,
        qkv_per_block=qkv_list,
        centroids=centroids,
        tok_valid=seq_mask,
        seq_mask=seq_mask,
        backend="torch",
        seed=args.seed,
    )

    payload = {
        "probe": "pair_zl_outlier_probe",
        "mode": "dry-run",
        "commit": commit,
        "thread_audit": g58.thread_audit(),
        "targets_requested": [x.strip() for x in args.targets.replace(":", ",").split(",") if x.strip()],
        "drift_targets_requested": [x.strip() for x in args.drift_targets.replace(":", ",").split(",") if x.strip()],
        "dry": {
            "h32_ortho_err": round(h32_err, 8),
            "h128_ortho_err": round(h128_err, 8),
            "h128_lossless_rel_l2": round(had_lossless_rel, 8),
            "h32_lossless_max_err": round(h32_rt_err, 8),
            "z_anatomy_summary": {
                "ch_amax_max_over_med": z_anat["ch_amax_max_over_med"],
                "within_ch_max_over_p50_med": z_anat["within_ch_max_over_p50_med"],
                "kurtosis_raw": z_anat["kurtosis_raw"],
                "slice_shape": z_anat["spatial_slice_meta"]["shape"],  # type: ignore[index]
            },
            "z_contact_vs_distant": z_cd,
            "trunk_baselines_1step": trunk_dry,
            "l_signed_quantiles": l_dist["signed_quantiles"],
            "l_hist_bins": l_dist["histogram"]["num_bins"],  # type: ignore[index]
            "l_abs_outlier_audit": l_audit["groups"],
            "l_baselines_summary": {
                k: {
                    "mean_attn_mse": v["mean_attn_mse"],
                    "mean_peak_logit_mae": v["mean_peak_logit_mae"],
                }
                for k, v in l_base["baselines"].items()  # type: ignore[union-attr]
            },
        },
    }
    if args.out_json is not None:
        atomic_write_json(args.out_json, payload)
        print(f"[pair_zl_outlier_probe dry-run] ok -> {args.out_json}", flush=True)
    else:
        print(json.dumps(payload["dry"], indent=2, allow_nan=False), flush=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("dry-run", "run"), default="run")
    ap.add_argument("--surfaces-only", action="store_true", default=False)
    ap.add_argument("--targets", type=str, default=None)
    ap.add_argument("--drift-targets", type=str, default=DEFAULT_DRIFT_TARGETS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--data", type=Path, default=Path("/mnt/fuse4_data/tae"))
    ap.add_argument("--weights", type=Path, default=Path("/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst"))
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--num-recycles", type=int, default=10)
    ap.add_argument("--num-steps", type=int, default=200)
    ap.add_argument("--unclean", action="store_true")
    args = ap.parse_args(argv)
    if args.targets is None:
        args.targets = DEFAULT_SURFACE_TARGETS if args.surfaces_only else DEFAULT_TARGETS
    if args.mode == "run" and args.out_json is None:
        ap.error("--out-json is required when --mode=run")
    return args


def _run_surfaces_only(
    args: argparse.Namespace,
    *,
    commit: str,
    dirty: bool,
    target_list: list[str],
) -> int:
    """Fast GPU pass capturing only final Trunk Z (64x128) and step-180 Diffusion L (64x64) surfaces."""
    for tid in target_list:
        resolve_target(tid)

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    assert args.out_json is not None
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, object] = {
        "probe": "pair_zl_outlier_probe",
        "mode": "run",
        "surfaces_only": True,
        "commit": commit,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "sf_card_bus": os.environ.get("SF_CARD_BUS"),
        "gpu_name": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "allocator": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "thread_audit": g58.thread_audit(),
        "seed": args.seed,
        "num_recycles": args.num_recycles,
        "num_steps": args.num_steps,
        "targets_requested": target_list,
        "targets": {},
    }
    atomic_write_json(args.out_json, payload)

    t_load = time.perf_counter()
    params = load_official_params(args.weights).to(device=device)
    print(f"[pair_zl_surfaces] loaded AF3 weights in {time.perf_counter() - t_load:.2f}s", flush=True)
    fast_pol = FastPolicy(dtype=torch.bfloat16, backend="triton")
    model = Model(params, config=OfficialAF3Config(), policy=PrecisionPolicy("official"), fast_policy=fast_pol)

    for tid in target_list:
        spec = resolve_target(tid)
        batch_path = args.data / spec["bundle"] / spec["batch_tpl"].format(seed=args.seed)
        if not batch_path.is_file():
            raise FileNotFoundError(f"missing AF3 batch for {tid}: {batch_path}")
        raw = load_af3_batch(batch_path)
        padded_arrays, bucket, _, _ = padded_batch(raw["batch"])
        batch = batch_from_arrays(padded_arrays, device=device)
        seq_mask = batch["seq_mask"].to(torch.bool)
        valid_2d = seq_mask[:, None] & seq_mask[None, :]
        n_v = int(seq_mask.sum().item())

        g_perm = torch.Generator(device=device).manual_seed(args.seed)
        msa_perms = msa_pass_permutations(batch["msa_mask"], args.num_recycles + 1, generator=g_perm)
        rng_after_trunk = g_perm.get_state().clone()
        gathers = model.atom_gathers(batch)

        print(f"\n[pair_zl_surfaces {tid} N={n_v} bucket={bucket}] running clean BF16 11-pass trunk...", flush=True)
        torch.cuda.synchronize(device)
        t_tr0 = time.perf_counter()
        emb = model.run_trunk(batch, num_recycles=args.num_recycles, msa_permutations=msa_perms, gathers=gathers)
        torch.cuda.synchronize(device)
        trunk_wall_s = round(time.perf_counter() - t_tr0, 2)

        print(f"[pair_zl_surfaces {tid}] trunk done in {trunk_wall_s}s; capturing step-180 (t_hat <= 2 A) snapshot...", flush=True)
        t_d0 = time.perf_counter()
        static = af3_diffusion.diffusion_static(
            model.diffusion_scope,
            batch,
            emb,
            use_conditioning=True,
            gathers=gathers,
            cache_pair_logits=True,
            keep_pair_cond=False,
            band_rows=fast_pol.band_rows,
            attention_backend=fast_pol.backend,
            prefetch_depth=model.trunk_ops.copy.depth("diffusion"),
        )
        step180_snap = _capture_step180_snapshot(
            model,
            batch,
            emb,
            static,
            gathers,
            rng_after_trunk,
            seq_mask,
            num_steps=args.num_steps,
        )
        torch.cuda.synchronize(device)
        diff_snap_wall_s = round(time.perf_counter() - t_d0, 2)

        t_s0 = time.perf_counter()
        centroids_180 = step180_snap["centroids_cpu"].to(device=device)  # type: ignore[union-attr]
        tok_valid_180 = step180_snap["tok_valid_cpu"].to(device=device)  # type: ignore[union-attr]
        z_surfaces = extract_z_surfaces(emb["pair"], centroids_180, tok_valid_180, valid_2d)
        del emb
        torch.cuda.empty_cache()

        assert static.token_pair_logits is not None
        raw_blocks = g58_diff._flatten_24_blocks(static.token_pair_logits)
        qkv_per_block = [
            g58_diff._project_qkv_for_block(step180_snap["blocks"][bidx], device)  # type: ignore[index]
            for bidx in range(len(raw_blocks))
        ]
        l_surfaces = extract_l_surfaces(raw_blocks, qkv_per_block, centroids_180, tok_valid_180, seq_mask)
        torch.cuda.synchronize(device)
        surfaces_wall_s = round(time.perf_counter() - t_s0, 2)

        payload["targets"][tid] = {  # type: ignore[index]
            "target": tid,
            "batch": str(batch_path),
            "valid_tokens": n_v,
            "bucket": int(seq_mask.shape[0]),
            "step": step180_snap["step"],
            "t_hat": round(float(step180_snap["t_hat"]), 4),  # type: ignore[arg-type]
            "trunk_wall_s": trunk_wall_s,
            "diffusion_snapshot_wall_s": diff_snap_wall_s,
            "surfaces_wall_s": surfaces_wall_s,
            "z_surfaces": z_surfaces,
            "l_surfaces": l_surfaces,
        }
        atomic_write_json(args.out_json, payload)
        print(
            f"[pair_zl_surfaces {tid}] done: trunk={trunk_wall_s}s diff_snap={diff_snap_wall_s}s "
            f"extract={surfaces_wall_s}s | z_global_max={z_surfaces['z_peak_local_64x128']['global_max']} | "  # type: ignore[index]
            f"L_max_spread=b{l_surfaces['head_max_spread']['block_idx']}h{l_surfaces['head_max_spread']['head_idx']} "  # type: ignore[index]
            f"({l_surfaces['head_max_spread']['spread_p99_minus_p01']}) | "  # type: ignore[index]
            f"L_contrast=b{l_surfaces['head_contact_contrast']['block_idx']}h{l_surfaces['head_contact_contrast']['head_idx']} "  # type: ignore[index]
            f"({l_surfaces['head_contact_contrast']['contact_minus_distant']})",  # type: ignore[index]
            flush=True,
        )

        del qkv_per_block, raw_blocks, step180_snap, static, centroids_180, tok_valid_180
        del batch, padded_arrays, raw
        torch.cuda.empty_cache()

    print(f"\n=== pair_zl_outlier_probe --surfaces-only DONE: wrote {args.out_json} ===", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    commit, dirty = _repo_clean_state()
    if args.mode == "dry-run":
        return run_dry(args, commit)

    if dirty and not args.unclean:
        raise SystemExit(f"refusing dirty repo at {commit}; commit cleanly or pass --unclean")

    target_list = [x.strip() for x in args.targets.replace(":", ",").split(",") if x.strip()]
    if args.surfaces_only:
        return _run_surfaces_only(args, commit=commit, dirty=dirty, target_list=target_list)
    drift_list = [x.strip() for x in args.drift_targets.replace(":", ",").split(",") if x.strip()]
    all_targets = list(target_list)
    for dt in drift_list:
        if dt not in all_targets:
            all_targets.append(dt)
    for tid in all_targets:
        resolve_target(tid)
    drift_set = set(drift_list)

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    assert args.out_json is not None
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    # Mandatory startup Walsh-Hadamard orthogonality checks (< 1e-5).
    h32 = walsh_hadamard_matrix(32, device=device, dtype=torch.float32)
    h128 = walsh_hadamard_matrix(128, device=device, dtype=torch.float32)
    h32_ortho_err = assert_hadamard_orthonormal(h32)
    h128_ortho_err = assert_hadamard_orthonormal(h128)

    payload: dict[str, object] = {
        "probe": "pair_zl_outlier_probe",
        "mode": "run",
        "commit": commit,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "sf_card_bus": os.environ.get("SF_CARD_BUS"),
        "gpu_name": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "allocator": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "thread_audit": g58.thread_audit(),
        "seed": args.seed,
        "num_recycles": args.num_recycles,
        "num_steps": args.num_steps,
        "targets_requested": target_list,
        "drift_targets_requested": drift_list,
        "hadamard_checks": {
            "h32_max_ortho_err": round(h32_ortho_err, 8),
            "h128_max_ortho_err": round(h128_ortho_err, 8),
        },
        "targets": {},
    }
    atomic_write_json(args.out_json, payload)

    t_load = time.perf_counter()
    params = load_official_params(args.weights).to(device=device)
    print(f"[pair_zl_outlier] loaded AF3 weights in {time.perf_counter() - t_load:.2f}s", flush=True)
    fast_pol = FastPolicy(dtype=torch.bfloat16, backend="triton")
    model = Model(params, config=OfficialAF3Config(), policy=PrecisionPolicy("official"), fast_policy=fast_pol)
    base_ops = model.trunk_ops

    # Stage 1: Run Part A (Z & L anatomy) + Part B.2 (Diffusion L baselines) across ALL --targets FIRST (~4 min).
    # Cache CPU drift refs for targets also in --drift-targets so Stage 2 skips re-running clean BF16 trunk.
    cached_drift_refs: dict[str, dict[str, object]] = {}

    for tid in target_list:
        spec = resolve_target(tid)
        batch_path = args.data / spec["bundle"] / spec["batch_tpl"].format(seed=args.seed)
        if not batch_path.is_file():
            raise FileNotFoundError(f"missing AF3 batch for {tid}: {batch_path}")
        raw = load_af3_batch(batch_path)
        padded_arrays, bucket, _, _ = padded_batch(raw["batch"])
        batch = batch_from_arrays(padded_arrays, device=device)
        seq_mask = batch["seq_mask"].to(torch.bool)
        valid_2d = seq_mask[:, None] & seq_mask[None, :]
        n_v = int(seq_mask.sum().item())

        step_s = max(1, n_v // g58t.DRIFT_SAMPLE_ROWS)
        s_idx = torch.arange(0, n_v, step_s, dtype=torch.long)[: g58t.DRIFT_SAMPLE_ROWS]
        g_perm = torch.Generator(device=device).manual_seed(args.seed)
        msa_perms = msa_pass_permutations(batch["msa_mask"], args.num_recycles + 1, generator=g_perm)
        rng_after_trunk = g_perm.get_state().clone()
        gathers = model.atom_gathers(batch)

        need_drift = tid in drift_set
        print(f"\n[pair_zl_outlier Stage 1 | {tid} N={n_v} bucket={bucket}] Part A.1 clean BF16 trunk + Z anatomy...", flush=True)
        clean_trunk = _run_clean_trunk_with_z_anatomy(
            model,
            base_ops,
            fast_pol,
            batch,
            msa_perms,
            valid_2d,
            seq_mask,
            collect_drift_refs=need_drift,
            sample_row_idx=s_idx,
        )
        emb = clean_trunk.pop("_embeddings")
        ref_block_rows = clean_trunk.pop("_ref_block_rows")
        ref_pass_pairs = clean_trunk.pop("_ref_pass_pairs")
        ref_final_dgram12 = clean_trunk.pop("_ref_final_dgram12")

        if need_drift:
            cached_drift_refs[tid] = {
                "sample_row_idx": s_idx,
                "msa_perms_cpu": [p.detach().cpu() for p in msa_perms],
                "ref_block_rows": ref_block_rows,
                "ref_pass_pairs": ref_pass_pairs,
                "ref_final_dgram12": ref_final_dgram12,
            }

        t_rec: dict[str, object] = {
            "target": tid,
            "batch": str(batch_path),
            "valid_tokens": n_v,
            "bucket": int(seq_mask.shape[0]),
            "part_a_trunk_z": clean_trunk,
            "part_a_diffusion_l": None,
            "part_b_diffusion_l": None,
            "part_b_trunk_z_drift": {},
        }
        payload["targets"][tid] = t_rec  # type: ignore[index]
        atomic_write_json(args.out_json, payload)

        print(f"[pair_zl_outlier Stage 1 | {tid}] capturing step-180 (t_hat <= 2 A) Diffusion snapshot...", flush=True)
        t_d0 = time.perf_counter()
        static = af3_diffusion.diffusion_static(
            model.diffusion_scope,
            batch,
            emb,  # type: ignore[arg-type]
            use_conditioning=True,
            gathers=gathers,
            cache_pair_logits=True,
            keep_pair_cond=False,
            band_rows=fast_pol.band_rows,
            attention_backend=fast_pol.backend,
            prefetch_depth=model.trunk_ops.copy.depth("diffusion"),
        )
        step180_snap = _capture_step180_snapshot(
            model,
            batch,
            emb,  # type: ignore[arg-type]
            static,
            gathers,
            rng_after_trunk,
            seq_mask,
            num_steps=args.num_steps,
        )
        centroids_180 = step180_snap["centroids_cpu"].to(device=device)  # type: ignore[union-attr]
        tok_valid_180 = step180_snap["tok_valid_cpu"].to(device=device)  # type: ignore[union-attr]

        # Complete Part A.1 contact vs distant |Z| using final step-180 3D coordinates.
        clean_trunk["final_z_contact_vs_distant_12A"] = compute_z_contact_vs_distant(
            emb["pair"],  # type: ignore[index]
            centroids_180,
            tok_valid_180,
            valid_2d,
        )
        del emb
        torch.cuda.empty_cache()

        assert static.token_pair_logits is not None
        raw_blocks = g58_diff._flatten_24_blocks(static.token_pair_logits)
        qkv_per_block = [
            g58_diff._project_qkv_for_block(step180_snap["blocks"][bidx], device)  # type: ignore[index]
            for bidx in range(len(raw_blocks))
        ]

        print(f"[pair_zl_outlier Stage 1 | {tid}] Part A.2 signed L histogram + |L| outlier-detector audit...", flush=True)
        l_dist = compute_l_signed_distribution(raw_blocks, centroids_180, tok_valid_180, valid_2d)
        l_audit = audit_l_abs_outlier_detector(raw_blocks, qkv_per_block, centroids_180, tok_valid_180, seq_mask)
        t_rec["part_a_diffusion_l"] = {
            "step": step180_snap["step"],
            "t_hat": round(float(step180_snap["t_hat"]), 4),  # type: ignore[arg-type]
            "snapshot_wall_s": round(time.perf_counter() - t_d0, 2),
            **l_dist,
            "abs_l_outlier_detector_audit": l_audit,
        }
        atomic_write_json(args.out_json, payload)

        g_aud = l_audit["groups"]
        print(
            f"[pair_zl_outlier {tid} |L| audit] top1%_abs_L: neg={g_aud['top_1pct_abs_L']['frac_negative']:.4f} "  # type: ignore[index]
            f"dist={g_aud['top_1pct_abs_L']['frac_distant_gt12A']:.4f} "  # type: ignore[index]
            f"mass={g_aud['top_1pct_abs_L']['share_of_total_softmax_mass']:.5f} | "  # type: ignore[index]
            f"top1%_pos_L mass={g_aud['top_1pct_positive_L']['share_of_total_softmax_mass']:.5f} | "  # type: ignore[index]
            f"contact_12A mass={g_aud['contact_12A']['share_of_total_softmax_mass']:.5f}",  # type: ignore[index]
            flush=True,
        )

        print(f"[pair_zl_outlier Stage 1 | {tid}] Part B.2 evaluating 11 Diffusion L baselines (384 heads)...", flush=True)
        t_b2 = time.perf_counter()
        b2_res = evaluate_diffusion_l_baselines(
            raw_blocks=raw_blocks,
            qkv_per_block=qkv_per_block,
            centroids=centroids_180,
            tok_valid=tok_valid_180,
            seq_mask=seq_mask,
            backend=fast_pol.backend,
            seed=args.seed,
        )
        b2_res["step"] = step180_snap["step"]
        b2_res["t_hat"] = round(float(step180_snap["t_hat"]), 4)  # type: ignore[arg-type]
        b2_res["wall_s"] = round(time.perf_counter() - t_b2, 2)
        t_rec["part_b_diffusion_l"] = b2_res
        atomic_write_json(args.out_json, payload)

        for bname in DIFFUSION_BASELINE_NAMES:
            bm = b2_res["baselines"][bname]  # type: ignore[index]
            print(
                f"[pair_zl_outlier {tid} L {bname:24s}] mse={bm['mean_attn_mse']:.6f} "
                f"peak_mae={bm['mean_peak_logit_mae']:.4f} logit_l2={bm['mean_logit_rel_l2']:.4f}",
                flush=True,
            )

        del qkv_per_block, raw_blocks, step180_snap, static, centroids_180, tok_valid_180
        del batch, padded_arrays, raw
        torch.cuda.empty_cache()

    # Stage 2: Run Part B.1 (528-block Trunk Z LLM baselines) on --drift-targets (default: 7NU0 first, then L1).
    for tid in drift_list:
        spec = resolve_target(tid)
        batch_path = args.data / spec["bundle"] / spec["batch_tpl"].format(seed=args.seed)
        if not batch_path.is_file():
            raise FileNotFoundError(f"missing AF3 batch for {tid}: {batch_path}")
        raw = load_af3_batch(batch_path)
        padded_arrays, bucket, _, _ = padded_batch(raw["batch"])
        batch = batch_from_arrays(padded_arrays, device=device)
        seq_mask = batch["seq_mask"].to(torch.bool)
        valid_2d = seq_mask[:, None] & seq_mask[None, :]
        n_v = int(seq_mask.sum().item())

        if tid in cached_drift_refs:
            dref = cached_drift_refs.pop(tid)
            s_idx = dref["sample_row_idx"]  # type: ignore[assignment]
            msa_perms = [p.to(device=device) for p in dref["msa_perms_cpu"]]  # type: ignore[union-attr]
            ref_block_rows = dref["ref_block_rows"]
            ref_pass_pairs = dref["ref_pass_pairs"]
            ref_final_dgram12 = dref["ref_final_dgram12"]
            t_rec = payload["targets"][tid]  # type: ignore[index]
        else:
            step_s = max(1, n_v // g58t.DRIFT_SAMPLE_ROWS)
            s_idx = torch.arange(0, n_v, step_s, dtype=torch.long)[: g58t.DRIFT_SAMPLE_ROWS]
            g_perm = torch.Generator(device=device).manual_seed(args.seed)
            msa_perms = msa_pass_permutations(batch["msa_mask"], args.num_recycles + 1, generator=g_perm)
            print(f"\n[pair_zl_outlier Stage 2 | {tid} N={n_v} bucket={bucket}] running clean BF16 trunk ref...", flush=True)
            clean_trunk = _run_clean_trunk_with_z_anatomy(
                model,
                base_ops,
                fast_pol,
                batch,
                msa_perms,
                valid_2d,
                seq_mask,
                collect_drift_refs=True,
                sample_row_idx=s_idx,
            )
            emb_tmp = clean_trunk.pop("_embeddings")
            del emb_tmp
            ref_block_rows = clean_trunk.pop("_ref_block_rows")
            ref_pass_pairs = clean_trunk.pop("_ref_pass_pairs")
            ref_final_dgram12 = clean_trunk.pop("_ref_final_dgram12")
            t_rec = {
                "target": tid,
                "batch": str(batch_path),
                "valid_tokens": n_v,
                "bucket": int(seq_mask.shape[0]),
                "part_a_trunk_z": clean_trunk,
                "part_a_diffusion_l": None,
                "part_b_diffusion_l": None,
                "part_b_trunk_z_drift": {},
            }
            payload["targets"][tid] = t_rec  # type: ignore[index]
            atomic_write_json(args.out_json, payload)
            torch.cuda.empty_cache()

        print(f"\n[pair_zl_outlier Stage 2 | {tid} N={n_v} bucket={bucket}] Part B.1 running 10 Trunk Z 528-block LLM baselines...", flush=True)
        for arm in TRUNK_BASELINE_ARMS:
            dres = _run_trunk_baseline_arm(
                model,
                base_ops,
                fast_pol,
                batch,
                msa_perms,
                valid_2d,
                seq_mask,
                arm=arm,
                sample_row_idx=s_idx,  # type: ignore[arg-type]
                ref_block_rows=ref_block_rows,  # type: ignore[arg-type]
                ref_pass_pairs=ref_pass_pairs,  # type: ignore[arg-type]
                ref_final_dgram12=ref_final_dgram12,  # type: ignore[arg-type]
                h128=h128,
            )
            t_rec["part_b_trunk_z_drift"][arm.name] = dres  # type: ignore[index]
            kept_info = (
                f"kept={dres['mean_sparse_kept_frac']}[{dres['min_sparse_kept_frac']},{dres['max_sparse_kept_frac']}]"
                if dres["mean_sparse_kept_frac"] is not None
                else "kept=None"
            )
            print(
                f"[pair_zl_outlier {tid} Z {arm.name:24s}] wall={dres['wall_s']}s "
                f"final_drift={dres['final_drift_rel_l2']} "
                f"dgram_r={dres['final_dgram12_pearson_r']} "
                f"{kept_info}",
                flush=True,
            )
            atomic_write_json(args.out_json, payload)
            torch.cuda.empty_cache()

        del ref_block_rows, ref_pass_pairs, ref_final_dgram12, batch, padded_arrays, raw
        torch.cuda.empty_cache()

    print(f"\n=== pair_zl_outlier_probe DONE: wrote {args.out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
