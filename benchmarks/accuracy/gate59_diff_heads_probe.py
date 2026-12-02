"""Gate 59-A1: Out-of-Sample Diffusion 384-Head Tiering + Missing 58-B3 L1 Arms.

Evaluates zero-leakage 384-head (24 blocks x 16 heads) precision and sparse 3D-contact
residual tiering on unseen targets R2 (N=1,012) and L1 (N=1,872) using a frozen sensitivity
ranking calibrated strictly on 7NU0 alone (from audited Gate 58 job 28837):

  On R2 and L1 (8 arms):
    1. control_bf16                 : Exact BF16 control (run before packed caches).
    2. l_u2max_all200_nores         : Positive-failure negative control (all 384 u2_max-only).
    3. u2max_3d_r12_t16_base        : Gate 52 uniform baseline (all 384 u2_max + 3D r12, t_hat<=16 A).
    4. head_cal_top30_3d_t16        : 7NU0-cal top 115/384 u2+3D, 269 u2-only.
    5. head_cal_top20_3d_t16        : 7NU0-cal top 77/384 u2+3D, 307 u2-only.
    6. head_cal_tier_int4_15_3d_15  : Hero 3-tier: 58 GPU INT4 + 57 u2+3D + 269 u2-only (3.2265625 bpe).
    7. head_online_top30_3d_t16     : Zero-cal online head_u2_res_energy top 115/384 u2+3D.
    8. head_rand30_3d_t16           : Matched-budget random 115/384 u2+3D negative control.

  On L1 only (+2 Gate 58-B3 completion arms = 10 total):
    9. u2max_3d_res_keep25          : 3D r12 & res_scale top 25% tiles.
   10. u2max_3d_perblock_keep35     : 24-block MSE-weighted 35% avg keep (in-sample 58-B3 completion).

Zero edits to ``src/``. Enforces Stop Rules #1-#4, strict ``allow_nan=False`` atomic JSON
checkpoints after every arm, and separate GPU fold vs CPU scoring wall clocks.
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

    if not any(name in os.environ for name in VARIABLES):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import contextlib  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections.abc import Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

_BENCH_RUN_DIR = str(Path(__file__).resolve().parents[1] / "run")
if _BENCH_RUN_DIR not in sys.path:
    sys.path.insert(0, _BENCH_RUN_DIR)

from official_model import load_batch as load_af3_batch  # noqa: E402
from official_model import output_arrays, padded_batch, save_outputs  # noqa: E402

from benchmarks.accuracy import gate51_mx_decdec_diff_probe as g51  # noqa: E402
from benchmarks.accuracy import gate52_split_mantissa_probe as g52  # noqa: E402
from benchmarks.accuracy import gate58_common as g58  # noqa: E402
from benchmarks.accuracy import gate58_diffusion_probe as g58_diff  # noqa: E402
from benchmarks.accuracy.gate45_level3_folds import (  # noqa: E402
    _read_accuracy_csv,
    _run_cmd,
    _score_geometry_rows,
)
from benchmarks.accuracy.pair_outlier_precision_probe import _repo_clean_state  # noqa: E402
from src.models.af3 import OfficialAF3Config, PrecisionPolicy, load_official_params  # noqa: E402
from src.models.af3 import diffusion as af3_diffusion  # noqa: E402
from src.models.af3.features import batch_from_arrays  # noqa: E402
from src.models.af3.model import Model  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402

GIB = 1024**3
NUM_BLOCKS = 24
NUM_HEADS = 16
TOTAL_SLICES = NUM_BLOCKS * NUM_HEADS

TIER_U2_ONLY = 0
TIER_U2_3D = 1
TIER_INT4 = 2

BPE_U2_MAX = g58.DIFF_BASE_BITS["u2_max_1x32"]  # 3.0
BPE_INT4 = g58.DIFF_BASE_BITS["int4_1x32"]  # 4.5
BPE_BF16 = g58.DIFF_BASE_BITS["exact"]  # 16.0
RES_BPE_INT4 = g58.DIFF_RES_BITS["int4_1x32"]  # 4.5

DEFAULT_TARGETS = "R2,L1"
DEFAULT_CAL_JSON = Path("/mnt/fuse4_data/tae/run/gate58_motivation/gate58a2b3_diff_28837.json")
OUT_OF_SAMPLE_PREFIXES = ("head_cal_", "head_online_", "head_rand30_")


@dataclass(frozen=True)
class Gate59DiffArm:
    name: str
    kind: str  # "control" | "nores_all" | "geom_3d" | "head_tiered" | "geom_3d_res" | "geom_3d_perblock"
    tier_source: str | None = None  # None | "cal_7nu0" | "online_res_energy" | "random"
    n_int4: int = 0
    n_u2_3d: int = 0
    sigma_cut: float = 16.0
    r_cut: float = 12.0
    keep_frac: float = 1.0
    tile_size: int = g58.DEFAULT_TILE_SIZE
    l1_only: bool = False


GATE59_DIFF_ARMS: dict[str, Gate59DiffArm] = {
    "control_bf16": Gate59DiffArm(name="control_bf16", kind="control"),
    "l_u2max_all200_nores": Gate59DiffArm(name="l_u2max_all200_nores", kind="nores_all"),
    "u2max_3d_r12_t16_base": Gate59DiffArm(
        name="u2max_3d_r12_t16_base", kind="geom_3d", n_u2_3d=TOTAL_SLICES, r_cut=12.0, keep_frac=1.0
    ),
    "head_cal_top30_3d_t16": Gate59DiffArm(
        name="head_cal_top30_3d_t16",
        kind="head_tiered",
        tier_source="cal_7nu0",
        n_int4=0,
        n_u2_3d=round(0.30 * TOTAL_SLICES),  # 115
    ),
    "head_cal_top20_3d_t16": Gate59DiffArm(
        name="head_cal_top20_3d_t16",
        kind="head_tiered",
        tier_source="cal_7nu0",
        n_int4=0,
        n_u2_3d=round(0.20 * TOTAL_SLICES),  # 77
    ),
    "head_cal_tier_int4_15_3d_15": Gate59DiffArm(
        name="head_cal_tier_int4_15_3d_15",
        kind="head_tiered",
        tier_source="cal_7nu0",
        n_int4=round(0.15 * TOTAL_SLICES),  # 58
        n_u2_3d=round(0.30 * TOTAL_SLICES) - round(0.15 * TOTAL_SLICES),  # 57 (58+57=115, 269 u2_only)
    ),
    "head_online_top30_3d_t16": Gate59DiffArm(
        name="head_online_top30_3d_t16",
        kind="head_tiered",
        tier_source="online_res_energy",
        n_int4=0,
        n_u2_3d=round(0.30 * TOTAL_SLICES),  # 115
    ),
    "head_rand30_3d_t16": Gate59DiffArm(
        name="head_rand30_3d_t16",
        kind="head_tiered",
        tier_source="random",
        n_int4=0,
        n_u2_3d=round(0.30 * TOTAL_SLICES),  # 115
    ),
    "u2max_3d_res_keep25": Gate59DiffArm(
        name="u2max_3d_res_keep25", kind="geom_3d_res", r_cut=12.0, keep_frac=0.25, l1_only=True
    ),
    "u2max_3d_perblock_keep35": Gate59DiffArm(
        name="u2max_3d_perblock_keep35", kind="geom_3d_perblock", r_cut=12.0, keep_frac=0.35, l1_only=True
    ),
}


# ------------------------------------------------------------------ Pure Helpers & Anti-Leakage Guards


def atomic_write_json(path: Path, payload: dict) -> None:
    """Write strict JSON (no NaN/Infinity) atomically via sibling temp file + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def validate_no_calibration_leakage(tid: str, arm_names: Sequence[str]) -> None:
    """Hard anti-leakage guard: refuse running any out-of-sample head-tier arm on 7NU0."""
    if tid != "7NU0":
        return
    leaked = [name for name in arm_names if name.startswith(OUT_OF_SAMPLE_PREFIXES)]
    if leaked:
        raise ValueError(
            f"ANTI-LEAKAGE GUARD: refusing to run out-of-sample arm(s) {leaked} on calibration source target '7NU0'"
        )


def load_7nu0_head_calibration(cal_json: Path) -> dict:
    """Load ONLY 7NU0's 24x16 ``le2_u2max_per_block_head_mse`` table and compute exact file SHA-256."""
    raw_bytes = cal_json.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    doc = json.loads(raw_bytes.decode("utf-8"))
    try:
        scores_raw = doc["targets"]["7NU0"]["a2_curves"]["head_sensitivity_384"]["le2_u2max_per_block_head_mse"]
    except KeyError as exc:
        raise KeyError(
            f"missing targets['7NU0']['a2_curves']['head_sensitivity_384']['le2_u2max_per_block_head_mse'] "
            f"in {cal_json}"
        ) from exc
    if not isinstance(scores_raw, list) or len(scores_raw) != NUM_BLOCKS:
        raise ValueError(f"expected {NUM_BLOCKS} blocks in 7NU0 head calibration, got {len(scores_raw)}")
    scores: list[list[float]] = []
    for b, row in enumerate(scores_raw):
        if not isinstance(row, list) or len(row) != NUM_HEADS:
            raise ValueError(f"block {b} expected {NUM_HEADS} heads, got {len(row)}")
        f_row = [float(x) for x in row]
        if not all(math.isfinite(x) for x in f_row):
            raise ValueError(f"non-finite calibration score in block {b}")
        scores.append(f_row)
    return {
        "cal_source_target": "7NU0",
        "cal_json_path": str(cal_json),
        "cal_json_sha256": sha256,
        "scores_24x16": scores,
    }


def load_l1_block_sensitivity_in_sample(cal_json: Path) -> list[float]:
    """Load L1's 24-block ``le2_u2max_attn_mse`` strictly for the in-sample Gate 58-B3 completion arm."""
    doc = json.loads(cal_json.read_text(encoding="utf-8"))
    try:
        weights_raw = doc["targets"]["L1"]["a2_curves"]["block_sensitivity_24"]["le2_u2max_attn_mse"]
    except KeyError as exc:
        raise KeyError(
            f"missing targets['L1']['a2_curves']['block_sensitivity_24']['le2_u2max_attn_mse'] in {cal_json}"
        ) from exc
    if not isinstance(weights_raw, list) or len(weights_raw) != NUM_BLOCKS:
        raise ValueError(f"expected {NUM_BLOCKS} L1 block weights, got {len(weights_raw)}")
    weights = [float(x) for x in weights_raw]
    if not all(math.isfinite(x) for x in weights):
        raise ValueError("non-finite weight in L1 block_sensitivity_24")
    return weights


def _summarize_tier_grid(tier_grid: list[list[int]]) -> tuple[dict[str, int], list[dict[str, int]], float]:
    num_blocks = len(tier_grid)
    num_heads = len(tier_grid[0]) if num_blocks else 0
    total = num_blocks * num_heads
    per_block_counts: list[dict[str, int]] = []
    tot_int4 = 0
    tot_u2_3d = 0
    tot_u2_only = 0
    for b, row in enumerate(tier_grid):
        c_i4 = sum(1 for t in row if t == TIER_INT4)
        c_3d = sum(1 for t in row if t == TIER_U2_3D)
        c_u2 = sum(1 for t in row if t == TIER_U2_ONLY)
        if c_i4 + c_3d + c_u2 != len(row):
            raise ValueError(f"invalid tier values in block {b}: {row}")
        tot_int4 += c_i4
        tot_u2_3d += c_3d
        tot_u2_only += c_u2
        per_block_counts.append({"block": b, "int4": c_i4, "u2_3d": c_3d, "u2_only": c_u2})
    exact_counts = {
        "int4": tot_int4,
        "u2_3d": tot_u2_3d,
        "u2_only": tot_u2_only,
        "total": total,
    }
    exact_gpu_base_bpe = (tot_int4 * BPE_INT4 + (tot_u2_3d + tot_u2_only) * BPE_U2_MAX) / max(1, total)
    return exact_counts, per_block_counts, exact_gpu_base_bpe


def build_head_tier_masks(
    scores_24x16: Sequence[Sequence[float]],
    *,
    n_int4: int,
    n_u2_3d: int,
) -> tuple[list[list[int]], dict[str, int], list[dict[str, int]], float]:
    """Rank all ``B x H`` slices descending by score into ``{2=INT4, 1=u2+3D, 0=u2_only}`` tiers."""
    num_blocks = len(scores_24x16)
    if num_blocks < 1:
        raise ValueError("scores_24x16 must have at least 1 block")
    num_heads = len(scores_24x16[0])
    total = num_blocks * num_heads
    if n_int4 < 0 or n_u2_3d < 0 or (n_int4 + n_u2_3d) > total:
        raise ValueError(f"invalid tier counts n_int4={n_int4}, n_u2_3d={n_u2_3d} for total={total}")

    flat: list[tuple[float, int, int]] = []
    for b, row in enumerate(scores_24x16):
        if len(row) != num_heads:
            raise ValueError(f"inconsistent head count at block {b}: {len(row)} != {num_heads}")
        for h, val in enumerate(row):
            fv = float(val)
            if not math.isfinite(fv):
                raise ValueError(f"non-finite score at block={b}, head={h}")
            flat.append((fv, b, h))
    # Deterministic descending sort with (block, head) ascending tie-break.
    flat.sort(key=lambda item: (-item[0], item[1], item[2]))

    tier_grid = [[TIER_U2_ONLY for _ in range(num_heads)] for _ in range(num_blocks)]
    for _, b, h in flat[:n_int4]:
        tier_grid[b][h] = TIER_INT4
    for _, b, h in flat[n_int4 : n_int4 + n_u2_3d]:
        tier_grid[b][h] = TIER_U2_3D

    exact_counts, per_block_counts, exact_gpu_base_bpe = _summarize_tier_grid(tier_grid)
    return tier_grid, exact_counts, per_block_counts, exact_gpu_base_bpe


def build_random_head_mask(
    num_blocks: int = NUM_BLOCKS,
    num_heads: int = NUM_HEADS,
    n_u2_3d: int = 115,
    seed: int = 1,
) -> tuple[list[list[int]], dict[str, int], list[dict[str, int]], float]:
    """Deterministic matched-budget random head mask using CPU ``torch.Generator().manual_seed(seed)``."""
    total = num_blocks * num_heads
    if n_u2_3d < 0 or n_u2_3d > total:
        raise ValueError(f"n_u2_3d={n_u2_3d} out of range [0, {total}]")
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    picked = torch.randperm(total, generator=g)[:n_u2_3d].tolist()
    tier_grid = [[TIER_U2_ONLY for _ in range(num_heads)] for _ in range(num_blocks)]
    for flat_idx in picked:
        tier_grid[flat_idx // num_heads][flat_idx % num_heads] = TIER_U2_3D
    exact_counts, per_block_counts, exact_gpu_base_bpe = _summarize_tier_grid(tier_grid)
    return tier_grid, exact_counts, per_block_counts, exact_gpu_base_bpe


@torch.no_grad()
def compute_head_u2_res_energy(
    raw_blocks: Sequence[torch.Tensor],
    base_blocks: Sequence[torch.Tensor],
    valid_2d: torch.Tensor,
) -> list[list[float]]:
    """Zero-cost online per-head u2_max residual energy ``[B, H]`` on valid token pairs."""
    v2 = valid_2d.to(device=base_blocks[0].device, dtype=torch.bool)
    energies: list[list[float]] = []
    for raw_b, base_b in zip(raw_blocks, base_blocks, strict=True):
        ref_bf16 = raw_b.to(torch.bfloat16)
        err_h = (ref_bf16.float() - base_b.float())[:, v2].pow(2).mean(dim=-1)
        energies.append([float(x) for x in err_h.tolist()])
    return energies


@torch.no_grad()
def build_sparse_int4_head_cache(
    raw_blocks: Sequence[torch.Tensor],
    tier_24x16: Sequence[Sequence[int]],
    valid_2d: torch.Tensor,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Quantize ONLY tier-2 (INT4) heads per block, saving ~85% VRAM vs full 384-head INT4 cache."""
    v2 = valid_2d.to(device=raw_blocks[0].device, dtype=torch.bool)
    cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for bidx, (raw_b, row_tiers) in enumerate(zip(raw_blocks, tier_24x16, strict=True)):
        i4_heads = [h for h, t in enumerate(row_tiers) if t == TIER_INT4]
        if not i4_heads:
            continue
        idx_t = torch.tensor(i4_heads, device=raw_b.device, dtype=torch.long)
        sub_bf16 = raw_b.index_select(0, idx_t).to(torch.bfloat16)
        q_i4 = g52.quant_int_sym_any(sub_bf16.float(), 4, group_size=32, valid=v2[None]).to(torch.bfloat16)
        cache[bidx] = (idx_t, q_i4)
    return cache


def compute_exact_pcie_pct(
    *,
    total_active_bh_tiles: int,
    total_possible_bh_tiles: int,
    res_bits: float = RES_BPE_INT4,
) -> float:
    """Exact PCIe bandwidth as % of BF16 HostStack from active ``(block, head, tile)`` counts."""
    if total_possible_bh_tiles <= 0:
        return 0.0
    frac = total_active_bh_tiles / float(total_possible_bh_tiles)
    return round(100.0 * frac * (res_bits / BPE_BF16), 4)


# ------------------------------------------------------------------ Diffusion Patch & Runner


@contextlib.contextmanager
def patch_gate59_diffusion_arm(
    *,
    arm: Gate59DiffArm,
    cached_static: af3_diffusion.DiffusionStatic,
    u2_int4_cache: dict | None,
    int4_head_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] | None,
    tier_24x16: list[list[int]] | None,
    tier_counts: dict[str, int] | None,
    gpu_base_bpe: float,
    valid_2d: torch.Tensor,
    seq_mask: torch.Tensor,
    num_samples: int,
    perblock_keep_fracs: list[float] | None,
    telemetry: dict,
):
    """Patch AF3 Diffusion for Gate 59-A1 per-head tiering and 58-B3 completion arms (zero ``src/`` edits)."""
    orig_static = af3_diffusion.diffusion_static
    orig_head = af3_diffusion.diffusion_head
    orig_dtrans = af3_diffusion.diffusion_transformer

    v2 = valid_2d.to(dtype=torch.bool)
    n = v2.shape[0]
    vt_grid = g51.valid_tile_grid(v2, arm.tile_size)
    n_valid_tiles = int(vt_grid.sum().item())
    device = v2.device

    # Precompute per-block head index tensors for head_tiered arms.
    blk_u2_3d_idx: list[torch.Tensor | None] = []
    blk_u2_3d_cnt: list[int] = []
    if arm.kind == "head_tiered":
        assert tier_24x16 is not None
        for row_tiers in tier_24x16:
            h_3d = [h for h, t in enumerate(row_tiers) if t == TIER_U2_3D]
            blk_u2_3d_cnt.append(len(h_3d))
            blk_u2_3d_idx.append(torch.tensor(h_3d, device=device, dtype=torch.long) if h_3d else None)

    state: dict[str, object] = {
        "call_idx": 0,
        "prev_centroids": {},
        "tok_valid": None,
        "step_mode": "exact",  # "exact" | "base_only" | "masked_3d"
        "contact_3d_tiles": None,
    }
    low_sigma_spatial_fracs: list[float] = []
    low_sigma_slice_fracs: list[float] = []
    all_step_slice_fracs: list[float] = []
    total_active_bh_tiles = 0
    total_possible_bh_tiles = 0
    high_sigma_calls = 0
    low_sigma_calls = 0

    uses_3d = arm.kind in ("geom_3d", "head_tiered", "geom_3d_res", "geom_3d_perblock")

    def _wrapped_static(*args, **kwargs):
        return cached_static

    def _wrapped_head(p, positions_noisy, noise_level, batch, embeddings, *args, **kwargs):
        nonlocal high_sigma_calls, low_sigma_calls
        sigma = float(noise_level.item()) if isinstance(noise_level, torch.Tensor) else float(noise_level)
        cidx = int(state["call_idx"])
        state["call_idx"] = cidx + 1
        slot = 0 if positions_noisy.ndim == 4 else (cidx % max(1, num_samples))
        prev_map: dict[int, torch.Tensor] = state["prev_centroids"]  # type: ignore[assignment]

        if arm.kind == "control":
            state["step_mode"] = "exact"
            state["contact_3d_tiles"] = None
        elif arm.kind == "nores_all":
            high_sigma_calls += 1
            state["step_mode"] = "base_only"
            state["contact_3d_tiles"] = None
        else:
            if sigma > arm.sigma_cut:
                high_sigma_calls += 1
                state["step_mode"] = "base_only"
                state["contact_3d_tiles"] = None
            else:
                low_sigma_calls += 1
                if slot in prev_map and state["tok_valid"] is not None:
                    centroids = prev_map[slot]
                    tok_valid = state["tok_valid"]
                else:
                    centroids, tok_valid = g51.token_centroids_3d(
                        positions_noisy, batch["pred_dense_atom_mask"], seq_mask
                    )
                    state["tok_valid"] = tok_valid
                c3d = g51.compute_3d_contact_tile_mask(
                    centroids, tok_valid, r_cut=arm.r_cut, tile_size=arm.tile_size
                ) & vt_grid
                state["step_mode"] = "masked_3d"
                state["contact_3d_tiles"] = c3d

        denoised = orig_head(p, positions_noisy, noise_level, batch, embeddings, *args, **kwargs)
        if uses_3d:
            c_den, tv_den = g51.token_centroids_3d(denoised, batch["pred_dense_atom_mask"], seq_mask)
            prev_map[slot] = c_den.detach()
            state["tok_valid"] = tv_den
        state["contact_3d_tiles"] = None
        return denoised

    def _wrapped_dtrans(p, act, mask, single_cond, pair_cond, **kwargs):
        nonlocal total_active_bh_tiles, total_possible_bh_tiles
        mode = str(state["step_mode"])
        if mode == "exact":
            return orig_dtrans(p, act, mask, single_cond, pair_cond, **kwargs)

        assert u2_int4_cache is not None
        base_blocks: list[torch.Tensor] = u2_int4_cache["base_blocks"]
        restored_blocks: list[torch.Tensor] | None = u2_int4_cache["restored_blocks"]
        res_tiles: list[torch.Tensor] = u2_int4_cache["res_tiles"]
        num_head = int(kwargs.get("num_head", NUM_HEADS))
        num_blk = len(base_blocks)
        c3d = state["contact_3d_tiles"]

        shared_m2d: torch.Tensor | None = None
        c3d_count = 0
        if mode == "masked_3d" and arm.kind in ("geom_3d", "head_tiered"):
            assert isinstance(c3d, torch.Tensor)
            c3d_count = int(c3d.sum().item())
            shared_m2d = g51.expand_tile_mask(c3d, n, v2, arm.tile_size)

        call_active_bh_tiles = 0
        call_possible_bh_tiles = num_blk * num_head * n_valid_tiles

        def _iter_blocks():
            nonlocal call_active_bh_tiles
            for blk_idx, b_base in enumerate(base_blocks):
                i4_entry = None if int4_head_cache is None else int4_head_cache.get(blk_idx)

                if mode == "base_only" or restored_blocks is None:
                    # High-noise (or nores_all): 0 residual PCIe fetches; INT4 heads stay GPU-resident INT4!
                    if i4_entry is not None:
                        idx_i4, q_i4 = i4_entry
                        logits_blk = b_base.clone()
                        logits_blk.index_copy_(0, idx_i4, q_i4)
                    else:
                        logits_blk = b_base
                elif arm.kind == "geom_3d":
                    assert shared_m2d is not None
                    logits_blk = torch.where(shared_m2d[None], restored_blocks[blk_idx], b_base)
                    call_active_bh_tiles += num_head * c3d_count
                elif arm.kind == "head_tiered":
                    assert shared_m2d is not None
                    idx_3d = blk_u2_3d_idx[blk_idx]
                    n_3d_b = blk_u2_3d_cnt[blk_idx]
                    call_active_bh_tiles += n_3d_b * c3d_count
                    if i4_entry is None and idx_3d is None:
                        logits_blk = b_base
                    elif i4_entry is None and n_3d_b == num_head:
                        logits_blk = torch.where(shared_m2d[None], restored_blocks[blk_idx], b_base)
                    else:
                        logits_blk = b_base.clone()
                        if i4_entry is not None:
                            idx_i4, q_i4 = i4_entry
                            logits_blk.index_copy_(0, idx_i4, q_i4)
                        if idx_3d is not None:
                            rest_sub = restored_blocks[blk_idx].index_select(0, idx_3d)
                            base_sub = b_base.index_select(0, idx_3d)
                            logits_blk.index_copy_(0, idx_3d, torch.where(shared_m2d[None], rest_sub, base_sub))
                else:
                    # geom_3d_res (keep25) or geom_3d_perblock (perblock_keep35)
                    assert isinstance(c3d, torch.Tensor)
                    kf = (
                        perblock_keep_fracs[blk_idx]
                        if (arm.kind == "geom_3d_perblock" and perblock_keep_fracs is not None)
                        else arm.keep_frac
                    )
                    tmask = g58.select_3d_and_res_tiles(c3d, res_tiles[blk_idx], keep_frac=kf)
                    sel_cnt = int((tmask & vt_grid).sum().item())
                    call_active_bh_tiles += num_head * sel_cnt
                    m2d = g51.expand_tile_mask(tmask, n, v2, arm.tile_size)
                    logits_blk = torch.where(m2d[None], restored_blocks[blk_idx], b_base)

                yield blk_idx * num_head, (blk_idx + 1) * num_head, logits_blk

        new_kwargs = dict(kwargs)
        new_kwargs["pair_logits"] = None
        new_kwargs["pair_act"] = None
        new_kwargs["query_band_rows"] = None
        new_kwargs["pair_logit_blocks"] = _iter_blocks()
        out = orig_dtrans(p, act, mask, single_cond, pair_cond, **new_kwargs)

        total_active_bh_tiles += call_active_bh_tiles
        total_possible_bh_tiles += call_possible_bh_tiles
        slice_frac = call_active_bh_tiles / float(max(1, call_possible_bh_tiles))
        all_step_slice_fracs.append(slice_frac)
        if mode == "masked_3d":
            low_sigma_slice_fracs.append(slice_frac)
            assert isinstance(c3d, torch.Tensor)
            low_sigma_spatial_fracs.append(float(c3d.sum().item()) / float(max(1, n_valid_tiles)))
        return out

    af3_diffusion.diffusion_static = _wrapped_static
    af3_diffusion.diffusion_head = _wrapped_head
    af3_diffusion.diffusion_transformer = _wrapped_dtrans
    try:
        yield
    finally:
        af3_diffusion.diffusion_static = orig_static
        af3_diffusion.diffusion_head = orig_head
        af3_diffusion.diffusion_transformer = orig_dtrans

        if arm.kind == "control":
            eff_pcie_pct = 100.0
            res_bits = 0.0
        elif arm.kind == "nores_all":
            eff_pcie_pct = 0.0
            res_bits = 0.0
        else:
            res_bits = RES_BPE_INT4
            eff_pcie_pct = compute_exact_pcie_pct(
                total_active_bh_tiles=total_active_bh_tiles,
                total_possible_bh_tiles=total_possible_bh_tiles,
                res_bits=res_bits,
            )

        telemetry.update(
            {
                "kind": arm.kind,
                "tier_source": arm.tier_source,
                "sigma_cut": arm.sigma_cut,
                "r_cut": arm.r_cut,
                "keep_frac": arm.keep_frac,
                "high_sigma_calls": high_sigma_calls,
                "low_sigma_calls": low_sigma_calls,
                "n_valid_tiles": n_valid_tiles,
                "total_active_bh_tiles": total_active_bh_tiles,
                "total_possible_bh_tiles": total_possible_bh_tiles,
                "low_sigma_spatial_tile_frac_mean": (
                    round(statistics.mean(low_sigma_spatial_fracs), 5) if low_sigma_spatial_fracs else 0.0
                ),
                "low_sigma_slice_tile_frac_mean": (
                    round(statistics.mean(low_sigma_slice_fracs), 5) if low_sigma_slice_fracs else 0.0
                ),
                "all_steps_slice_tile_frac_mean": (
                    round(statistics.mean(all_step_slice_fracs), 5) if all_step_slice_fracs else 0.0
                ),
                "gpu_base_bits_per_entry": round(gpu_base_bpe, 7),
                "host_res_bits_per_entry": res_bits,
                "eff_pcie_vs_bf16_pct": eff_pcie_pct,
                "tier_counts": tier_counts,
                "perblock_keep_fracs": (
                    [round(x, 4) for x in perblock_keep_fracs]
                    if (arm.kind == "geom_3d_perblock" and perblock_keep_fracs is not None)
                    else None
                ),
            }
        )


def _fold_and_score_gate59_arm(
    *,
    model: Model,
    batch: dict,
    trunk_cache: dict,
    u2_int4_cache: dict | None,
    int4_head_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] | None,
    tier_24x16: list[list[int]] | None,
    tier_counts: dict[str, int] | None,
    gpu_base_bpe: float,
    valid_2d: torch.Tensor,
    seq_mask: torch.Tensor,
    bucket: int,
    run_bucket: int,
    draws: dict,
    features_sha256: str | None,
    arm: Gate59DiffArm,
    perblock_keep_fracs: list[float] | None,
    tid: str,
    spec: dict[str, str],
    seed: int,
    num_samples: int,
    num_steps: int,
    out_dir: Path,
    repo: Path,
    data: Path,
    monlib: Path | None,
    monlib_sha: str | None,
) -> dict:
    """Run one Diffusion arm from cached clean BF16 trunk and score structures + CCP4 geometry."""
    af3_repo = repo / "benchmarks-models/alphafold3"
    af3_py = af3_repo / ".venv/bin/python"
    usalign = data / "tools/USalign/USalign"
    bundle = data / spec["bundle"]
    fold_input = data / spec["fold_input"]
    targets_tsv = data / spec["targets_tsv"]

    arm_dir = out_dir / f"{tid}_seed{seed}" / arm.name
    prog_dir = arm_dir / "streamfold" / tid
    raw_dir = prog_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_npz = raw_dir / f"{spec['name']}_seed-{seed}_output.npz"

    device = batch["seq_mask"].device
    telemetry: dict = {}

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    with patch_gate59_diffusion_arm(
        arm=arm,
        cached_static=trunk_cache["static"],
        u2_int4_cache=u2_int4_cache,
        int4_head_cache=int4_head_cache,
        tier_24x16=tier_24x16,
        tier_counts=tier_counts,
        gpu_base_bpe=gpu_base_bpe,
        valid_2d=valid_2d,
        seq_mask=seq_mask,
        num_samples=num_samples,
        perblock_keep_fracs=perblock_keep_fracs,
        telemetry=telemetry,
    ):
        outputs = g51.run_diffusion_and_heads_from_cache(
            model,
            batch,
            trunk_cache,
            num_samples=num_samples,
            num_steps=num_steps,
            draws=draws,
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = round(time.perf_counter() - t0, 2)
    peak_alloc = round(torch.cuda.max_memory_allocated(device) / GIB, 3) if device.type == "cuda" else 0.0
    peak_res = round(torch.cuda.max_memory_reserved(device) / GIB, 3) if device.type == "cuda" else 0.0

    arrays = output_arrays(outputs, run_bucket, bucket, model.params.identifier)
    save_outputs(out_npz, arrays)
    pos_key = "diffusion_samples/atom_positions"
    pos_finite = bool(np.isfinite(arrays[pos_key]).all()) if pos_key in arrays else True
    meta_sidecar = {
        "fold_input_sha256": hashlib.sha256(fold_input.read_bytes()).hexdigest(),
        "seed": seed,
        "bucket": bucket,
        "positions_finite": pos_finite,
        "arm": arm.name,
        "wall_s": wall_s,
    }
    if features_sha256:
        meta_sidecar["features_sha256"] = features_sha256
    out_npz.with_suffix(".json").write_text(json.dumps(meta_sidecar, indent=2) + "\n", encoding="utf-8")
    del outputs, arrays
    if device.type == "cuda":
        torch.cuda.empty_cache()

    t_score0 = time.perf_counter()
    (prog_dir / "job.txt").write_text(f"slurm_job={os.environ.get('SLURM_JOB_ID', 'local')}\n", encoding="utf-8")
    cpu_env = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(af3_repo / "src"),
        "JAX_PLATFORMS": "cpu",
        "CUDA_VISIBLE_DEVICES": "",
    }
    _run_cmd(
        [
            str(af3_py),
            str(repo / "benchmarks/fuse/write_mmcif.py"),
            "--af3-repo",
            str(af3_repo),
            "--fold-input",
            str(fold_input),
            "--features",
            str(bundle),
            "--results",
            str(raw_dir),
            "--output-dir",
            str(prog_dir),
            "--seeds",
            str(seed),
        ],
        cwd=repo,
        env=cpu_env,
        log=arm_dir / "write.log",
    )
    acc_csv = arm_dir / "accuracy.csv"
    single_tsv = arm_dir / f"{tid}.tsv"
    matched = [
        ln for ln in targets_tsv.read_text(encoding="utf-8").splitlines() if ln.split() and ln.split()[0] == tid
    ]
    if not matched:
        raise RuntimeError(f"target {tid} not found in {targets_tsv}")
    single_tsv.write_text("\n".join(matched) + "\n", encoding="utf-8")
    _run_cmd(
        [
            str(af3_py),
            str(repo / "benchmarks/accuracy/score_structures.py"),
            "--root",
            str(arm_dir),
            "--targets",
            str(single_tsv),
            "--programs",
            "streamfold",
            "--residue-match",
            "align",
            "--reference-numbering",
            "label",
            "--usalign",
            str(usalign),
            "--csv",
            str(acc_csv),
            "--all-samples",
        ],
        cwd=repo,
        env=cpu_env,
        log=arm_dir / "score.log",
    )
    rows = _read_accuracy_csv(acc_csv)
    geom = None
    geom_error = None
    if monlib is not None and monlib.is_dir():
        try:
            geom = _score_geometry_rows(
                rows, repo=repo, data=data, monlib=monlib, monlib_sha=monlib_sha, out_dir=arm_dir
            )
        except RuntimeError as exc:
            lines = [ln for ln in str(exc).splitlines() if ln.strip()]
            geom_error = lines[-1] if lines else str(exc)
    score_wall_s = round(time.perf_counter() - t_score0, 2)

    top = next((r for r in rows if r["top_ranked"]), rows[0])
    geom_summary = None
    if geom:
        clashes = [geom[r["sample"]]["atom_pair_clashes"]["affected"] for r in rows]
        bonds = [geom[r["sample"]]["bond_distance_outliers"]["affected"] for r in rows]
        angles = [geom[r["sample"]]["bond_angle_outliers"]["affected"] for r in rows]
        geom_summary = {
            "mean_clashes": round(statistics.mean(clashes), 2),
            "max_clashes": max(clashes),
            "max_bond_outliers": max(bonds),
            "max_angle_outliers": max(angles),
            "per_sample": geom,
        }
    return {
        "arm": arm.name,
        "wall_s": wall_s,
        "score_wall_s": score_wall_s,
        "peak_allocated_gib": peak_alloc,
        "peak_reserved_gib": peak_res,
        "positions_finite": pos_finite,
        "top_sample_index": top["sample"],
        "top_tm_score": top["tm_score"],
        "mean_tm_score": round(statistics.mean(r["tm_score"] for r in rows), 5),
        "top_lddt": top["lddt"],
        "mean_lddt": round(statistics.mean(r["lddt"] for r in rows), 5),
        "top_ranking_score": top["ranking_score"],
        "samples": rows,
        "geometry": geom_summary,
        "geometry_error": geom_error,
        "telemetry": telemetry,
    }


def _compute_arm_delta(rec: dict, ref: dict) -> dict:
    delta: dict[str, object] = {
        "d_top_tm": round(float(rec["top_tm_score"]) - float(ref["top_tm_score"]), 5),
        "d_mean_tm": round(float(rec["mean_tm_score"]) - float(ref["mean_tm_score"]), 5),
        "d_top_lddt": round(float(rec["top_lddt"]) - float(ref["top_lddt"]), 5),
        "d_mean_lddt": round(float(rec["mean_lddt"]) - float(ref["mean_lddt"]), 5),
        "d_top_rank_conf": round(float(rec["top_ranking_score"]) - float(ref["top_ranking_score"]), 5),
    }
    g_rec = rec.get("geometry")
    g_ref = ref.get("geometry")
    if isinstance(g_rec, dict) and isinstance(g_ref, dict) and "mean_clashes" in g_rec and "mean_clashes" in g_ref:
        delta["d_mean_clashes"] = round(float(g_rec["mean_clashes"]) - float(g_ref["mean_clashes"]), 2)
    ref_pcie = float(ref["telemetry"]["eff_pcie_vs_bf16_pct"])
    rec_pcie = float(rec["telemetry"]["eff_pcie_vs_bf16_pct"])
    if ref_pcie > 0.0 and rec_pcie > 0.0:
        delta["pcie_cut_x"] = round(ref_pcie / rec_pcie, 3)
    return delta


def _refresh_target_deltas(t_rec: dict) -> None:
    """Recompute deltas against both ``control_bf16`` and ``u2max_3d_r12_t16_base`` for all finished arms."""
    arms_done: dict[str, dict] = t_rec["arms"]
    d_ctrl: dict[str, dict] = {}
    d_base: dict[str, dict] = {}
    if "control_bf16" in arms_done:
        ctrl = arms_done["control_bf16"]
        for name, rec in arms_done.items():
            if name != "control_bf16":
                d_ctrl[name] = _compute_arm_delta(rec, ctrl)
    if "u2max_3d_r12_t16_base" in arms_done:
        base = arms_done["u2max_3d_r12_t16_base"]
        for name, rec in arms_done.items():
            if name != "u2max_3d_r12_t16_base":
                d_base[name] = _compute_arm_delta(rec, base)
    t_rec["deltas_vs_control"] = d_ctrl
    t_rec["deltas_vs_base"] = d_base


# ------------------------------------------------------------------ CPU Dry-Run


def run_dry(args: argparse.Namespace, commit: str) -> int:
    """Exercise calibration loading, tier builders, anti-leakage guard, PCIe math, and strict JSON on CPU."""
    if args.cal_json.is_file():
        cal = load_7nu0_head_calibration(args.cal_json)
        cal_source = "file"
        l1_blk_weights = load_l1_block_sensitivity_in_sample(args.cal_json)
    else:
        g_syn = torch.Generator(device="cpu").manual_seed(5901)
        cal = {
            "cal_source_target": "7NU0",
            "cal_json_path": str(args.cal_json),
            "cal_json_sha256": "synthetic_fallback",
            "scores_24x16": torch.rand((NUM_BLOCKS, NUM_HEADS), generator=g_syn).tolist(),
        }
        cal_source = "synthetic_fallback"
        l1_blk_weights = [float(i + 1) for i in range(NUM_BLOCKS)]

    # 1. Verify exact tier counts & GPU base bpe for all calibrated + random arms
    scores_7nu0 = cal["scores_24x16"]
    _, cnt_top30, _, bpe_top30 = build_head_tier_masks(scores_7nu0, n_int4=0, n_u2_3d=round(0.30 * TOTAL_SLICES))
    _, cnt_top20, _, bpe_top20 = build_head_tier_masks(scores_7nu0, n_int4=0, n_u2_3d=round(0.20 * TOTAL_SLICES))
    tier_hero, cnt_hero, pb_hero, bpe_hero = build_head_tier_masks(
        scores_7nu0,
        n_int4=round(0.15 * TOTAL_SLICES),
        n_u2_3d=round(0.30 * TOTAL_SLICES) - round(0.15 * TOTAL_SLICES),
    )
    assert cnt_top30 == {"int4": 0, "u2_3d": 115, "u2_only": 269, "total": 384}, cnt_top30
    assert cnt_top20 == {"int4": 0, "u2_3d": 77, "u2_only": 307, "total": 384}, cnt_top20
    assert cnt_hero == {"int4": 58, "u2_3d": 57, "u2_only": 269, "total": 384}, cnt_hero
    assert math.isclose(bpe_hero, 3.2265625, rel_tol=0.0, abs_tol=1e-12), bpe_hero

    rand_t1, cnt_rand, _, bpe_rand = build_random_head_mask(seed=args.seed)
    rand_t2, _, _, _ = build_random_head_mask(seed=args.seed)
    assert rand_t1 == rand_t2, "build_random_head_mask is not deterministic"
    assert cnt_rand == {"int4": 0, "u2_3d": 115, "u2_only": 269, "total": 384}, cnt_rand

    # 2. Verify hard anti-leakage guard rejects all out-of-sample arms on 7NU0
    anti_leakage_checked: dict[str, bool] = {}
    for arm_name in ("head_cal_tier_int4_15_3d_15", "head_online_top30_3d_t16", "head_rand30_3d_t16"):
        raised = False
        try:
            validate_no_calibration_leakage("7NU0", [arm_name])
        except ValueError:
            raised = True
        if not raised:
            raise RuntimeError(f"anti-leakage guard failed to reject {arm_name} on 7NU0")
        anti_leakage_checked[arm_name] = True
    validate_no_calibration_leakage("R2", list(GATE59_DIFF_ARMS))
    validate_no_calibration_leakage("L1", list(GATE59_DIFF_ARMS))

    # 3. Verify synthetic quant pack + online head energy + sparse INT4 head cache + PCIe math
    g = torch.Generator(device="cpu").manual_seed(5902)
    raw = [torch.randn((4, NUM_HEADS, 64, 64), generator=g, dtype=torch.bfloat16) for _ in range(6)]
    raw_24 = g58_diff._flatten_24_blocks(raw)
    v2 = (torch.arange(64) < 56)[:, None] & (torch.arange(64) < 56)[None, :]
    pack = g58_diff.build_quant_pack_cache(raw, v2, base_fmt="u2_max_1x32", res_fmt="int4_1x32")
    online_energy = compute_head_u2_res_energy(raw_24, pack["base_blocks"], v2)
    _, cnt_online, _, _ = build_head_tier_masks(online_energy, n_int4=0, n_u2_3d=115)
    assert cnt_online == {"int4": 0, "u2_3d": 115, "u2_only": 269, "total": 384}

    i4_sparse = build_sparse_int4_head_cache(raw_24, tier_hero, v2)
    i4_cached_heads = sum(int(idx.numel()) for idx, _ in i4_sparse.values())
    assert i4_cached_heads == 58, f"expected 58 cached INT4 heads, got {i4_cached_heads}"

    # Verify exact PCIe math for L1-like 11.9% 3D contact fraction over 68/200 low-noise steps
    n_vt = 1000
    c3d_tiles = 119
    possible_200 = 200 * TOTAL_SLICES * n_vt
    pcie_base = compute_exact_pcie_pct(
        total_active_bh_tiles=68 * TOTAL_SLICES * c3d_tiles, total_possible_bh_tiles=possible_200
    )
    pcie_top30 = compute_exact_pcie_pct(
        total_active_bh_tiles=68 * 115 * c3d_tiles, total_possible_bh_tiles=possible_200
    )
    pcie_top20 = compute_exact_pcie_pct(
        total_active_bh_tiles=68 * 77 * c3d_tiles, total_possible_bh_tiles=possible_200
    )
    pcie_hero = compute_exact_pcie_pct(
        total_active_bh_tiles=68 * 57 * c3d_tiles, total_possible_bh_tiles=possible_200
    )
    pb_keep35 = g58.compute_perblock_keep_fracs(l1_blk_weights, 0.35, min_frac=0.05, max_frac=1.0)

    payload = {
        "gate": "gate59_a1_diff_heads",
        "mode": "dry-run",
        "commit": commit,
        "cal_source_mode": cal_source,
        "cal_source_target": cal["cal_source_target"],
        "cal_json_path": cal["cal_json_path"],
        "cal_json_sha256": cal["cal_json_sha256"],
        "thread_audit": g58.thread_audit(),
        "arms_catalog": list(GATE59_DIFF_ARMS.keys()),
        "dry_checks": {
            "anti_leakage_guard_rejected_7nu0": anti_leakage_checked,
            "tier_counts": {
                "head_cal_top30_3d_t16": cnt_top30,
                "head_cal_top20_3d_t16": cnt_top20,
                "head_cal_tier_int4_15_3d_15": cnt_hero,
                "head_online_top30_3d_t16": cnt_online,
                "head_rand30_3d_t16": cnt_rand,
            },
            "gpu_base_bpe": {
                "head_cal_top30_3d_t16": bpe_top30,
                "head_cal_top20_3d_t16": bpe_top20,
                "head_cal_tier_int4_15_3d_15": bpe_hero,
                "head_rand30_3d_t16": bpe_rand,
            },
            "hero_per_block_counts": pb_hero,
            "hero_blocks_with_int4": sum(1 for row in pb_hero if row["int4"] > 0),
            "hero_blocks_with_u2_3d": sum(1 for row in pb_hero if row["u2_3d"] > 0),
            "hero_blocks_all_3_tiers": sum(
                1 for row in pb_hero if row["int4"] > 0 and row["u2_3d"] > 0 and row["u2_only"] > 0
            ),
            "sparse_int4_cached_heads": i4_cached_heads,
            "pcie_math_check_pct": {
                "uniform_base": pcie_base,
                "top30": pcie_top30,
                "top20": pcie_top20,
                "tier_int4_15_3d_15": pcie_hero,
                "hero_cut_vs_base_x": round(pcie_base / max(pcie_hero, 1e-9), 3),
            },
            "l1_perblock_keep35_mean": round(statistics.mean(pb_keep35), 6),
        },
    }
    atomic_write_json(args.out_json, payload)
    print(f"[Gate 59-A1 diff heads dry-run] ok -> {args.out_json}")
    return 0


# ------------------------------------------------------------------ CLI Main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("run", "dry-run"), default="run")
    ap.add_argument("--targets", type=str, default=DEFAULT_TARGETS)
    ap.add_argument("--arms", type=str, default=None)
    ap.add_argument("--cal-json", type=Path, default=DEFAULT_CAL_JSON)
    ap.add_argument("--data", type=Path, default=Path("/mnt/fuse4_data/tae"))
    ap.add_argument("--weights", type=Path, default=Path("/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst"))
    ap.add_argument("--monlib", type=Path, default=Path("/mnt/fuse4_data/tae/runs/output/bf16_pair_016_geometry/monomers"))
    ap.add_argument("--monlib-sha256", default="5d8548eb9ad8d57650044c1a2b907ba918d87b06b0b75fb9de37cd24bd4c8e9c")
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--num-recycles", type=int, default=10)
    ap.add_argument("--num-samples", type=int, default=5)
    ap.add_argument("--num-steps", type=int, default=200)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/gate59_diff_heads"))
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--unclean", action="store_true")
    args = ap.parse_args(argv)

    commit, dirty = _repo_clean_state()
    if args.mode == "dry-run":
        return run_dry(args, commit)
    if dirty and not args.unclean:
        raise SystemExit(f"STOP RULE #1: refusing dirty repo at {commit}; commit cleanly or pass --unclean")

    targets = [x.strip() for x in args.targets.replace(":", ",").split(",") if x.strip()]
    if not targets:
        raise ValueError("--targets must name at least one target")
    for tid in targets:
        if tid not in g58.GATE58_AF3_TARGETS:
            raise ValueError(f"unknown target {tid!r}; choices: {sorted(g58.GATE58_AF3_TARGETS)}")

    requested_arms: list[str] | None = None
    if args.arms is not None:
        requested_arms = [x.strip() for x in args.arms.replace(":", ",").split(",") if x.strip()]
        for aname in requested_arms:
            if aname not in GATE59_DIFF_ARMS:
                raise ValueError(f"unknown arm {aname!r}; choices: {list(GATE59_DIFF_ARMS)}")

    # Resolve per-target arm lists and enforce anti-leakage guard upfront before loading weights.
    target_arms: dict[str, list[str]] = {}
    for tid in targets:
        if requested_arms is None:
            names = [k for k, v in GATE59_DIFF_ARMS.items() if (not v.l1_only) or (tid == "L1")]
        else:
            names = [k for k in requested_arms if (not GATE59_DIFF_ARMS[k].l1_only) or (tid == "L1")]
            if not names:
                raise ValueError(f"no eligible arms for target {tid!r} from --arms={args.arms!r}")
        validate_no_calibration_leakage(tid, names)
        target_arms[tid] = names

    cal = load_7nu0_head_calibration(args.cal_json)
    scores_7nu0 = cal["scores_24x16"]
    needs_l1_perblock = "L1" in target_arms and "u2max_3d_perblock_keep35" in target_arms["L1"]
    l1_perblock_weights = load_l1_block_sensitivity_in_sample(args.cal_json) if needs_l1_perblock else None

    # Prebuild frozen 7NU0-calibrated & deterministic-random tier grids once.
    prebuilt_tiers: dict[str, tuple[list[list[int]], dict[str, int], list[dict[str, int]], float]] = {}
    for aname, arm in GATE59_DIFF_ARMS.items():
        if arm.tier_source == "cal_7nu0":
            prebuilt_tiers[aname] = build_head_tier_masks(
                scores_7nu0, n_int4=arm.n_int4, n_u2_3d=arm.n_u2_3d
            )
        elif arm.tier_source == "random":
            prebuilt_tiers[aname] = build_random_head_mask(
                NUM_BLOCKS, NUM_HEADS, n_u2_3d=arm.n_u2_3d, seed=args.seed
            )

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, object] = {
        "gate": "gate59_a1_diff_heads",
        "mode": "run",
        "commit": commit,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "sf_card_bus": os.environ.get("SF_CARD_BUS"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_name": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "allocator": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "thread_audit": g58.thread_audit(),
        "seed": args.seed,
        "num_recycles": args.num_recycles,
        "num_samples": args.num_samples,
        "num_steps": args.num_steps,
        "cal_source_target": cal["cal_source_target"],
        "cal_json_path": cal["cal_json_path"],
        "cal_json_sha256": cal["cal_json_sha256"],
        "cal_hero_per_block_counts": prebuilt_tiers["head_cal_tier_int4_15_3d_15"][2],
        "targets": {},
    }

    t_load = time.perf_counter()
    params = load_official_params(args.weights).to(device=device)
    print(f"[Gate 59-A1] loaded AF3 weights in {time.perf_counter() - t_load:.2f}s", flush=True)
    fast_pol = FastPolicy(dtype=torch.bfloat16, backend="triton")
    model = Model(params, config=OfficialAF3Config(), policy=PrecisionPolicy("official"), fast_policy=fast_pol)
    monlib = args.monlib if args.monlib.is_dir() else None
    if "L1" in targets and monlib is None:
        raise RuntimeError(f"STOP RULE #3: CCP4 monlib directory missing for L1: {args.monlib}")

    for tid in targets:
        spec = g58.GATE58_AF3_TARGETS[tid]
        arms_for_tid = target_arms[tid]
        batch_path = args.data / spec["bundle"] / spec["batch_tpl"].format(seed=args.seed)
        raw_payload = load_af3_batch(batch_path)
        padded_arrays, bucket, run_b, draws = padded_batch(raw_payload["batch"])
        batch = batch_from_arrays(padded_arrays, device=device)
        seq_mask = batch["seq_mask"].to(torch.bool)
        valid_2d = seq_mask[:, None] & seq_mask[None, :]
        n_v = int(seq_mask.sum().item())

        t_tr0 = time.perf_counter()
        trunk_cache = g51.run_cached_trunk_once(model, batch, num_recycles=args.num_recycles, seed=args.seed)
        trunk_s = round(time.perf_counter() - t_tr0, 2)
        print(f"[Gate 59-A1 {tid} N={n_v} bucket={bucket}] cached clean BF16 trunk in {trunk_s}s", flush=True)

        assert trunk_cache["static"].token_pair_logits is not None
        raw_blocks = g58_diff._flatten_24_blocks(trunk_cache["static"].token_pair_logits)

        t_rec: dict[str, object] = {
            "target": tid,
            "batch": str(batch_path),
            "valid_tokens": n_v,
            "bucket": int(seq_mask.shape[0]),
            "cached_trunk_s": trunk_s,
            "u2max_int4_level2": None,
            "arms": {},
            "deltas_vs_control": {},
            "deltas_vs_base": {},
        }
        payload["targets"][tid] = t_rec  # type: ignore[index]

        u2_int4_cache: dict | None = None
        int4_head_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None
        online_tier_pack: tuple[list[list[int]], dict[str, int], list[dict[str, int]], float] | None = None
        pb_keep35: list[float] | None = None

        try:
            # Run control_bf16 FIRST before building packed caches so VRAM peak is uninflated.
            if "control_bf16" in arms_for_tid:
                ctrl_rec = _fold_and_score_gate59_arm(
                    model=model,
                    batch=batch,
                    trunk_cache=trunk_cache,
                    u2_int4_cache=None,
                    int4_head_cache=None,
                    tier_24x16=None,
                    tier_counts=None,
                    gpu_base_bpe=BPE_BF16,
                    valid_2d=valid_2d,
                    seq_mask=seq_mask,
                    bucket=bucket,
                    run_bucket=run_b,
                    draws=draws,
                    features_sha256=raw_payload.get("features_sha256"),
                    arm=GATE59_DIFF_ARMS["control_bf16"],
                    perblock_keep_fracs=None,
                    tid=tid,
                    spec=spec,
                    seed=args.seed,
                    num_samples=args.num_samples,
                    num_steps=args.num_steps,
                    out_dir=args.out_dir,
                    repo=args.repo,
                    data=args.data,
                    monlib=monlib,
                    monlib_sha=args.monlib_sha256,
                )
                gm_ctrl = ctrl_rec.get("geometry") or {}
                if tid == "L1" and "max_bond_outliers" not in gm_ctrl:
                    raise RuntimeError(
                        f"STOP RULE #3: CCP4 geometry failed/skipped on L1 control_bf16: {ctrl_rec.get('geometry_error')}"
                    )
                t_rec["arms"]["control_bf16"] = ctrl_rec  # type: ignore[index]
                print(
                    f"[Gate 59-A1 {tid} control_bf16                ] fold={ctrl_rec['wall_s']}s "
                    f"score={ctrl_rec['score_wall_s']}s peak={ctrl_rec['peak_allocated_gib']:.2f}/"
                    f"{ctrl_rec['peak_reserved_gib']:.2f}GiB topTM={ctrl_rec['top_tm_score']:.4f} "
                    f"mTM={ctrl_rec['mean_tm_score']:.4f} mLDDT={ctrl_rec['mean_lddt']:.4f} "
                    f"conf={ctrl_rec['top_ranking_score']:.4f}",
                    flush=True,
                )
                atomic_write_json(args.out_json, payload)

            non_control_arms = [a for a in arms_for_tid if a != "control_bf16"]
            if non_control_arms:
                u2_int4_cache = g58_diff.build_quant_pack_cache(
                    trunk_cache["static"].token_pair_logits,
                    valid_2d,
                    base_fmt="u2_max_1x32",
                    res_fmt="int4_1x32",
                )
                t_rec["u2max_int4_level2"] = {
                    "base_rel_l2": u2_int4_cache["level2_base_rel_l2"],
                    "restored_rel_l2": u2_int4_cache["level2_restored_rel_l2"],
                }

                if "head_online_top30_3d_t16" in non_control_arms:
                    online_energy = compute_head_u2_res_energy(raw_blocks, u2_int4_cache["base_blocks"], valid_2d)
                    arm_on = GATE59_DIFF_ARMS["head_online_top30_3d_t16"]
                    online_tier_pack = build_head_tier_masks(
                        online_energy, n_int4=arm_on.n_int4, n_u2_3d=arm_on.n_u2_3d
                    )

                if "head_cal_tier_int4_15_3d_15" in non_control_arms:
                    hero_tiers = prebuilt_tiers["head_cal_tier_int4_15_3d_15"][0]
                    int4_head_cache = build_sparse_int4_head_cache(raw_blocks, hero_tiers, valid_2d)

                if tid == "L1" and "u2max_3d_perblock_keep35" in non_control_arms:
                    assert l1_perblock_weights is not None
                    pb_keep35 = g58.compute_perblock_keep_fracs(
                        l1_perblock_weights, 0.35, min_frac=0.05, max_frac=1.0
                    )

            for aname in non_control_arms:
                arm = GATE59_DIFF_ARMS[aname]
                tier_grid: list[list[int]] | None = None
                tier_counts: dict[str, int] | None = None
                gpu_base_bpe = BPE_U2_MAX
                arm_i4_cache = None

                if arm.kind == "head_tiered":
                    if arm.tier_source == "online_res_energy":
                        assert online_tier_pack is not None
                        tier_grid, tier_counts, _, gpu_base_bpe = online_tier_pack
                    else:
                        tier_grid, tier_counts, _, gpu_base_bpe = prebuilt_tiers[aname]
                    if arm.n_int4 > 0:
                        arm_i4_cache = int4_head_cache

                rec = _fold_and_score_gate59_arm(
                    model=model,
                    batch=batch,
                    trunk_cache=trunk_cache,
                    u2_int4_cache=u2_int4_cache,
                    int4_head_cache=arm_i4_cache,
                    tier_24x16=tier_grid,
                    tier_counts=tier_counts,
                    gpu_base_bpe=gpu_base_bpe,
                    valid_2d=valid_2d,
                    seq_mask=seq_mask,
                    bucket=bucket,
                    run_bucket=run_b,
                    draws=draws,
                    features_sha256=raw_payload.get("features_sha256"),
                    arm=arm,
                    perblock_keep_fracs=pb_keep35 if arm.kind == "geom_3d_perblock" else None,
                    tid=tid,
                    spec=spec,
                    seed=args.seed,
                    num_samples=args.num_samples,
                    num_steps=args.num_steps,
                    out_dir=args.out_dir,
                    repo=args.repo,
                    data=args.data,
                    monlib=monlib,
                    monlib_sha=args.monlib_sha256,
                )

                if arm.kind == "geom_3d_perblock":
                    rec["telemetry"]["calibration_scope"] = "in_sample_58b3_completion"
                    rec["telemetry"]["perblock_weights_source"] = "oracle_le2_attn_mse"
                elif arm.tier_source == "cal_7nu0":
                    rec["telemetry"]["calibration_scope"] = "out_of_sample_frozen_7nu0"
                    rec["telemetry"]["cal_source_target"] = "7NU0"
                elif arm.tier_source == "online_res_energy":
                    rec["telemetry"]["calibration_scope"] = "zero_cal_online"
                elif arm.tier_source == "random":
                    rec["telemetry"]["calibration_scope"] = "matched_budget_random_neg_control"

                t_rec["arms"][aname] = rec  # type: ignore[index]
                _refresh_target_deltas(t_rec)
                arms_done: dict[str, dict] = t_rec["arms"]  # type: ignore[assignment]

                gm = rec.get("geometry") or {}
                if tid == "L1" and "max_bond_outliers" not in gm:
                    raise RuntimeError(
                        f"STOP RULE #3: CCP4 geometry failed/skipped on L1 {aname}: {rec.get('geometry_error')}"
                    )
                g_str = (
                    f" clashes={gm['mean_clashes']:.1f} bond={gm['max_bond_outliers']} ang={gm['max_angle_outliers']}"
                    if "mean_clashes" in gm
                    else ""
                )
                print(
                    f"[Gate 59-A1 {tid} {aname:28s}] fold={rec['wall_s']}s score={rec['score_wall_s']}s "
                    f"topTM={rec['top_tm_score']:.4f} mTM={rec['mean_tm_score']:.4f} "
                    f"mLDDT={rec['mean_lddt']:.4f} conf={rec['top_ranking_score']:.4f} "
                    f"bpe={rec['telemetry']['gpu_base_bits_per_entry']:.3f} "
                    f"pcie={rec['telemetry']['eff_pcie_vs_bf16_pct']:.3f}%{g_str}",
                    flush=True,
                )
                atomic_write_json(args.out_json, payload)

                # Stop Rule #2: positive-failure negative control must degrade strongly.
                if aname == "l_u2max_all200_nores":
                    if tid == "L1":
                        n_bond = int(gm.get("max_bond_outliers", -1))
                        if n_bond < 100:
                            raise RuntimeError(
                                f"STOP RULE #2: negative control l_u2max_all200_nores on L1 had "
                                f"max_bond_outliers={n_bond} (< 100) — quantization hook did not fire properly!"
                            )
                    elif tid == "R2" and "control_bf16" in arms_done:
                        ctrl_lddt = float(arms_done["control_bf16"]["mean_lddt"])
                        neg_lddt = float(rec["mean_lddt"])
                        if neg_lddt > ctrl_lddt - 0.010:
                            raise RuntimeError(
                                f"STOP RULE #2: negative control l_u2max_all200_nores on R2 had "
                                f"mLDDT={neg_lddt:.4f} vs control={ctrl_lddt:.4f} (drop < 0.010) — hook did not fire!"
                            )
        finally:
            del u2_int4_cache, int4_head_cache, trunk_cache, raw_blocks, batch, padded_arrays, raw_payload
            if device.type == "cuda":
                torch.cuda.empty_cache()

    print(f"\n=== Gate 59-A1 Diffusion 384-Head Tiering DONE: wrote {args.out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
