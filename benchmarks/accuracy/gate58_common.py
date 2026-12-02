"""Shared pure-PyTorch helpers for Gate 58 (Empirical Motivation & Trajectory-Adaptive Split-Mantissa).

Provides:
- Target specs for AF3 motivation and Level-3 sweeps (7NU0, R2, L1, 7suc, 9rvy, 9lay).
- Exact 5-window ``t_hat`` noise classification matching AF3 & Boltz-2 200-step schedules.
- Row-banded AF3 distogram ``P(d_ij <= threshold)`` contact probabilities (``<= 12 A`` = exact first 32/64 bins).
- Scale-invariant causal Trunk temporal SNR knee trigger ``rho(r) = delta_z(r) / delta_z(1) < 0.45``.
- Per-recycle Trunk spatial tile selectors (``dgram12_union_res``, ``dgram12_only``, ``res_only``, ``rand``, ``mag``).
- Diffusion 5-selector curve tile selectors (``random``, ``mag_abs_L``, ``seq_diag``, ``geom_3d``, ``geom_3d_x_res``).
- Per-block residual-scale computation & matched-mean water-filling block budget allocation.
- Power-law ``f(N) = c * N^{-alpha}`` fit for ``O(1/N)`` 3D-contact scaling.
"""

from __future__ import annotations

import math
import os
import statistics
from collections.abc import Sequence

import torch
import torch.nn.functional as F

from benchmarks.accuracy import gate51_mx_decdec_diff_probe as g51
from benchmarks.accuracy import gate52_split_mantissa_probe as g52
from benchmarks.accuracy.gate50_full_blackwell_mx_probe import TARGET_SPECS as G50_TARGET_SPECS
from benchmarks.accuracy.pair_outlier_precision_probe import quant_mxfp4
from src.kernels.primitives import full_float32_matmul, linear
from src.models.af3.heads import CONTACT_EPSILON, distogram_bin_edges
from src.models.af3.weights import ParamScope

DEFAULT_TILE_SIZE = 16
Z_ROW_CHUNK = 512

# Exact 5 denoising noise windows (t_hat in Angstroms) covering the 200-step AF3 & Boltz-2 schedules.
# Boundaries are half-open (lo, hi] except "gt32" > 32.0 and "le2" <= 2.0.
T_HAT_WINDOWS: tuple[tuple[str, float, float], ...] = (
    ("gt32", 32.0, math.inf),
    ("16_32", 16.0, 32.0),
    ("8_16", 8.0, 16.0),
    ("2_8", 2.0, 8.0),
    ("le2", 0.0, 2.0),
)

# Effective bits per entry (including 1x32 scale metadata) for Gate 58 Diffusion Pareto analysis.
DIFF_BASE_BITS: dict[str, float] = {
    "exact": 16.0,
    "int2_1x32": 2.5,  # 2b symmetric mid-riser {-1.5, -0.5, +0.5, +1.5} + 16b FP16 scale/32
    "u2_max_1x32": 3.0,  # 2b codes + (16b hi + 16b step)/32
    "mxfp4_1x32": 4.25,  # 4b E2M1 + 8b UE8M0/32
    "int4_1x32": 4.5,  # 4b INT4 + 16b FP16/32
}

DIFF_RES_BITS: dict[str, float] = {
    "none": 0.0,
    "int4_1x32": 4.5,  # 4b INT4 + 16b FP16/32
    "bf16": 16.0,  # full BF16 replacement
}

# Extended AF3 target catalog including 3k-4k complexes from benchmarks/cluster/README.md:53-61.
GATE58_AF3_TARGETS: dict[str, dict[str, str]] = {
    **G50_TARGET_SPECS,
    "7suc": {
        "name": "7suc",
        "bundle": "bench_v2/tier1_inputs_20261002/complexes/7suc",
        "batch_tpl": "7suc_seed-{seed}_batch.pkl.zst",
    },
    "9rvy": {
        "name": "9rvy",
        "bundle": "bench_v2/tier1_inputs_20261002/complexes/9rvy",
        "batch_tpl": "9rvy_seed-{seed}_batch.pkl.zst",
    },
    "9lay": {
        "name": "9lay",
        "bundle": "bench_v2/tier1_inputs_20261002/complexes/9lay",
        "batch_tpl": "9lay_seed-{seed}_batch.pkl.zst",
    },
}


def thread_audit() -> dict[str, object]:
    """Capture CPU threading environment for NUMA / OpenMP provenance auditing."""
    return {
        "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
    }


def t_hat_window_name(sigma: float) -> str:
    """Classify a denoising ``t_hat`` value (in Angstroms) into one of the 5 ``T_HAT_WINDOWS``."""
    s = float(sigma)
    if s > 32.0:
        return "gt32"
    if s > 16.0:
        return "16_32"
    if s > 8.0:
        return "8_16"
    if s > 2.0:
        return "2_8"
    return "le2"


def t_hat_in_window(sigma: float, window_name: str) -> bool:
    """Return True iff ``sigma`` falls inside ``window_name``."""
    return t_hat_window_name(sigma) == window_name


def distogram_threshold_bin_mask(
    breaks: torch.Tensor,
    *,
    threshold: float = 12.0,
    eps: float = CONTACT_EPSILON,
) -> torch.Tensor:
    """Binary FP32 mask over distogram bins whose upper edge is at most ``threshold + eps`` Angstroms.

    Matches ``src/models/af3/heads.py:contact_bin_mask`` for ``threshold=8.0`` (19/64 bins)
    and yields exact 32/64 bins (top edge 12.0000 A) for ``threshold=12.0``.
    """
    bin_tops = torch.cat([breaks, breaks[-1:] + (breaks[-1] - breaks[-2])])
    return (bin_tops <= (float(threshold) + float(eps))).to(torch.float32)


@torch.no_grad()
def compute_distogram_contact_probs(
    distogram_scope: ParamScope,
    pair_act: torch.Tensor,
    seq_mask: torch.Tensor,
    *,
    threshold: float = 12.0,
    band_rows: int = Z_ROW_CHUNK,
) -> torch.Tensor:
    """Row-banded AF3 ``P(d_ij <= threshold)`` contact probability matrix ``[N, N]`` in FP32.

    Uses ``distogram_scope`` (``diffuser/distogram_head``) with identical symmetrization and FP32 softmax
    as ``src/models/af3/heads.py:distogram_head``.
    """
    n = pair_act.shape[0]
    sm = seq_mask.to(device=pair_act.device, dtype=torch.bool)
    pair_mask = sm[:, None] & sm[None, :]
    w = distogram_scope.get("half_logits", "weights")
    num_bins = int(w.shape[-1])
    left = torch.empty((n, n, num_bins), device=pair_act.device, dtype=torch.float32)
    step = max(1, int(band_rows))
    for r0 in range(0, n, step):
        r1 = min(n, r0 + step)
        left[r0:r1] = linear(pair_act[r0:r1].to(torch.float32), w)

    breaks = distogram_bin_edges(num_bins=num_bins, device=pair_act.device)
    bin_mask = distogram_threshold_bin_mask(breaks, threshold=threshold).to(left.dtype)
    probs_out = torch.empty((n, n), device=pair_act.device, dtype=torch.float32)
    for r0 in range(0, n, step):
        r1 = min(n, r0 + step)
        logits_band = left[r0:r1] + left[:, r0:r1].transpose(0, 1)
        probs = torch.softmax(logits_band, dim=-1)
        with full_float32_matmul():
            probs_out[r0:r1] = torch.einsum("ijk,k->ij", probs, bin_mask)
    del left
    return probs_out * pair_mask.to(probs_out.dtype)


def tile_max_grid(
    pair_2d: torch.Tensor,
    valid_2d: torch.Tensor,
    *,
    tile_size: int = DEFAULT_TILE_SIZE,
) -> torch.Tensor:
    """Reduce ``[N, N]`` nonnegative scores to ``[NT, NT]`` per-tile max over valid pairs."""
    n = pair_2d.shape[0]
    v2 = valid_2d.to(device=pair_2d.device, dtype=torch.bool)
    x = torch.where(v2, pair_2d.float(), torch.full_like(pair_2d, -math.inf, dtype=torch.float32))
    nt = math.ceil(n / tile_size)
    pad = nt * tile_size - n
    if pad:
        x = F.pad(x, (0, pad, 0, pad), value=-math.inf)
    t_max = x.view(nt, tile_size, nt, tile_size).amax(dim=(1, 3))
    vt = g51.valid_tile_grid(v2, tile_size)
    return torch.where(vt, t_max, torch.zeros_like(t_max))


def tile_min_3d_dist_grid(
    centroids: torch.Tensor,
    tok_valid: torch.Tensor,
    *,
    tile_size: int = DEFAULT_TILE_SIZE,
) -> torch.Tensor:
    """Return ``[NT, NT]`` minimum 3D Euclidean distance per tile across valid token pairs (``inf`` if invalid)."""
    if centroids.ndim == 2:
        dist = torch.cdist(centroids.float(), centroids.float())
    elif centroids.ndim == 3:
        dist = torch.cdist(centroids.float(), centroids.float()).amin(dim=0)
    else:
        raise ValueError(f"centroids must be 2D or 3D, got {tuple(centroids.shape)}")

    n = dist.shape[0]
    tv = tok_valid.to(device=dist.device, dtype=torch.bool)
    v2 = tv[:, None] & tv[None, :]
    dist = dist.masked_fill(~v2, math.inf)
    nt = math.ceil(n / tile_size)
    pad = nt * tile_size - n
    if pad:
        dist = F.pad(dist, (0, pad, 0, pad), value=math.inf)
    return dist.view(nt, tile_size, nt, tile_size).amin(dim=(1, 3))


@torch.no_grad()
def tile_l2_energy_from_pair(
    pair_tensor: torch.Tensor,
    valid_2d: torch.Tensor,
    *,
    tile_size: int = DEFAULT_TILE_SIZE,
    row_chunk: int = Z_ROW_CHUNK,
) -> torch.Tensor:
    """Compute ``[NT, NT]`` per-tile squared L2 energy of ``[N, N, C]`` pair tensor over valid entries."""
    n = pair_tensor.shape[0]
    v2 = valid_2d.to(device=pair_tensor.device, dtype=torch.bool)
    pair_sq = torch.zeros((n, n), device=pair_tensor.device, dtype=torch.float32)
    for r0 in range(0, n, row_chunk):
        r1 = min(n, r0 + row_chunk)
        xc = pair_tensor[r0:r1].float()
        pair_sq[r0:r1] = (xc * xc).sum(dim=-1)
    pair_sq = torch.where(v2, pair_sq, torch.zeros_like(pair_sq))
    nt = math.ceil(n / tile_size)
    pad = nt * tile_size - n
    if pad:
        pair_sq = F.pad(pair_sq, (0, pad, 0, pad), value=0.0)
    return pair_sq.view(nt, tile_size, nt, tile_size).sum(dim=(1, 3))


def adaptive_trunk_should_enable_ef(
    delta_history: dict[int, float],
    next_pass_idx: int,
    *,
    ratio_thresh: float = 0.45,
    min_trigger_pass: int = 2,
    safety_floor_pass: int = 7,
) -> tuple[bool, float | None, str]:
    """Scale-invariant causal Trunk temporal SNR trigger.

    Decides before ``next_pass_idx`` starts whether to turn on ``sub_ef`` using ONLY already-observed
    ``delta_history[1 .. next_pass_idx - 1]``.

    - Returns ``(False, None, "early_pass")`` before ``next_pass_idx >= min_trigger_pass + 1``.
    - If ``next_pass_idx >= safety_floor_pass``, enables ``sub_ef`` with reason ``"safety_floor"``.
    - Otherwise computes ``rho = delta_history[prev] / max(delta_history[1], 1e-8)`` and enables ``sub_ef``
      when ``rho < ratio_thresh`` with reason ``"rho_knee"``.
    """
    prev = next_pass_idx - 1
    rho: float | None = None
    if 1 in delta_history and prev in delta_history and prev >= 1:
        rho = float(delta_history[prev]) / max(float(delta_history[1]), 1e-8)
    if next_pass_idx >= safety_floor_pass:
        return True, rho, "safety_floor"
    if prev < min_trigger_pass or rho is None:
        return False, rho, "warmup"
    if rho < ratio_thresh:
        return True, rho, "rho_knee"
    return False, rho, "above_thresh"


def select_trunk_spatial_tiles(
    selector: str,
    *,
    valid_tiles: torch.Tensor,
    dgram_tile_max: torch.Tensor | None = None,
    res_tile_energy: torch.Tensor | None = None,
    mag_tile_energy: torch.Tensor | None = None,
    dgram_prob_thresh: float = 0.05,
    min_budget_frac: float = 0.35,
    extra_res_frac: float = 0.10,
    max_budget_frac: float = 0.45,
    matched_frac: float | None = None,
    seed: int = 5800,
) -> tuple[torch.Tensor, float, dict[str, float]]:
    """Build per-recycle ``[NT, NT]`` active tile mask for Gate 58-B2 Trunk spatial selection.

    Supported selectors:
      - ``"dgram12_union_res"``: all valid tiles with ``dgram_tile_max > dgram_prob_thresh`` unioned with
        highest-residual valid tiles outside the contact set up to
        ``clamp(max(min_budget_frac, dgram_frac + extra_res_frac), dgram_frac, max_budget_frac)``.
      - ``"dgram12_only"``: valid tiles with ``dgram_tile_max > dgram_prob_thresh`` only.
      - ``"res_only"``: top-``matched_frac`` valid tiles by ``res_tile_energy``.
      - ``"rand"``: uniform random ``matched_frac`` valid tiles (deterministic from ``seed``).
      - ``"mag"``: top-``matched_frac`` valid tiles by static ``||Z||^2`` (``mag_tile_energy``).
    """
    vt = valid_tiles.to(torch.bool)
    n_valid = int(vt.sum().item())
    if n_valid == 0:
        return torch.zeros_like(vt), 0.0, {"dgram_frac": 0.0, "extra_res_frac": 0.0}

    if selector == "dgram12_only":
        if dgram_tile_max is None:
            raise ValueError("dgram12_only requires dgram_tile_max")
        mask = (dgram_tile_max > dgram_prob_thresh) & vt
        frac = float(mask.sum().item()) / n_valid
        return mask, frac, {"dgram_frac": round(frac, 5), "extra_res_frac": 0.0}

    if selector == "dgram12_union_res":
        if dgram_tile_max is None or res_tile_energy is None:
            raise ValueError("dgram12_union_res requires dgram_tile_max and res_tile_energy")
        dmask = (dgram_tile_max > dgram_prob_thresh) & vt
        n_dgram = int(dmask.sum().item())
        dgram_frac = n_dgram / n_valid
        if matched_frac is not None:
            target_frac = max(dgram_frac, float(matched_frac))
        else:
            target_frac = max(dgram_frac, min(max_budget_frac, max(min_budget_frac, dgram_frac + extra_res_frac)))
        target_k = max(n_dgram, min(n_valid, int(round(target_frac * n_valid))))
        extra_k = target_k - n_dgram
        mask = dmask.clone()
        if extra_k > 0:
            rem_valid = vt & (~dmask)
            n_rem = int(rem_valid.sum().item())
            k_pick = min(extra_k, n_rem)
            if k_pick > 0:
                flat = res_tile_energy.float().masked_fill(~rem_valid, float("-inf")).reshape(-1)
                idx = torch.topk(flat, k=k_pick, largest=True, sorted=False).indices
                mask.reshape(-1)[idx] = True
        actual_frac = float(mask.sum().item()) / n_valid
        return mask, actual_frac, {
            "dgram_frac": round(dgram_frac, 5),
            "extra_res_frac": round(max(0.0, actual_frac - dgram_frac), 5),
        }

    frac_req = min_budget_frac if matched_frac is None else float(matched_frac)
    if selector == "res_only":
        if res_tile_energy is None:
            raise ValueError("res_only requires res_tile_energy")
        mask = g51.select_topk_tiles(res_tile_energy, vt, frac_req)
    elif selector == "mag":
        if mag_tile_energy is None:
            raise ValueError("mag requires mag_tile_energy")
        mask = g51.select_topk_tiles(mag_tile_energy, vt, frac_req)
    elif selector == "rand":
        mask = g51.select_random_tiles(vt, frac_req, seed=seed)
    else:
        raise ValueError(f"unsupported trunk spatial selector {selector!r}")

    actual_frac = float(mask.sum().item()) / n_valid
    return mask, actual_frac, {"dgram_frac": 0.0, "extra_res_frac": round(actual_frac, 5)}


def select_diffusion_tiles_for_curve(
    selector: str,
    *,
    valid_tiles: torch.Tensor,
    dist_tile_min: torch.Tensor,
    res_tile_score: torch.Tensor,
    mag_tile_score: torch.Tensor,
    target_frac: float,
    seed: int = 5800,
) -> torch.Tensor:
    """Select exact ``round(target_frac * n_valid)`` valid tiles for Gate 58-A2 5-selector MSE curve.

    Selectors:
      - ``"random"``: uniform random tiles.
      - ``"mag_abs_L"``: static LLM-style top ``|L|`` magnitude tiles (StrataFlux/DecDEC baseline).
      - ``"seq_diag"``: 1D sequence diagonal band tiles.
      - ``"geom_3d"``: closest 3D token-pair tiles ranked by ``-dist_tile_min``.
      - ``"geom_3d_x_res"``: 3D inverse-distance weighted residual error ``res_tile_score / (dist_tile_min + 4.0)^2``.
    """
    vt = valid_tiles.to(torch.bool)
    if target_frac <= 0.0:
        return torch.zeros_like(vt)
    if target_frac >= 1.0:
        return vt.clone()

    if selector == "random":
        return g51.select_random_tiles(vt, target_frac, seed=seed)
    if selector == "mag_abs_L":
        return g51.select_topk_tiles(mag_tile_score, vt, target_frac)
    if selector == "seq_diag":
        return g51.select_seq_diag_tiles(vt, target_frac)
    if selector == "geom_3d":
        scores = -dist_tile_min.float()
        return g51.select_topk_tiles(scores, vt, target_frac)
    if selector == "geom_3d_x_res":
        # Smooth 3D proximity x per-tile residual scale (4 A floor matches covalent/backbone scale).
        inv_d2 = 1.0 / (dist_tile_min.float().clamp_min(0.0) + 4.0).pow(2)
        scores = res_tile_score.float().clamp_min(0.0) * inv_d2
        return g51.select_topk_tiles(scores, vt, target_frac)
    raise ValueError(f"unsupported diffusion curve selector {selector!r}")


def select_3d_and_res_tiles(
    contact_3d_tiles: torch.Tensor,
    res_tile_score: torch.Tensor,
    *,
    keep_frac: float,
) -> torch.Tensor:
    """Intersect 3D-contact tile mask with per-block top-``keep_frac`` residual-scale tiles inside 3D contacts."""
    c3d = contact_3d_tiles.to(torch.bool)
    n_c3d = int(c3d.sum().item())
    if n_c3d == 0 or keep_frac <= 0.0:
        return torch.zeros_like(c3d)
    if keep_frac >= 1.0:
        return c3d.clone()
    return g51.select_topk_tiles(res_tile_score, c3d, keep_frac)


def compute_perblock_keep_fracs(
    block_weights: Sequence[float],
    mean_keep_frac: float,
    *,
    min_frac: float = 0.05,
    max_frac: float = 1.0,
) -> list[float]:
    """Allocate per-block keep fractions proportional to ``block_weights`` with exact target mean.

    Uses bounded proportional water-filling into ``[min_frac, max_frac]`` so the arithmetic mean across all
    blocks equals ``mean_keep_frac`` (within ``1e-6``), ensuring matched total PCIe against uniform ``keep_frac``.
    """
    n = len(block_weights)
    if n == 0:
        return []
    target = max(min_frac, min(max_frac, float(mean_keep_frac)))
    ws = [max(float(w), 1e-12) for w in block_weights]
    if max(ws) - min(ws) < 1e-12:
        return [target] * n

    # Monotone bisection on scale factor alpha in f_i(alpha) = clamp(alpha * w_i, min_frac, max_frac).
    lo = 0.0
    hi = max_frac / min(ws)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        avg = sum(max(min_frac, min(max_frac, mid * w)) for w in ws) / n
        if avg < target:
            lo = mid
        else:
            hi = mid
    alpha = 0.5 * (lo + hi)
    return [max(min_frac, min(max_frac, alpha * w)) for w in ws]


def quant_int2_midriser_1x32(
    x: torch.Tensor,
    *,
    group_size: int = 32,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Symmetric 2-bit 4-level mid-riser quantization ``{-1.5, -0.5, +0.5, +1.5} * step`` along last axis."""
    orig_dtype = x.dtype
    orig_shape = x.shape
    last = orig_shape[-1]
    pad = (-last) % group_size

    xf = x.float()
    if pad:
        xf = F.pad(xf, (0, pad))
    grp = xf.unflatten(-1, (-1, group_size))

    if valid is not None:
        vm = valid.to(device=x.device, dtype=torch.bool).expand(orig_shape)
        if pad:
            vm = F.pad(vm, (0, pad), value=False)
        mask_g = vm.unflatten(-1, (-1, group_size))
        clean = torch.where(mask_g, grp, torch.zeros_like(grp))
    else:
        mask_g = None
        clean = grp

    amax = clean.abs().amax(dim=-1, keepdim=True)
    nz = amax > 0.0
    raw_step = torch.where(nz, amax / 1.5, torch.ones_like(amax))
    step_fp16 = raw_step.to(torch.float16).float()
    step = torch.where(nz, torch.where(step_fp16 > 0.0, step_fp16, raw_step.clamp_min(1e-30)), torch.ones_like(amax))
    # Mid-riser levels: idx in {0, 1, 2, 3} -> (idx - 1.5) * step
    idx = torch.clamp(torch.floor(clean / step + 2.0), 0.0, 3.0)
    dec = (idx - 1.5) * step

    if mask_g is not None:
        out_g = torch.where(mask_g, torch.where(nz, dec, torch.zeros_like(dec)), grp)
    else:
        out_g = torch.where(nz, dec, torch.zeros_like(dec))

    out = out_g.flatten(-2)
    if pad:
        out = out[..., :last]
    return out.reshape(orig_shape).to(orig_dtype)


def quant_block_split_with_res_scales(
    blk_logits: torch.Tensor,
    valid_2d: torch.Tensor | None,
    *,
    base_fmt: str,
    res_fmt: str,
    tile_size: int = DEFAULT_TILE_SIZE,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Quantize one ``[H, N, N]`` Diffusion pair-logit block and return per-tile residual & magnitude scores.

    Returns ``(base_bf16, restored_bf16, res_tile_max_nt_nt, mag_tile_mean_nt_nt)`` where:
      - ``res_tile_max_nt_nt`` is ``max_{h, (i,j) in tile} |ref_bf16 - base_bf16|`` (proportional to
        ``max_{h,r} host_res_scales[blk][t, h, r]`` stored at zero extra cost in ``PackedLogitSession``).
      - ``mag_tile_mean_nt_nt`` is ``mean_{h, (i,j) in tile} |ref_bf16|`` (static ``|L|`` baseline).
    """
    if blk_logits.ndim != 3:
        raise ValueError(f"expected [H, N, N] block logits, got {tuple(blk_logits.shape)}")
    ref_bf16 = blk_logits.to(torch.bfloat16)
    n = ref_bf16.shape[1]
    v2 = (
        torch.ones((n, n), device=ref_bf16.device, dtype=torch.bool)
        if valid_2d is None
        else valid_2d.to(device=ref_bf16.device, dtype=torch.bool)
    )
    v_arg = v2[None]
    valid_k = v2.any(dim=0)

    if base_fmt == "u2_max_1x32":
        base = g52.quant_u_max_anchored_1x32(ref_bf16, bits=2, valid_k=valid_k).to(torch.bfloat16)
    elif base_fmt == "int2_1x32":
        base = quant_int2_midriser_1x32(ref_bf16.float(), group_size=32, valid=v_arg).to(torch.bfloat16)
    elif base_fmt == "mxfp4_1x32":
        base = quant_mxfp4(ref_bf16.float(), group_size=32, valid=v_arg).to(torch.bfloat16)
    elif base_fmt == "int4_1x32":
        base = g52.quant_int_sym_any(ref_bf16.float(), 4, group_size=32, valid=v_arg).to(torch.bfloat16)
    else:
        raise ValueError(f"unsupported Diffusion base_fmt {base_fmt!r}")

    abs_res = (ref_bf16.float() - base.float()).abs().amax(dim=0)  # [N, N]
    abs_mag = ref_bf16.float().abs().mean(dim=0)  # [N, N]
    res_tile_max = tile_max_grid(abs_res, v2, tile_size=tile_size)

    # Mean |L| per valid tile
    mag_v = torch.where(v2, abs_mag, torch.zeros_like(abs_mag))
    nt = math.ceil(n / tile_size)
    pad = nt * tile_size - n
    if pad:
        mag_v = F.pad(mag_v, (0, pad, 0, pad), value=0.0)
        v_pad = F.pad(v2.to(torch.float32), (0, pad, 0, pad), value=0.0)
    else:
        v_pad = v2.to(torch.float32)
    mag_sum = mag_v.view(nt, tile_size, nt, tile_size).sum(dim=(1, 3))
    cnt = v_pad.view(nt, tile_size, nt, tile_size).sum(dim=(1, 3)).clamp_min(1.0)
    mag_tile_mean = mag_sum / cnt

    if res_fmt == "none":
        return base, None, res_tile_max, mag_tile_mean
    if res_fmt == "bf16":
        return base, ref_bf16, res_tile_max, mag_tile_mean
    if res_fmt == "int4_1x32":
        residual = ref_bf16.float() - base.float()
        res_q = g52.quant_int_sym_any(residual, 4, group_size=32, valid=v_arg)
        restored = (base.float() + res_q).to(torch.bfloat16)
        restored = torch.where(v_arg, restored, ref_bf16)
        return base, restored, res_tile_max, mag_tile_mean
    raise ValueError(f"unsupported Diffusion res_fmt {res_fmt!r}")


def fit_power_law(ns: Sequence[float], fracs: Sequence[float]) -> dict[str, float | None]:
    """Fit ``frac(N) = c * N^{-alpha}`` via ordinary least squares in log-log space."""
    pts = [(float(n), float(f)) for n, f in zip(ns, fracs, strict=True) if n > 0 and f > 0]
    if len(pts) < 2:
        return {"n_points": len(pts), "alpha": None, "coeff": None, "r2": None}
    xs = [math.log(p[0]) for p in pts]
    ys = [math.log(p[1]) for p in pts]
    mx = statistics.mean(xs)
    my = statistics.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 1e-18:
        return {"n_points": len(pts), "alpha": None, "coeff": None, "r2": None}
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sxx
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys, strict=True))
    r2 = 1.0 if ss_tot <= 1e-18 else max(0.0, 1.0 - ss_res / ss_tot)
    return {
        "n_points": len(pts),
        "alpha": round(-slope, 4),
        "coeff": round(math.exp(intercept), 4),
        "r2": round(r2, 5),
    }


def pearson_corr(a: torch.Tensor, b: torch.Tensor) -> float:
    """Pearson correlation coefficient between two 1D float tensors."""
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    if af.numel() < 2:
        return 1.0
    da = af - af.mean()
    db = bf - bf.mean()
    denom = float((da.pow(2).sum().sqrt() * db.pow(2).sum().sqrt()).item())
    if denom <= 1e-18:
        return 1.0
    return float((da * db).sum().item()) / denom


def jaccard_bool(a: torch.Tensor, b: torch.Tensor) -> float:
    """Jaccard similarity between two boolean masks."""
    ab = a.to(torch.bool)
    bb = b.to(torch.bool)
    union = int((ab | bb).sum().item())
    if union == 0:
        return 1.0
    inter = int((ab & bb).sum().item())
    return inter / union
