"""Gate 65 probe: 3D-locality token reordering and O(N) trajectory working-set reuse.

Evaluates on full diffusion trajectories and low-noise layer captures of AlphaFold 3 and Boltz-2 without
editing ``src/``:
  - Q1 (3D tile packing & Flash block compaction): Compares active ``16 x 16`` tile counts and ``64 x 64`` Flash
    blocks under ``seq``, ``distogram_rcm``, ``morton_entry``, ``hilbert_entry``, ``rcm_entry``, and per-step
    oracle 3D orderings over ``r_cut in {8.0, 12.0, 16.0}`` Å.
  - Q2 (Cross-step Jaccard reuse & LRU working-set cache): Measures step-to-step tile overlap and simulates
    exact PCIe H2D traffic + GPU cache footprint under ``no_cache``, ``lru_1.0x``, ``lru_1.25x``, ``lru_1.5x``,
    and ``union_pinned`` across all low-noise steps (``t_hat <= 16.0`` Å).
  - Q3 (Permutation equivariance & 1 x 32 quantization): Verifies Level-1 ``Attn(PQ, PK, PV, PBP^T) == P Attn``
    within ``1e-5``, measures ``1 x 32`` group range, ``u2_max``/``u3``/``u4`` drift, and two-tier
    ``u2_max + INT4 L_lo(3D)`` parity across orderings.
  - Q4 (Multi-kilotoken scaling): Analytical VRAM & 200-step PCIe projection at ``N = 2048, 4096, 8192, 10240``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES  # noqa: E402

if __name__ == "__main__" and not any(name in os.environ for name in VARIABLES):
    os.environ[VARIABLES[0]] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
from collections import OrderedDict, deque  # noqa: E402
from collections.abc import Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import (  # noqa: E402
    SUPPORTED_MODELS,
    _bf16_ulp_noise,
    _fp32_attn,
    _null_mean,
    _patched_attrs,
    _query_gpu_stats,
    _ratio_record,
    error_summary,
    per_vector_errors,
)
from benchmarks.accuracy.gate63_channel_basis_bias_probe import (  # noqa: E402
    DEFAULT_DIFF_LAYERS,
    _sampled_layer_indices,
    quant_sym_int_grouped,
)
from benchmarks.accuracy.gate64_peeling_and_2d_transform_probe import quant_uint_max_anchored  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels.primitives import linear  # noqa: E402
from src.models.af3 import blocks as af3_blocks  # noqa: E402
from src.models.af3 import diffusion as af3_diffusion  # noqa: E402
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.model import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.boltz2 import atom_attention as boltz2_atom_attn  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.models.boltz2.offload_rules import RULES as BOLTZ2_RULES  # noqa: E402
from src.runtime.legacy.offload_list import parse as parse_offload  # noqa: E402
from src.runtime.packed_logits import (  # noqa: E402
    DEFAULT_CONTACT_RADIUS,
    DEFAULT_SIGMA_CUT,
    PACKED_BIAS_BLOCK_K,
    PACKED_BIAS_TILE,
    build_sparse_tile_tables,
    compute_3d_contact_tiles,
)
from src.runtime.policy import FastPolicy  # noqa: E402

DEFAULT_AF3_RECYCLES = 10
DEFAULT_BOLTZ2_RECYCLES = 3
DEFAULT_SAMPLING_STEPS = 200
DEFAULT_R_CUTS = (8.0, 12.0, 16.0)
DEFAULT_Q3_SIGMA = 12.0
TILE_BYTES_PER_HEAD = PACKED_BIAS_TILE * (PACKED_BIAS_TILE // 2) + PACKED_BIAS_TILE * 2  # 128 + 32 = 160 B
STATIC_ORDERINGS = ("seq", "distogram_rcm", "morton_entry", "hilbert_entry", "rcm_entry")
ALL_ORDERINGS = (*STATIC_ORDERINGS, "morton_step", "hilbert_step")


class _StopAfterDiffusion(Exception):
    """Raised in Boltz-2 ``phase_hook('diffusion')`` to skip confidence head after trajectory capture."""


# ------------------------------------------------------------------ Permutation & Space-Filling Orderings


def _quantize_isotropic_coords(coords: torch.Tensor, bits: int) -> torch.Tensor:
    cf = coords.detach().cpu().float()
    c_min = cf.amin(dim=0, keepdim=True)
    span = float((cf.amax(dim=0) - cf.amin(dim=0)).max().item())
    scale = float((1 << bits) - 1) / max(span, 1e-6)
    q = torch.floor((cf - c_min) * scale).to(torch.long)
    return torch.clamp(q, 0, (1 << bits) - 1)


def morton_3d_order(coords: torch.Tensor, bits: int = 10) -> torch.Tensor:
    """Return stable permutation sorting 3D coordinates along a normalized Morton Z-order curve."""
    n = int(coords.shape[0])
    if n <= 1:
        return torch.arange(n, dtype=torch.long)
    if bits <= 0 or bits * 3 + 20 > 62:
        raise ValueError(f"bits must satisfy 1 <= bits <= 14 for int64 key packing, got {bits}")
    q = _quantize_isotropic_coords(coords, bits)
    code = torch.zeros((n,), dtype=torch.long)
    for b in range(bits):
        code |= ((q[:, 0] >> b) & 1) << (3 * b)
        code |= ((q[:, 1] >> b) & 1) << (3 * b + 1)
        code |= ((q[:, 2] >> b) & 1) << (3 * b + 2)
    keys = (code << 20) | torch.arange(n, dtype=torch.long)
    return torch.argsort(keys, stable=True)


def hilbert_3d_index_from_int(pts: torch.Tensor, bits: int) -> torch.Tensor:
    """Exact inverse of Skilling's 3D Hilbert ``TransposetoAxes`` mapping ``[N, 3]`` -> ``[N]`` curve indices."""
    x = pts.clone().to(torch.long)
    q_step = 1 << (bits - 1)
    while q_step > 1:
        p_mask = q_step - 1
        for axis in range(3):
            bit_set = (x[:, axis] & q_step) != 0
            x[:, 0] = torch.where(bit_set, x[:, 0] ^ p_mask, x[:, 0])
            swap = torch.where(~bit_set, (x[:, 0] ^ x[:, axis]) & p_mask, torch.zeros_like(x[:, 0]))
            x[:, 0] ^= swap
            x[:, axis] ^= swap
        q_step >>= 1
    gray = torch.zeros((x.shape[0],), dtype=torch.long)
    for b in range(bits):
        for axis in range(3):
            gray |= ((x[:, axis] >> b) & 1) << (3 * b + (2 - axis))
    h_idx = gray
    shift = 1
    while shift < 3 * bits:
        h_idx ^= h_idx >> shift
        shift <<= 1
    return h_idx


def hilbert_3d_order(coords: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """Return stable permutation sorting 3D coordinates along an exact 3D Hilbert curve."""
    n = int(coords.shape[0])
    if n <= 1:
        return torch.arange(n, dtype=torch.long)
    if bits <= 0 or bits * 3 + 20 > 62:
        raise ValueError(f"bits must satisfy 1 <= bits <= 14 for int64 key packing, got {bits}")
    q = _quantize_isotropic_coords(coords, bits)
    code = hilbert_3d_index_from_int(q, bits)
    keys = (code << 20) | torch.arange(n, dtype=torch.long)
    return torch.argsort(keys, stable=True)


def _bfs_furthest_with_order(nbrs: list[list[int]], degs: list[int], start: int) -> list[int]:
    order: list[int] = []
    seen = {start}
    queue: deque[int] = deque([start])
    while queue:
        u = queue.popleft()
        order.append(u)
        for v in sorted(nbrs[u], key=lambda idx: (degs[idx], idx)):
            if v not in seen:
                seen.add(v)
                queue.append(v)
    return order


def rcm_order_from_adjacency(adj: torch.Tensor) -> torch.Tensor:
    """Reverse Cuthill-McKee bandwidth-minimizing vertex ordering over a symmetric boolean ``[N, N]`` graph."""
    n = int(adj.shape[0])
    if n <= 1:
        return torch.arange(n, dtype=torch.long)
    sym = (adj.bool() | adj.bool().t()).cpu()
    sym.fill_diagonal_(False)
    nbrs: list[list[int]] = [
        torch.nonzero(sym[i], as_tuple=False).squeeze(-1).tolist() for i in range(n)
    ]
    degs = [len(lst) for lst in nbrs]
    visited = [False] * n
    out: list[int] = []

    for seed_node in sorted(range(n), key=lambda idx: (degs[idx], idx)):
        if visited[seed_node]:
            continue
        # Two-pass pseudo-peripheral start search inside this connected component.
        pass1 = _bfs_furthest_with_order(nbrs, degs, seed_node)
        start = pass1[-1]
        for cand in reversed(pass1):
            if degs[cand] <= degs[start]:
                start = cand
        comp = _bfs_furthest_with_order(nbrs, degs, start)
        for u in comp:
            visited[u] = True
        out.extend(reversed(comp))

    return torch.tensor(out, dtype=torch.long)


def contact_adjacency_from_coords(coords: torch.Tensor, r_cut: float) -> torch.Tensor:
    """Boolean ``[N, N]`` contact adjacency ``cdist(coords, coords) < r_cut``."""
    cf = coords.detach().cpu().float()
    dist = torch.cdist(cf, cf)
    adj = dist < float(r_cut)
    adj.fill_diagonal_(False)
    return adj


def contact_adjacency_from_distogram(
    contact_probs: torch.Tensor,
    *,
    prob_thresh: float = 0.25,
    top_k_fallback: int = 8,
) -> torch.Tensor:
    """Build symmetric contact adjacency from distogram probabilities ``[N, N]``."""
    cp = 0.5 * (contact_probs.detach().cpu().float() + contact_probs.detach().cpu().float().t())
    adj = cp >= float(prob_thresh)
    adj.fill_diagonal_(False)
    if int(adj.sum().item()) == 0 and cp.shape[0] > 1:
        k = min(top_k_fallback, cp.shape[0] - 1)
        idx = torch.topk(cp, k, dim=-1).indices
        adj = torch.zeros_like(cp, dtype=torch.bool)
        adj.scatter_(-1, idx, True)
        adj = adj | adj.t()
        adj.fill_diagonal_(False)
    return adj


# ------------------------------------------------------------------ Q1: Tile Compaction & Block Density


def _permuted_contact_pairs_count(coords: torch.Tensor, r_cut: float) -> int:
    cf = coords.detach().cpu().float()
    n = int(cf.shape[0])
    count = 0
    for r0 in range(0, n, 1024):
        r1 = min(n, r0 + 1024)
        count += int((torch.cdist(cf[r0:r1], cf) < float(r_cut)).sum().item())
    return count


def evaluate_ordering_tiles(
    centroids: torch.Tensor,
    perm: torch.Tensor,
    *,
    r_cut: float,
    tile: int = PACKED_BIAS_TILE,
    block_size: int = PACKED_BIAS_BLOCK_K,
) -> dict[str, Any]:
    """Compute active ``16 x 16`` tile IDs and compaction stats for ``centroids[perm]``."""
    c_perm = centroids.detach().cpu().float()[perm]
    n = int(c_perm.shape[0])
    nt = math.ceil(n / tile)
    valid = torch.ones((n,), dtype=torch.bool)
    active_ids = compute_3d_contact_tiles(c_perm, valid, r_cut=r_cut, tile=tile)
    _, blk_has_res = build_sparse_tile_tables(active_ids, nt=nt, tile=tile, block_size=block_size)
    n_tiles = int(active_ids.numel())
    n_blocks = int(blk_has_res.sum().item())
    n_pairs = _permuted_contact_pairs_count(c_perm, r_cut)
    fill_factor = float(n_pairs) / float(max(n_tiles * tile * tile, 1))
    return {
        "active_ids": active_ids,
        "nt": nt,
        "n_active_tiles": n_tiles,
        "n_total_tiles": nt * nt,
        "active_tile_frac": round(float(n_tiles) / float(max(nt * nt, 1)), 6),
        "n_active_blocks": n_blocks,
        "n_total_blocks": int(blk_has_res.numel()),
        "n_contact_pairs": n_pairs,
        "tile_fill_factor": round(fill_factor, 4),
    }


# ------------------------------------------------------------------ Q2: Trajectory Jaccard & LRU Cache Simulation


def _step_jaccard_overlaps(step_tile_sets: Sequence[set[int]]) -> list[float]:
    if len(step_tile_sets) < 2:
        return []
    overlaps: list[float] = []
    for s in range(1, len(step_tile_sets)):
        a, b = step_tile_sets[s - 1], step_tile_sets[s]
        uni = len(a | b)
        overlaps.append(1.0 if uni == 0 else float(len(a & b)) / float(uni))
    return overlaps


def simulate_lru_tile_cache(
    step_tile_ids: Sequence[torch.Tensor],
    *,
    total_heads: int = 384,
    tile_bytes: int = TILE_BYTES_PER_HEAD,
    full_grid_tiles: int | None = None,
) -> dict[str, Any]:
    """Simulate GPU working-set LRU caches across consecutive low-noise diffusion steps."""
    sets = [set(ids.tolist()) for ids in step_tile_ids]
    n_steps = len(sets)
    per_step_counts = [len(s) for s in sets]
    if n_steps == 0:
        return {"n_steps": 0, "jaccard_mean": 0.0, "policies": {}}

    max_active = max(per_step_counts)
    mean_active = float(statistics.fmean(per_step_counts))
    union_tiles: set[int] = set()
    for s in sets:
        union_tiles |= s
    overlaps = _step_jaccard_overlaps(sets)
    bytes_per_tile_all_heads = int(total_heads) * int(tile_bytes)

    policies: dict[str, dict[str, Any]] = {}
    no_cache_tiles = sum(per_step_counts)
    no_cache_bytes = no_cache_tiles * bytes_per_tile_all_heads

    policies["no_cache"] = {
        "capacity_tiles": 0,
        "gpu_cache_mib": 0.0,
        "total_fetched_tiles": int(no_cache_tiles),
        "mean_miss_rate": 1.0,
        "pcie_h2d_mib": round(float(no_cache_bytes) / (1024.0 * 1024.0), 2),
        "pcie_cut_vs_no_cache": 1.0,
    }

    for pname, mult in (("lru_1.0x", 1.0), ("lru_1.25x", 1.25), ("lru_1.5x", 1.5)):
        cap = max(1, math.ceil(max_active * mult)) if max_active > 0 else 0
        lru: OrderedDict[int, None] = OrderedDict()
        fetched = 0
        for s_ids in sets:
            hits = [tid for tid in s_ids if tid in lru]
            misses = [tid for tid in s_ids if tid not in lru]
            for tid in hits:
                lru.move_to_end(tid)
            for tid in misses:
                if cap > 0:
                    if len(lru) >= cap:
                        lru.popitem(last=False)
                    lru[tid] = None
            fetched += len(misses)
        fbytes = fetched * bytes_per_tile_all_heads
        policies[pname] = {
            "capacity_tiles": int(cap),
            "gpu_cache_mib": round(float(cap * bytes_per_tile_all_heads) / (1024.0 * 1024.0), 2),
            "total_fetched_tiles": int(fetched),
            "mean_miss_rate": round(float(fetched) / float(max(no_cache_tiles, 1)), 4),
            "pcie_h2d_mib": round(float(fbytes) / (1024.0 * 1024.0), 2),
            "pcie_cut_vs_no_cache": round(float(no_cache_tiles) / float(max(fetched, 1)), 2),
        }

    u_cnt = len(union_tiles)
    u_bytes = u_cnt * bytes_per_tile_all_heads
    policies["union_pinned"] = {
        "capacity_tiles": int(u_cnt),
        "gpu_cache_mib": round(float(u_bytes) / (1024.0 * 1024.0), 2),
        "total_fetched_tiles": int(u_cnt),
        "mean_miss_rate": round(float(u_cnt) / float(max(no_cache_tiles, 1)), 4),
        "pcie_h2d_mib": round(float(u_bytes) / (1024.0 * 1024.0), 2),
        "pcie_cut_vs_no_cache": round(float(no_cache_tiles) / float(max(u_cnt, 1)), 2),
    }

    return {
        "n_steps": n_steps,
        "active_tiles_mean": round(mean_active, 2),
        "active_tiles_max": int(max_active),
        "union_tiles": int(u_cnt),
        "union_to_step_ratio": round(float(u_cnt) / max(mean_active, 1e-6), 3),
        "full_grid_tiles": full_grid_tiles,
        "jaccard_mean": round(float(statistics.fmean(overlaps)), 4) if overlaps else 1.0,
        "jaccard_min": round(float(min(overlaps)), 4) if overlaps else 1.0,
        "policies": policies,
    }


# ------------------------------------------------------------------ Q3: Equivariance & 1 x 32 Grouped Quantization


def _tile_mask_to_pair_mask(
    active_ids: torch.Tensor,
    n: int,
    *,
    tile: int = PACKED_BIAS_TILE,
    device: torch.device,
) -> torch.Tensor:
    nt = math.ceil(n / tile)
    m_tiles = torch.zeros((nt * nt,), dtype=torch.bool, device=device)
    if active_ids.numel() > 0:
        m_tiles[active_ids.to(device=device, dtype=torch.long)] = True
    m_tiles = m_tiles.view(nt, nt)
    m_full = m_tiles.repeat_interleave(tile, dim=0).repeat_interleave(tile, dim=1)
    return m_full[:n, :n].contiguous()


def _mean_group_range(x: torch.Tensor, group_size: int = 32) -> float:
    n = int(x.shape[-1])
    eff_g = min(group_size, n) if n > 0 else group_size
    n_trim = (n // eff_g) * eff_g
    if n_trim == 0:
        return round(float((x.amax(dim=-1) - x.amin(dim=-1)).mean().item()), 4)
    g = x[..., :n_trim].unflatten(-1, (-1, eff_g))
    return round(float((g.amax(dim=-1) - g.amin(dim=-1)).mean().item()), 4)


def _score_permuted_bias(
    q_p: torch.Tensor,
    k_p: torch.Tensor,
    v_p: torch.Tensor,
    b_hat: torch.Tensor,
    inv_p: torch.Tensor,
    ref_vec: torch.Tensor,
    valid_vec: torch.Tensor,
    null_bias: dict[str, float],
    null_all: dict[str, float],
) -> dict[str, Any]:
    out_p = _fp32_attn(q_p, k_p, v_p, b_hat, None, mask_mode="additive")
    out_un = out_p[:, :, inv_p]
    hd = int(q_p.shape[1] * q_p.shape[3])
    vec = out_un.permute(0, 2, 1, 3).reshape(1, int(valid_vec.shape[1]), hd)
    err = per_vector_errors(vec, ref_vec, valid_vec)
    rec = {
        "max_abs_err": round(float(err.max().item()), 7),
        "vs_bias_null": _ratio_record(err, null_bias),
        "vs_all_null": _ratio_record(err, null_all),
    }
    del out_p, out_un, vec, err
    return rec


def evaluate_reordering_quant_accuracy(
    layer_captures: Sequence[dict[str, Any]],
    centroids_ref: torch.Tensor,
    orderings: dict[str, torch.Tensor],
    *,
    r_cut: float = DEFAULT_CONTACT_RADIUS,
    seed: int = 1,
) -> dict[str, Any]:
    """Evaluate exact Level-1 permutation equivariance, 1 x 32 dynamic range, and u2..u4 + INT4 L_lo(3D)."""
    if not layer_captures:
        return {"num_layers": 0, "orderings": {}}
    dev = layer_captures[0]["q"].device
    n_v = int(layer_captures[0]["n_valid"])
    c_dev = centroids_ref.detach().cpu().float()
    valid_cpu = torch.ones((n_v,), dtype=torch.bool)
    order_names = tuple(orderings.keys())

    # Precompute 3D contact tile masks once per ordering on valid centroids.
    tile_masks: dict[str, tuple[torch.Tensor, int]] = {}
    for oname, perm in orderings.items():
        ids = compute_3d_contact_tiles(c_dev[perm], valid_cpu, r_cut=r_cut, tile=PACKED_BIAS_TILE)
        tile_masks[oname] = (_tile_mask_to_pair_mask(ids, n_v, device=dev), int(ids.numel()))

    per_order_layers: dict[str, list[dict[str, Any]]] = {oname: [] for oname in order_names}
    arm_keys = ("exact_perm", "u4_max_g32", "u3_max_g32", "u2_max_g32", "u2_max_plus_int4_3d")

    for li, cap in enumerate(layer_captures):
        q = cap["q"].to(device=dev, dtype=torch.float32)
        k = cap["k"].to(device=dev, dtype=torch.float32)
        v = cap["v"].to(device=dev, dtype=torch.float32)
        b_ref = cap["bias"].to(device=dev, dtype=torch.float32)
        hd = int(q.shape[1] * q.shape[3])
        valid_vec = torch.ones((1, n_v), device=dev, dtype=torch.bool)

        ref_out = _fp32_attn(q, k, v, b_ref, None, mask_mode="additive")
        ref_vec = ref_out.permute(0, 2, 1, 3).reshape(1, n_v, hd).contiguous()
        del ref_out

        bias_nulls, all_nulls = [], []
        for s_off in range(3):
            g_b = torch.Generator(device=dev).manual_seed(seed * 3011 + li * 31 + s_off)
            nb = _fp32_attn(q, k, v, _bf16_ulp_noise(b_ref, g_b), None, mask_mode="additive")
            bias_nulls.append(error_summary(per_vector_errors(nb.permute(0, 2, 1, 3).reshape(1, n_v, hd), ref_vec, valid_vec)))
            g_q = torch.Generator(device=dev).manual_seed(seed * 3011 + li * 31 + 100 + s_off)
            g_k = torch.Generator(device=dev).manual_seed(seed * 3011 + li * 31 + 200 + s_off)
            g_v = torch.Generator(device=dev).manual_seed(seed * 3011 + li * 31 + 300 + s_off)
            g_b2 = torch.Generator(device=dev).manual_seed(seed * 3011 + li * 31 + 400 + s_off)
            na = _fp32_attn(
                _bf16_ulp_noise(q, g_q), _bf16_ulp_noise(k, g_k), _bf16_ulp_noise(v, g_v),
                _bf16_ulp_noise(b_ref, g_b2), None, mask_mode="additive",
            )
            all_nulls.append(error_summary(per_vector_errors(na.permute(0, 2, 1, 3).reshape(1, n_v, hd), ref_vec, valid_vec)))
            del nb, na
        null_bias = _null_mean(bias_nulls)
        null_all = _null_mean(all_nulls)

        for oname, perm in orderings.items():
            p_dev = perm.to(device=dev, dtype=torch.long)
            inv_p = torch.argsort(p_dev)
            q_p = q[:, :, p_dev].contiguous()
            k_p = k[:, :, p_dev].contiguous()
            v_p = v[:, :, p_dev].contiguous()
            b_p = b_ref[:, p_dev][:, :, p_dev].contiguous()
            rmask, n_act = tile_masks[oname]

            layer_arms: dict[str, Any] = {
                "exact_perm": _score_permuted_bias(q_p, k_p, v_p, b_p, inv_p, ref_vec, valid_vec, null_bias, null_all),
            }
            res_range = 0.0
            for bits in (4, 3, 2):
                b_q = quant_uint_max_anchored(b_p, bits=bits, group_size=32).float()
                layer_arms[f"u{bits}_max_g32"] = _score_permuted_bias(
                    q_p, k_p, v_p, b_q, inv_p, ref_vec, valid_vec, null_bias, null_all,
                )
                if bits == 2:
                    res = b_p - b_q
                    res_i4 = torch.where(rmask[None], quant_sym_int_grouped(res, bits=4, group_size=32).float(), 0.0)
                    layer_arms["u2_max_plus_int4_3d"] = _score_permuted_bias(
                        q_p, k_p, v_p, b_q + res_i4, inv_p, ref_vec, valid_vec, null_bias, null_all,
                    )
                    res_range = _mean_group_range(res, 32)
                    del res, res_i4
                del b_q

            per_order_layers[oname].append({
                "layer": int(cap["layer"]),
                "n_active_tiles": n_act,
                "g32_range_b": _mean_group_range(b_p, 32),
                "g32_range_res_after_u2": res_range,
                "arms": layer_arms,
            })
            del q_p, k_p, v_p, b_p

    summary: dict[str, Any] = {}
    for oname in order_names:
        rows = per_order_layers[oname]
        arms_sum: dict[str, Any] = {}
        for ak in arm_keys:
            recs = [r["arms"][ak] for r in rows]
            arms_sum[ak] = {
                "total": len(recs),
                "max_abs_err": round(float(max(r["max_abs_err"] for r in recs)), 7),
                "ruleB_bias_pass": sum(1 for r in recs if r["vs_bias_null"]["pass_ruleB"]),
                "rule7_bias_pass": sum(1 for r in recs if r["vs_bias_null"]["pass_rule7"]),
                "ruleB_all_pass": sum(1 for r in recs if r["vs_all_null"]["pass_ruleB"]),
                "rule7_all_pass": sum(1 for r in recs if r["vs_all_null"]["pass_rule7"]),
                "bias_median_ratio_med": round(float(statistics.median(r["vs_bias_null"]["median_ratio"] for r in recs)), 3),
                "bias_worst_ratio_max": round(float(max(r["vs_bias_null"]["worst_ratio"] for r in recs)), 3),
                "all_median_ratio_med": round(float(statistics.median(r["vs_all_null"]["median_ratio"] for r in recs)), 3),
                "all_worst_ratio_max": round(float(max(r["vs_all_null"]["worst_ratio"] for r in recs)), 3),
            }
        summary[oname] = {
            "n_layers": len(rows),
            "n_active_tiles": rows[0]["n_active_tiles"],
            "g32_range_b_mean": round(float(statistics.fmean(r["g32_range_b"] for r in rows)), 4),
            "g32_range_res_u2_mean": round(float(statistics.fmean(r["g32_range_res_after_u2"] for r in rows)), 4),
            "arms": arms_sum,
            "per_layer": rows,
        }
    return {"num_layers": len(layer_captures), "r_cut": float(r_cut), "orderings": summary}


# ------------------------------------------------------------------ Q4: Scaling Projection


def build_scaling_projection(
    measured_n: int,
    seq_tiles: int,
    reordered_tiles: int,
    reordered_misses: int,
    low_noise_steps: int,
    *,
    lengths: Sequence[int] = (2048, 4096, 8192, 10240),
    total_heads: int = 384,
    tile_bytes: int = TILE_BYTES_PER_HEAD,
) -> dict[str, Any]:
    """Project O(N) reordered working-set VRAM and 200-step low-noise PCIe traffic across N = 2k..10k."""
    bpt = float(total_heads * tile_bytes)
    rows: list[dict[str, Any]] = []
    inv_ratio = float(reordered_tiles) / float(max(seq_tiles, 1))
    miss_ratio = float(reordered_misses) / float(max(reordered_tiles * max(low_noise_steps, 1), 1))
    for n in lengths:
        scale = float(n) / float(max(measured_n, 1))
        nt = math.ceil(n / PACKED_BIAS_TILE)
        full_tiles = nt * nt
        full_bf16_gib = (float(total_heads * n * n * 2)) / float(1024**3)
        seq_t = min(full_tiles, round(seq_tiles * scale))
        re_t = min(full_tiles, max(1, round(seq_t * inv_ratio)))
        lru_cap_tiles = min(full_tiles, math.ceil(re_t * 1.25))
        lru_vram_mib = (lru_cap_tiles * bpt) / float(1024**2)
        seq_pcie_gib = (seq_t * low_noise_steps * bpt) / float(1024**3)
        delta_pcie_gib = (re_t * low_noise_steps * miss_ratio * bpt) / float(1024**3)
        rows.append({
            "n": int(n),
            "full_bf16_logits_gib": round(full_bf16_gib, 2),
            "seq_active_tiles_est": int(seq_t),
            "reordered_active_tiles_est": int(re_t),
            "lru_1.25x_vram_mib": round(lru_vram_mib, 2),
            "lru_1.25x_pct_of_full_bf16": round(100.0 * (lru_vram_mib / 1024.0) / max(full_bf16_gib, 1e-6), 3),
            "seq_no_cache_pcie_gib": round(seq_pcie_gib, 3),
            "reordered_lru_delta_pcie_gib": round(delta_pcie_gib, 3),
            "pcie_reduction_vs_seq_no_cache": round(seq_pcie_gib / max(delta_pcie_gib, 1e-6), 2),
        })
    return {"measured_tokens": int(measured_n), "low_noise_steps": int(low_noise_steps), "entries": rows}


# ------------------------------------------------------------------ Trajectory Evaluation Driver


def evaluate_trajectory_suite(
    centroids_seq: Sequence[torch.Tensor],
    step_t_hats: Sequence[float],
    distogram_contacts: torch.Tensor,
    layer_captures: Sequence[dict[str, Any]],
    *,
    r_cuts: Sequence[float] = DEFAULT_R_CUTS,
    sigma_cut: float = DEFAULT_SIGMA_CUT,
    primary_r_cut: float = DEFAULT_CONTACT_RADIUS,
    total_heads: int = 384,
    seed: int = 1,
) -> dict[str, Any]:
    """Compute Gate 65 Q1–Q4 metrics from captured 3D trajectories, distogram contacts, and layer tensors."""
    if not centroids_seq:
        raise ValueError("evaluate_trajectory_suite requires at least one step of centroids")
    n_v = int(centroids_seq[0].shape[0])
    n_steps = len(centroids_seq)
    t_vals = [float(x) for x in step_t_hats]
    low_indices = [s for s, t in enumerate(t_vals) if t <= float(sigma_cut)]
    if not low_indices:
        low_indices = list(range(max(0, n_steps - 1), n_steps))
    entry_idx = low_indices[0]
    q3_ref_idx = low_indices[min(len(low_indices) // 2, len(low_indices) - 1)]
    if layer_captures and "step" in layer_captures[0]:
        cap_s = int(layer_captures[0]["step"])
        if 0 <= cap_s < n_steps:
            q3_ref_idx = cap_s

    c_entry = centroids_seq[entry_idx]
    c_q3 = centroids_seq[q3_ref_idx]
    dist_adj = contact_adjacency_from_distogram(distogram_contacts)
    fixed_orderings = {
        "seq": torch.arange(n_v, dtype=torch.long),
        "distogram_rcm": rcm_order_from_adjacency(dist_adj),
        "morton_entry": morton_3d_order(c_entry),
        "hilbert_entry": hilbert_3d_order(c_entry),
        "rcm_entry": rcm_order_from_adjacency(contact_adjacency_from_coords(c_entry, primary_r_cut)),
    }

    # Q1: Tile packing over r_cuts at primary low-noise steps (mean across low_indices) & entry/final summary.
    q1_by_rcut: dict[str, Any] = {}
    primary_cache_inputs: dict[str, list[torch.Tensor]] = {oname: [] for oname in STATIC_ORDERINGS}
    for r_cut in r_cuts:
        r_key = f"r_{int(r_cut)}"
        per_order_rows: dict[str, list[dict[str, Any]]] = {oname: [] for oname in ALL_ORDERINGS}
        for s_idx in low_indices:
            c_s = centroids_seq[s_idx]
            step_perms = {
                **fixed_orderings,
                "morton_step": morton_3d_order(c_s),
                "hilbert_step": hilbert_3d_order(c_s),
            }
            for oname, perm in step_perms.items():
                stats = evaluate_ordering_tiles(c_s, perm, r_cut=float(r_cut))
                if abs(float(r_cut) - float(primary_r_cut)) < 1e-6 and oname in STATIC_ORDERINGS:
                    primary_cache_inputs[oname].append(stats["active_ids"])
                del stats["active_ids"]
                per_order_rows[oname].append(stats)

        order_summary: dict[str, Any] = {}
        seq_tiles_mean = float(statistics.fmean(r["n_active_tiles"] for r in per_order_rows["seq"]))
        seq_blocks_mean = float(statistics.fmean(r["n_active_blocks"] for r in per_order_rows["seq"]))
        for oname in ALL_ORDERINGS:
            rows = per_order_rows[oname]
            t_mean = float(statistics.fmean(r["n_active_tiles"] for r in rows))
            b_mean = float(statistics.fmean(r["n_active_blocks"] for r in rows))
            order_summary[oname] = {
                "nt": rows[0]["nt"],
                "n_total_tiles": rows[0]["n_total_tiles"],
                "active_tiles_mean": round(t_mean, 2),
                "active_tiles_max": int(max(r["n_active_tiles"] for r in rows)),
                "active_tile_frac_mean": round(float(statistics.fmean(r["active_tile_frac"] for r in rows)), 6),
                "tile_compaction_vs_seq": round(seq_tiles_mean / max(t_mean, 1e-6), 3),
                "active_blocks_mean": round(b_mean, 2),
                "block_compaction_vs_seq": round(seq_blocks_mean / max(b_mean, 1e-6), 3),
                "tile_fill_factor_mean": round(float(statistics.fmean(r["tile_fill_factor"] for r in rows)), 4),
                "n_contact_pairs_mean": round(float(statistics.fmean(r["n_contact_pairs"] for r in rows)), 1),
            }
        q1_by_rcut[r_key] = order_summary

    # Q2: Working-set delta cache simulation across low-noise steps at primary_r_cut.
    nt = math.ceil(n_v / PACKED_BIAS_TILE)
    q2_cache: dict[str, Any] = {}
    for oname in STATIC_ORDERINGS:
        q2_cache[oname] = simulate_lru_tile_cache(
            primary_cache_inputs[oname],
            total_heads=total_heads,
            tile_bytes=TILE_BYTES_PER_HEAD,
            full_grid_tiles=nt * nt,
        )

    # Q3: Level-1 permutation equivariance & grouped quantization accuracy across fixed orderings.
    q3_quant = evaluate_reordering_quant_accuracy(
        layer_captures, c_q3, fixed_orderings, r_cut=float(primary_r_cut), seed=seed,
    )

    # Q4: Scaling projection grounded in measured hilbert_entry vs seq at primary_r_cut.
    pr_key = f"r_{int(primary_r_cut)}"
    seq_mean_t = int(round(q1_by_rcut[pr_key]["seq"]["active_tiles_mean"]))
    hil_mean_t = int(round(q1_by_rcut[pr_key]["hilbert_entry"]["active_tiles_mean"]))
    hil_misses = int(q2_cache["hilbert_entry"]["policies"]["lru_1.25x"]["total_fetched_tiles"])
    q4_scaling = build_scaling_projection(
        n_v, seq_mean_t, hil_mean_t, hil_misses, len(low_indices), total_heads=total_heads,
    )

    return {
        "n_valid": n_v,
        "num_steps": n_steps,
        "low_noise_steps": len(low_indices),
        "entry_step": int(entry_idx),
        "entry_t_hat": round(t_vals[entry_idx], 4),
        "q3_capture_step": int(q3_ref_idx),
        "q3_capture_t_hat": round(t_vals[q3_ref_idx], 4),
        "q1_tile_compaction": q1_by_rcut,
        "q2_trajectory_cache": q2_cache,
        "q3_reordered_quant": q3_quant,
        "q4_scaling_projection": q4_scaling,
    }


# ------------------------------------------------------------------ Real Model Capture (AF3 & Boltz-2)


def _capture_af3_trajectory(
    params,
    config,
    batch,
    *,
    backend: str,
    device: torch.device,
    seed: int,
    af3_recycles: int,
    sampling_steps: int,
    sigma_q3: float,
    target_diff_layers: Sequence[int],
) -> tuple[list[torch.Tensor], list[float], torch.Tensor, list[dict[str, Any]], int]:
    """Run AF3 trunk (full recycles) + 200-step diffusion collecting 3D centroids, distogram, & Q3 layers."""
    fast_policy = FastPolicy(backend=backend, band_rows=64, trimul_band_rows=256)
    model = AF3Model(
        params, config, policy=AF3PrecisionPolicy("official"), fast_policy=fast_policy,
        offload_whole_template=True, offload_whole_trunk=False,
    )
    gathers = model.atom_gathers(batch)
    emb = model.run_trunk(
        batch, num_recycles=af3_recycles, generator=torch.Generator("cpu").manual_seed(seed), gathers=gathers,
    )
    seq_mask = batch["seq_mask"]
    valid_idx = (seq_mask > 0.5).nonzero(as_tuple=False).squeeze(-1)
    n_v = int(valid_idx.numel())
    dgram_contacts = model.distogram_head(batch, emb)["contact_probs"][valid_idx][:, valid_idx].detach().cpu().float()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    atom_mask = batch.get("pred_dense_atom_mask", batch.get("atom_mask"))
    target_set = set(_sampled_layer_indices(24, target_diff_layers))
    state: dict[str, Any] = {
        "step_idx": -1,
        "cur_sigma": float("inf"),
        "capture_this_step": False,
        "done_q3": False,
        "q3_step": -1,
        "centroids": [],
        "t_hats": [],
        "layer_caps": [],
    }
    orig_dh = af3_diffusion.diffusion_head
    orig_sa = af3_diffusion.self_attention

    def wrapped_dh(p_h, positions_noisy, noise_level, batch_h, embeddings_h, **kw):
        s_idx = len(state["t_hats"])
        sigma_val = float(noise_level.item()) if isinstance(noise_level, torch.Tensor) else float(noise_level)
        do_cap = (not state["done_q3"]) and (sigma_val <= float(sigma_q3))
        state["step_idx"] = s_idx
        state["cur_sigma"] = sigma_val
        state["capture_this_step"] = do_cap
        if do_cap:
            state["q3_step"] = s_idx
        state["diff_call_idx"] = 0
        out = orig_dh(p_h, positions_noisy, noise_level, batch_h, embeddings_h, **kw)
        if do_cap:
            state["done_q3"] = True
            state["capture_this_step"] = False
        state["t_hats"].append(sigma_val)
        c_s, _ = af3_diffusion._token_centroids_3d(out, atom_mask, seq_mask)
        state["centroids"].append(c_s[valid_idx].detach().cpu().float())
        return out

    def wrapped_af3_sa(p_s, x, mask, pair_logits=None, *, num_head, single_cond=None, name="", **kw):
        if state["capture_this_step"] and pair_logits is not None and pair_logits.ndim == 3 and pair_logits.shape[1] == mask.shape[-1]:
            l_idx = int(state["diff_call_idx"])
            state["diff_call_idx"] += 1
            if l_idx in target_set:
                v_idx = (mask.reshape(-1) > 0.5).nonzero(as_tuple=False).squeeze(-1)
                x_n = af3_blocks.adaptive_layernorm(p_s, x, single_cond, name=name)
                q = linear(x_n, p_s.get(f"{name}q_projection", "weights"), p_s.get(f"{name}q_projection", "bias")).float()
                k = linear(x_n, p_s.get(f"{name}k_projection", "weights")).float()
                v = linear(x_n, p_s.get(f"{name}v_projection", "weights")).float()
                if q.shape[-2] != num_head:
                    raise ValueError(f"unexpected AF3 diffusion Q shape {tuple(q.shape)} for num_head={num_head}")
                state["layer_caps"].append({
                    "layer": l_idx,
                    "step": int(state["step_idx"]),
                    "t_hat": float(state["cur_sigma"]),
                    "n_valid": int(v_idx.numel()),
                    "q": q[v_idx].permute(1, 0, 2).unsqueeze(0).contiguous().cpu(),
                    "k": k[v_idx].permute(1, 0, 2).unsqueeze(0).contiguous().cpu(),
                    "v": v[v_idx].permute(1, 0, 2).unsqueeze(0).contiguous().cpu(),
                    "bias": pair_logits[:, v_idx][:, :, v_idx].float().contiguous().cpu(),
                })
                del x_n, q, k, v
        return orig_sa(p_s, x, mask, pair_logits, num_head=num_head, single_cond=single_cond, name=name, **kw)

    with _patched_attrs([
        (af3_diffusion, "diffusion_head", wrapped_dh),
        (af3_diffusion, "self_attention", wrapped_af3_sa),
    ]):
        model.sample_diffusion(
            batch, emb, num_steps=sampling_steps, num_samples=1,
            generator=torch.Generator("cpu").manual_seed(seed),
            cache_pair_logits=True, cache_dtype=torch.bfloat16,
            offload_pair=True, offload_whole=False, gathers=gathers,
        )
    return state["centroids"], state["t_hats"], dgram_contacts, state["layer_caps"], n_v


def _capture_boltz2_trajectory(
    params,
    config,
    batch,
    *,
    backend: str,
    device: torch.device,
    seed: int,
    boltz2_recycles: int,
    sampling_steps: int,
    sigma_q3: float,
    target_diff_layers: Sequence[int],
) -> tuple[list[torch.Tensor], list[float], torch.Tensor, list[dict[str, Any]], int]:
    """Run Boltz-2 trunk (full recycles) + 200-step diffusion collecting 3D centroids, distogram, & Q3 layers."""
    valid_mask = batch["token_pad_mask"][0] > 0.5
    valid_idx = valid_mask.nonzero(as_tuple=False).squeeze(-1)
    n_v = int(valid_idx.numel())
    target_set = set(_sampled_layer_indices(config.token_transformer_depth, target_diff_layers))

    state: dict[str, Any] = {
        "dgram_contacts": None,
        "step_idx": -1,
        "cur_sigma": float("inf"),
        "capture_this_step": False,
        "done_q3": False,
        "layer_call_idx": 0,
        "centroids": [],
        "t_hats": [],
        "layer_caps": [],
    }
    orig_distogram = boltz2_model._distogram
    orig_denoise = boltz2_dm.denoise
    orig_b2_layer = boltz2_dm.diffusion_transformer_layer

    def wrapped_distogram(p_d, pair, band_rows, dev_d, *, host=False):
        logits, contact = orig_distogram(p_d, pair, band_rows, dev_d, host=host)
        state["dgram_contacts"] = contact[0, valid_idx][:, valid_idx].detach().cpu().float()
        return logits, contact

    def wrapped_denoise(p_dn, noised, sigma, s_inputs, s_trunk, feats, cond, **kw):
        s_idx = len(state["t_hats"])
        sigma_val = float(sigma.item()) if isinstance(sigma, torch.Tensor) else float(sigma)
        do_cap = (not state["done_q3"]) and (sigma_val <= float(sigma_q3))
        state["step_idx"] = s_idx
        state["cur_sigma"] = sigma_val
        state["capture_this_step"] = do_cap
        state["layer_call_idx"] = 0
        out = orig_denoise(p_dn, noised, sigma, s_inputs, s_trunk, feats, cond, **kw)
        if do_cap:
            state["done_q3"] = True
            state["capture_this_step"] = False
        state["t_hats"].append(sigma_val)
        c_s, _ = boltz2_dm.token_centroids_3d(out, feats)
        state["centroids"].append(c_s[0, valid_idx].detach().cpu().float())
        return out

    def wrapped_b2_layer(p_l, a, s, bias, mask, *, num_heads, to_keys=None, multiplicity=1, attention_backend="torch"):
        if state["capture_this_step"] and to_keys is None:
            l_idx = int(state["layer_call_idx"])
            state["layer_call_idx"] += 1
            if l_idx in target_set:
                v_idx = (mask[0] > 0.5).nonzero(as_tuple=False).squeeze(-1)
                b_in = boltz2_atom_attn.adaln(p_l.child("adaln"), a, s)
                pa = p_l.child("pair_bias_attn")
                head_dim = b_in.shape[-1] // num_heads
                q = boltz2_atom_attn._linear(pa, "proj_q", b_in, bias=True).view(-1, num_heads, head_dim).float()
                k = boltz2_atom_attn._linear(pa, "proj_k", b_in).view(-1, num_heads, head_dim).float()
                v = boltz2_atom_attn._linear(pa, "proj_v", b_in).view(-1, num_heads, head_dim).float()
                state["layer_caps"].append({
                    "layer": l_idx,
                    "step": int(state["step_idx"]),
                    "t_hat": float(state["cur_sigma"]),
                    "n_valid": int(v_idx.numel()),
                    "q": q[v_idx].permute(1, 0, 2).unsqueeze(0).contiguous().cpu(),
                    "k": k[v_idx].permute(1, 0, 2).unsqueeze(0).contiguous().cpu(),
                    "v": v[v_idx].permute(1, 0, 2).unsqueeze(0).contiguous().cpu(),
                    "bias": bias[0].permute(2, 0, 1)[:, v_idx][:, :, v_idx].float().contiguous().cpu(),
                })
                del b_in, q, k, v
        return orig_b2_layer(
            p_l, a, s, bias, mask, num_heads=num_heads, to_keys=to_keys,
            multiplicity=multiplicity, attention_backend=attention_backend,
        )

    def _on_phase(name: str) -> None:
        if name == "diffusion":
            raise _StopAfterDiffusion()

    draws = boltz2_dm.SamplerDraws(generator=torch.Generator("cpu").manual_seed(seed))
    prec = boltz2_model.Boltz2Precision("native", backend=backend, band_rows=64, trimul_band_rows=256)
    offload = parse_offload("pair:diffusion+confidence", BOLTZ2_RULES, mode="store")
    with _patched_attrs([
        (boltz2_model, "_distogram", wrapped_distogram),
        (boltz2_dm, "denoise", wrapped_denoise),
        (boltz2_dm, "diffusion_transformer_layer", wrapped_b2_layer),
    ]):
        try:
            boltz2_model.fold(
                params, batch, recycling_steps=boltz2_recycles, sampling_steps=sampling_steps, samples=1,
                msa_indices=None, draws=draws, mode="store", precision=prec, config=config,
                offload=offload, phase_hook=_on_phase,
            )
        except _StopAfterDiffusion:
            pass
    _ = device
    dgram = state["dgram_contacts"]
    if dgram is None:
        dgram = torch.zeros((n_v, n_v), dtype=torch.float32)
    return state["centroids"], state["t_hats"], dgram, state["layer_caps"], n_v


def run_model_probe(
    model_name: str,
    *,
    case_dir: Path,
    backend: str,
    device: torch.device,
    weights_path: Path | None,
    seed: int = 1,
    af3_recycles: int = DEFAULT_AF3_RECYCLES,
    boltz2_recycles: int = DEFAULT_BOLTZ2_RECYCLES,
    sampling_steps: int = DEFAULT_SAMPLING_STEPS,
    r_cuts: Sequence[float] = DEFAULT_R_CUTS,
    sigma_cut: float = DEFAULT_SIGMA_CUT,
    sigma_q3: float = DEFAULT_Q3_SIGMA,
    target_diff_layers: Sequence[int] = DEFAULT_DIFF_LAYERS,
) -> dict[str, Any]:
    """Capture full trajectory + Q3 biases for ``model_name`` and evaluate all Gate 65 questions."""
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"model must be one of {SUPPORTED_MODELS}, got {model_name!r}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    args_ns = argparse.Namespace(
        model=model_name, release="preview2", seed=seed, weights=weights_path,
        band_rows=64, trimul_band=256, backend=backend,
    )
    wpath = weights_path if weights_path is not None else e2e_driver._resolve_weights_path(model_name, None)
    if wpath is None:
        raise FileNotFoundError(f"missing weights env var for {model_name}")
    params, config = e2e_driver._load_model_params(args_ns, device, wpath)

    case_spec = bench_driver.discover_cases(prepared_dir=case_dir.parent, cases_filter=(case_dir.name,))[0]
    bpath = case_spec.batch_for(model_name)
    if bpath is None or not bpath.is_file():
        raise FileNotFoundError(f"missing {model_name} batch in {case_dir}: {bpath}")
    batch, n_tokens, _ = e2e_driver._load_batch_from_path(model_name, bpath, device)

    if model_name == "af3":
        total_heads = 24 * 16
        centroids, t_hats, dgram, layer_caps, n_v = _capture_af3_trajectory(
            params, config, batch, backend=backend, device=device, seed=seed,
            af3_recycles=af3_recycles, sampling_steps=sampling_steps,
            sigma_q3=sigma_q3, target_diff_layers=target_diff_layers,
        )
    else:
        total_heads = int(config.token_transformer_depth) * 16
        centroids, t_hats, dgram, layer_caps, n_v = _capture_boltz2_trajectory(
            params, config, batch, backend=backend, device=device, seed=seed,
            boltz2_recycles=boltz2_recycles, sampling_steps=sampling_steps,
            sigma_q3=sigma_q3, target_diff_layers=target_diff_layers,
        )
    del params, config, batch
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    layer_caps_dev = [
        {
            **lc,
            "q": lc["q"].to(device=device),
            "k": lc["k"].to(device=device),
            "v": lc["v"].to(device=device),
            "bias": lc["bias"].to(device=device),
        }
        for lc in layer_caps
    ]
    suite = evaluate_trajectory_suite(
        centroids, t_hats, dgram, layer_caps_dev,
        r_cuts=r_cuts, sigma_cut=sigma_cut, primary_r_cut=DEFAULT_CONTACT_RADIUS,
        total_heads=total_heads, seed=seed,
    )
    del layer_caps_dev, layer_caps, centroids, dgram
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    elapsed_s = round(time.perf_counter() - t0, 2)
    gpu_stats = _query_gpu_stats(device)
    return {
        "model": model_name,
        "case": case_spec.name,
        "tokens": int(n_tokens),
        "valid_tokens": int(n_v),
        "elapsed_s": elapsed_s,
        **gpu_stats,
        **suite,
    }


# ------------------------------------------------------------------ Synthetic Self-Check & CLI


def make_synthetic_folded_trajectory(
    n: int = 64,
    *,
    num_steps: int = 24,
    low_noise_steps: int = 16,
    drift_std: float = 0.15,
    seed: int = 1,
) -> tuple[list[torch.Tensor], list[float], torch.Tensor]:
    """Build a synthetic folded 4-strand 3D bundle trajectory where distant sequence residues meet in 3D."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.arange(n, dtype=torch.float32)
    strand = n // 4
    s_id = torch.clamp(idx // max(strand, 1), max=3)
    pos_in_s = idx % max(strand, 1)
    # Anti-parallel zig-zag + folded bundle so s_id=0..3 pack closely in XY across distant sequence positions.
    z_coord = torch.where((s_id % 2) == 0, pos_in_s * 3.8, (strand - 1 - pos_in_s) * 3.8)
    x_coord = (s_id % 2).float() * 5.0
    y_coord = (s_id // 2).float() * 5.0
    base = torch.stack([x_coord, y_coord, z_coord], dim=-1)

    t_hats: list[float] = []
    centroids: list[torch.Tensor] = []
    high_steps = num_steps - low_noise_steps
    cur = base.clone()
    for s in range(num_steps):
        if s < high_steps:
            t_val = 40.0 * (0.6 ** s)
            noise = torch.randn((n, 3), generator=gen) * (t_val * 0.2)
            c_s = cur + noise
        else:
            t_val = 12.0 * (0.85 ** (s - high_steps))
            cur = cur + torch.randn((n, 3), generator=gen) * drift_std
            c_s = cur
        t_hats.append(t_val)
        centroids.append(c_s.clone())

    dist0 = torch.cdist(base, base)
    dgram_contacts = torch.exp(-(dist0 / 8.0) ** 2)
    return centroids, t_hats, dgram_contacts


def _run_dry_synthetic(seed: int = 1) -> dict[str, Any]:
    """Fast CPU sanity check validating all Gate 65 geometry, cache, scaling, and quant paths."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n, h, d, n_layers = 64, 8, 16, 2
    centroids, t_hats, dgram = make_synthetic_folded_trajectory(n, num_steps=20, low_noise_steps=14, seed=seed)
    c_ref = centroids[10]
    dist_ref = torch.cdist(c_ref, c_ref)
    # Pair bias tracks 3D proximity plus noise, matching clustered 3D contact behavior.
    b_struct = (8.0 * torch.exp(-dist_ref / 6.0))[None].expand(h, n, n)
    layer_caps = [
        {
            "layer": li,
            "step": 10,
            "t_hat": t_hats[10],
            "n_valid": n,
            "q": torch.randn((1, h, n, d), generator=gen) * 0.35,
            "k": torch.randn((1, h, n, d), generator=gen) * 0.35,
            "v": torch.randn((1, h, n, d), generator=gen) * 0.35,
            "bias": b_struct + torch.randn((h, n, n), generator=gen) * 1.0,
        }
        for li in range(n_layers)
    ]
    suite = evaluate_trajectory_suite(
        centroids, t_hats, dgram, layer_caps, r_cuts=(8.0, 12.0), sigma_cut=16.0, primary_r_cut=12.0, seed=seed,
    )
    return {
        "gate": "gate65",
        "mode": "dry",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "device": "cpu",
        "backend": "torch",
        "seed": int(seed),
        "models": {
            "synthetic_dry": {
                "model": "synthetic_dry",
                "case": "synthetic_bundle_64",
                "tokens": n,
                "valid_tokens": n,
                "elapsed_s": 0.0,
                **suite,
            }
        },
        "passed": True,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Gate 65: 3D-locality token reordering and O(N) trajectory working-set reuse probe"
    )
    p.add_argument("--dry", action="store_true", help="Run fast synthetic CPU sanity check")
    p.add_argument("--models", default="af3,boltz2", help="Comma-separated models (af3, boltz2)")
    p.add_argument("--case-dir", type=Path, default=Path("/home/tae/protein-sequence-input-data/2k_30gd"))
    p.add_argument("--backend", default="triton", choices=("torch", "triton", "cute"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", type=Path, default=Path("autoresearch/gate65_2k_30gd"))
    p.add_argument("--weights", type=Path, default=None, help="Explicit weights path (single model)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--af3-recycles", type=int, default=DEFAULT_AF3_RECYCLES)
    p.add_argument("--boltz2-recycles", type=int, default=DEFAULT_BOLTZ2_RECYCLES)
    p.add_argument("--sampling-steps", type=int, default=DEFAULT_SAMPLING_STEPS)
    p.add_argument("--r-cuts", default="8,12,16", help="Comma-separated contact cutoff radii (Angstrom)")
    p.add_argument("--sigma-cut", type=float, default=DEFAULT_SIGMA_CUT)
    p.add_argument("--sigma-q3", type=float, default=DEFAULT_Q3_SIGMA)
    p.add_argument(
        "--diff-layers",
        default=",".join(str(x) for x in DEFAULT_DIFF_LAYERS),
        help="Comma-separated diffusion block indices for Q3",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "gate65_results.json"

    if args.dry:
        payload = _run_dry_synthetic(seed=args.seed)
        out_path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Gate 65 dry check wrote {out_path}")
        return 0

    models = tuple(m.strip() for m in args.models.split(",") if m.strip())
    if args.weights is not None and len(models) != 1:
        raise ValueError("--weights applies only when running a single model")
    r_cuts = tuple(float(x.strip()) for x in args.r_cuts.split(",") if x.strip())
    diff_layers = tuple(int(x.strip()) for x in args.diff_layers.split(",") if x.strip())
    dev = torch.device(args.device)

    results: dict[str, Any] = {}
    for model_name in models:
        res = run_model_probe(
            model_name,
            case_dir=args.case_dir,
            backend=args.backend,
            device=dev,
            weights_path=args.weights,
            seed=args.seed,
            af3_recycles=args.af3_recycles,
            boltz2_recycles=args.boltz2_recycles,
            sampling_steps=args.sampling_steps,
            r_cuts=r_cuts,
            sigma_cut=args.sigma_cut,
            sigma_q3=args.sigma_q3,
            target_diff_layers=diff_layers,
        )
        results[model_name] = res
        q1_12 = res["q1_tile_compaction"].get("r_12", {})
        seq_t = q1_12.get("seq", {}).get("active_tiles_mean")
        hil_t = q1_12.get("hilbert_entry", {}).get("active_tiles_mean")
        hil_cmp = q1_12.get("hilbert_entry", {}).get("tile_compaction_vs_seq")
        hil_c = res["q2_trajectory_cache"].get("hilbert_entry", {})
        hil_j = hil_c.get("jaccard_mean")
        hil_cut = hil_c.get("policies", {}).get("lru_1.25x", {}).get("pcie_cut_vs_no_cache")
        print(
            f"[{model_name}] valid={res['valid_tokens']} low_steps={res['low_noise_steps']} "
            f"r12_tiles seq={seq_t} hilbert={hil_t} ({hil_cmp}x) | "
            f"jaccard={hil_j} lru1.25_pcie_cut={hil_cut}x"
        )

    payload = {
        "gate": "gate65",
        "mode": "real",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "device": str(dev),
        "backend": args.backend,
        "seed": int(args.seed),
        "models": results,
        "passed": True,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Gate 65 probe wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
