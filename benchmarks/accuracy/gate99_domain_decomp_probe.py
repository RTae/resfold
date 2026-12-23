"""Gate 99: Concept 1 (#1A) Domain / Chain-Decomposed O(N^3) Co-Folding L2 Proof.

Standalone read-only diagnostic strictly outside ``src/`` testing whether the O(N^3) Pairformer
compute wall (both ``TriAttn`` and ``TriMul``) can be asymptotically broken by exploiting the
sparse 3D domain / chain contact graph discovered causally from the model's own distogram head.

Four falsifiable questions measured on real multi-chain complexes (``4k_10fd`` 8 chains,
``8k_8vb4`` 24 chains) across AF3 and Boltz-2, trunk-only (zero diffusion):

  Q1. Causal graph discovery: Can Pass-0 (or Pass-1 / Prev-Pass) distogram recover the
      Final-Pass 3D domain contact graph without ground-truth or diffusion peeking?
  Q2. Inner-key localization: On both ``TriAttn`` (start & end) and ``TriMul`` (outgoing &
      incoming) across 8 depth-sampled blocks (including AF3 dense Block 31), what are the exact
      asymptotic FLOP fraction (``active_triples / N^3``) and output ``rel_rmse`` / ``cos`` under:
        - Hard domain drop (``drop``) for ``G_union`` (k in N(i) U N(j)), ``G_inter`` (true
          graph triangles k in N(i) & N(j) on active pairs), and ``G_self`` (k in {D_i, D_j});
        - Coarse 1-token-per-domain summary (``coarse``: rank-1 domain-mean for ``TriMul``,
          1 LSE super-token per non-contacting domain for ``TriAttn`` — O(N^2 * M) negligible FLOPs).
  Q3. Outer pair-space activity: How large are ``TriMul`` / ``TriAttn`` updates and cross-recycle
      drift ``||Z^(final) - Z^(0)||`` on distant non-contacting domain pairs ``(D_i, D_j) not in E``
      versus intra-domain and contacting inter-domain pairs?
  Q4. Partition universality: Compare biological chains (``asym_id``) against intra-chain
      contiguous spatial sub-domains (``subdomains_256``, target <= 256 tokens/domain).

Read-only Level-2 measurement only (zero ``src/`` edits, zero Level-4 speed claims).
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
import contextlib  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79  # noqa: E402
from benchmarks.accuracy import gate83_8b_read_compute_isolation as gate83  # noqa: E402
from benchmarks.accuracy import gate93_multipole_attention_l2_probe as gate93  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import _patched_attrs  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels.primitives import layer_norm, linear  # noqa: E402
from src.models.af3 import heads as af3_heads  # noqa: E402
from src.models.af3.config import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.weights import ParamScope  # noqa: E402
from src.models.boltz2 import embedders as boltz2_embedders  # noqa: E402
from src.models.boltz2 import heads as boltz2_heads  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.models.boltz2 import trunk as boltz2_trunk  # noqa: E402
from src.models.boltz2 import weights as boltz2_weights  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402

# ------------------------------------------------------------------ Constants

SUPPORTED_MODELS: tuple[str, ...] = ("af3", "boltz2")
VALID_STAGES: tuple[str, ...] = ("check", "audit")
MAIN_TRUNK_MIN_BLOCKS: int = gate79.MAIN_TRUNK_MIN_BLOCKS

SUBDOMAIN_TARGET: int = 256
SUBDOMAIN_MAX_SINGLE: int = 320

GRAPH_THRESHOLDS: tuple[str, ...] = ("tight_8A", "med_16A", "wide_20A", "twohop_8A")
MASK_MODES: tuple[str, ...] = (
    "union_drop",
    "union_coarse",
    "inter_drop",
    "inter_coarse",
    "self_drop",
    "self_coarse",
)

# Pre-registered Gate 99 GO / NO-GO thresholds (Level-2)
GO_MAX_FLOP_FRAC: float = 0.35
GO_MAX_RMSE: float = 0.05
GO_MIN_RECALL: float = 0.90
PARTIAL_MAX_FLOP_FRAC: float = 0.50
PARTIAL_MAX_RMSE: float = 0.08
NOGO_RMSE: float = 0.10


# ------------------------------------------------------------------ Partitions & Graphs


def build_chain_partition(asym_id: torch.Tensor) -> tuple[torch.Tensor, list[int]]:
    """Map arbitrary ``asym_id`` ``[N_valid]`` to contiguous domain IDs ``0..M-1`` and sizes."""
    a = asym_id.detach().long().cpu()
    if a.ndim != 1 or a.numel() == 0:
        raise ValueError(f"asym_id must be non-empty 1D, got {tuple(a.shape)}")
    # Preserve first-appearance order for deterministic domain IDs.
    order_ids: list[int] = []
    seen: dict[int, int] = {}
    out = torch.empty_like(a)
    for idx, val in enumerate(a.tolist()):
        if val not in seen:
            seen[val] = len(order_ids)
            order_ids.append(val)
        out[idx] = seen[val]
    sizes = [int((out == d).sum().item()) for d in range(len(order_ids))]
    return out, sizes


def build_subdomain_partition(
    chain_ids: torch.Tensor,
    *,
    target_size: int = SUBDOMAIN_TARGET,
    max_single: int = SUBDOMAIN_MAX_SINGLE,
) -> tuple[torch.Tensor, list[int]]:
    """Split each chain > ``max_single`` into contiguous intra-chain sub-domains of ~``target_size``."""
    c_ids = chain_ids.detach().long().cpu()
    n = int(c_ids.numel())
    n_chains = int(c_ids.max().item()) + 1
    out = torch.empty(n, dtype=torch.long)
    sizes: list[int] = []
    dom_cursor = 0
    for c in range(n_chains):
        pos = torch.nonzero(c_ids == c, as_tuple=False).squeeze(-1)
        length = int(pos.numel())
        if length == 0:
            continue
        if length <= max_single:
            out[pos] = dom_cursor
            sizes.append(length)
            dom_cursor += 1
        else:
            k_parts = max(2, int(math.ceil(length / float(target_size))))
            for p in range(k_parts):
                s0 = (p * length) // k_parts
                s1 = ((p + 1) * length) // k_parts
                if s1 > s0:
                    out[pos[s0:s1]] = dom_cursor
                    sizes.append(s1 - s0)
                    dom_cursor += 1
    return out, sizes


def stratified_domain_indices(dom_ids: torch.Tensor, target_count: int) -> torch.Tensor:
    """Select up to ``target_count`` valid indices covering every domain at least once when possible."""
    d = dom_ids.detach().long().cpu()
    n = int(d.numel())
    if target_count >= n:
        return torch.arange(n, dtype=torch.long)
    n_dom = int(d.max().item()) + 1
    dom_positions = [torch.nonzero(d == k, as_tuple=False).squeeze(-1) for k in range(n_dom)]
    non_empty = [k for k in range(n_dom) if dom_positions[k].numel() > 0]
    m_eff = len(non_empty)
    if target_count <= m_eff:
        # Pick evenly spaced domains and take their midpoint token.
        chosen_doms = [non_empty[(i * (m_eff - 1)) // max(target_count - 1, 1)] for i in range(target_count)]
        picks = [int(dom_positions[k][dom_positions[k].numel() // 2].item()) for k in chosen_doms]
        return torch.tensor(sorted(set(picks)), dtype=torch.long)

    # Guarantee 1 per domain, then distribute remaining budget proportionally to domain sizes.
    counts = {k: 1 for k in non_empty}
    rem = target_count - m_eff
    caps = {k: int(dom_positions[k].numel()) - 1 for k in non_empty}
    total_cap = sum(caps.values())
    if rem > 0 and total_cap > 0:
        fracs: list[tuple[float, int]] = []
        allocated = 0
        for k in non_empty:
            exact = rem * (caps[k] / float(total_cap))
            add = min(caps[k], int(math.floor(exact)))
            counts[k] += add
            allocated += add
            fracs.append((exact - add, k))
        leftover = rem - allocated
        fracs.sort(key=lambda t: (-t[0], t[1]))
        for _, k in fracs:
            if leftover <= 0:
                break
            if counts[k] < int(dom_positions[k].numel()):
                counts[k] += 1
                leftover -= 1

    picks: list[int] = []
    for k in non_empty:
        pos = dom_positions[k]
        cnt = counts[k]
        L = int(pos.numel())
        if cnt == 1:
            picks.append(int(pos[L // 2].item()))
        else:
            for j in range(cnt):
                idx = (j * (L - 1)) // (cnt - 1)
                picks.append(int(pos[idx].item()))
    return torch.tensor(sorted(set(picks)), dtype=torch.long)


@torch.no_grad()
def build_domain_graphs(
    dom_ids: torch.Tensor,
    dom_sizes: Sequence[int],
    *,
    p8: torch.Tensor,
    p16: torch.Tensor,
    p20: torch.Tensor,
    edist: torch.Tensor,
) -> dict[str, Any]:
    """Build symmetric reflexive domain adjacency matrices from causal distogram statistics."""
    m = len(dom_sizes)
    d_cpu = dom_ids.detach().long().cpu()
    dev = p8.device
    dom_idx = [torch.nonzero(d_cpu == a, as_tuple=False).squeeze(-1).to(dev) for a in range(m)]

    max_p8 = torch.zeros((m, m), dtype=torch.float32)
    max_p16 = torch.zeros((m, m), dtype=torch.float32)
    max_p20 = torch.zeros((m, m), dtype=torch.float32)
    min_ed = torch.full((m, m), 25.0, dtype=torch.float32)

    for a in range(m):
        ia = dom_idx[a]
        for b in range(a, m):
            ib = dom_idx[b]
            sub8 = p8.index_select(0, ia).index_select(1, ib)
            sub16 = p16.index_select(0, ia).index_select(1, ib)
            sub20 = p20.index_select(0, ia).index_select(1, ib)
            subd = edist.index_select(0, ia).index_select(1, ib)
            v8 = float(sub8.max().item()) if sub8.numel() else 0.0
            v16 = float(sub16.max().item()) if sub16.numel() else 0.0
            v20 = float(sub20.max().item()) if sub20.numel() else 0.0
            vd = float(subd.min().item()) if subd.numel() else 25.0
            max_p8[a, b] = max_p8[b, a] = v8
            max_p16[a, b] = max_p16[b, a] = v16
            max_p20[a, b] = max_p20[b, a] = v20
            min_ed[a, b] = min_ed[b, a] = vd

    eye = torch.eye(m, dtype=torch.bool)
    adj_tight = eye | (max_p8 >= 0.10)
    adj_med = eye | (max_p16 >= 0.20)
    adj_wide = eye | (max_p20 >= 0.30)
    adj_twohop = (adj_tight.float() @ adj_tight.float()) > 0.5

    adjs = {
        "tight_8A": adj_tight,
        "med_16A": adj_med,
        "wide_20A": adj_wide,
        "twohop_8A": adj_twohop,
    }
    stats = {name: compute_graph_flop_stats(adj, dom_sizes) for name, adj in adjs.items()}
    return {
        "m": m,
        "dom_sizes": [int(x) for x in dom_sizes],
        "adjs": adjs,
        "stats": stats,
        "max_p8": max_p8.tolist(),
        "min_edist": [[round(float(x), 2) for x in row] for row in min_ed.tolist()],
    }


def compute_graph_flop_stats(adj: torch.Tensor, dom_sizes: Sequence[int]) -> dict[str, float]:
    """Compute exact token-level pair fraction and O(N^3) triple fractions from ``adj`` and ``dom_sizes``."""
    a = adj.bool().cpu()
    m = int(a.shape[0])
    sz = torch.tensor([int(x) for x in dom_sizes], dtype=torch.float64)
    n_tot = float(sz.sum().item())
    n2 = max(n_tot * n_tot, 1.0)
    n3 = max(n_tot * n_tot * n_tot, 1.0)

    # Active pair fraction: sum_{(a,b) in E} n_a * n_b / N^2
    w_ab = sz[:, None] * sz[None, :]  # [M, M]
    pair_active_frac = float((w_ab * a.double()).sum().item() / n2)

    # Keep masks [M, M, M] where indices are (a=dom(i), b=dom(j), d=dom(k)):
    # union: A[a, d] | A[b, d]
    # inter: A[a, d] & A[b, d]
    # self:  (d == a) | (d == b)
    a_ad = a[:, None, :]  # [M, 1, M]
    a_bd = a[None, :, :]  # [1, M, M]
    eye_m = torch.eye(m, dtype=torch.bool)
    self_mask = eye_m[:, None, :] | eye_m[None, :, :]  # [M, M, M]
    union_mask = a_ad | a_bd
    inter_mask = a_ad & a_bd
    active_ab = a[:, :, None]  # [M, M, 1]

    w_abd = sz[:, None, None] * sz[None, :, None] * sz[None, None, :]

    def _frac(mask: torch.Tensor) -> float:
        return round(float((w_abd * mask.double()).sum().item() / n3), 4)

    off_edges = int((a & (~eye_m)).sum().item()) // 2
    max_off_edges = max((m * (m - 1)) // 2, 1)
    mean_deg = float(a.float().sum(dim=-1).mean().item())
    return {
        "m_domains": m,
        "mean_degree": round(mean_deg, 2),
        "off_diag_edges": off_edges,
        "off_diag_density": round(off_edges / float(max_off_edges), 4),
        "pair_active_frac": round(pair_active_frac, 4),
        "flop_all_pairs_union": _frac(union_mask),
        "flop_all_pairs_self": _frac(self_mask),
        "flop_active_pairs_union": _frac(active_ab & union_mask),
        "flop_active_pairs_inter": _frac(active_ab & inter_mask),
        "flop_active_pairs_self": _frac(active_ab & self_mask),
        "coarse_overhead_frac": round(m / max(n_tot, 1.0), 5),
    }


def compare_causal_graph_recall(
    src_graphs: Mapping[str, Any],
    ref_graphs: Mapping[str, Any],
) -> dict[str, dict[str, float]]:
    """Measure off-diagonal edge recall & precision of causal ``src_graphs`` against final ``ref_graphs``."""
    out: dict[str, dict[str, float]] = {}
    ref_tight = ref_graphs["adjs"]["tight_8A"].bool().cpu()
    m = int(ref_tight.shape[0])
    off = ~torch.eye(m, dtype=torch.bool)
    ref_tight_off = ref_tight & off
    n_ref_tight = int(ref_tight_off.sum().item())

    for name in GRAPH_THRESHOLDS:
        src_a = src_graphs["adjs"][name].bool().cpu() & off
        ref_a = ref_graphs["adjs"][name].bool().cpu() & off
        n_src = int(src_a.sum().item())
        n_ref = int(ref_a.sum().item())
        tp_same = int((src_a & ref_a).sum().item())
        tp_vs_tight = int((src_a & ref_tight_off).sum().item())
        out[name] = {
            "same_thresh_recall": round(tp_same / n_ref, 4) if n_ref > 0 else 1.0,
            "same_thresh_precision": round(tp_same / n_src, 4) if n_src > 0 else 1.0,
            "recall_of_final_8A": round(tp_vs_tight / n_ref_tight, 4) if n_ref_tight > 0 else 1.0,
            "src_off_edges": n_src // 2,
            "ref_off_edges": n_ref // 2,
            "ref_8A_off_edges": n_ref_tight // 2,
        }
    return out


# ------------------------------------------------------------------ Banded Causal Distogram


@torch.no_grad()
def compute_causal_distogram_stats(
    model_name: str,
    params: Any,
    pair: torch.Tensor,  # [N_pad, N_pad, C]
    valid_idx: torch.Tensor,  # [N_valid] on pair.device
    *,
    band_rows: int = 128,
) -> dict[str, torch.Tensor]:
    """Compute ``(p8, p16, p20, edist)`` ``[N_valid, N_valid]`` in bands without materializing ``[N, N, 64]``."""
    dev = pair.device
    n_val = int(valid_idx.numel())

    if model_name == "af3":
        p_disto = ParamScope(params, af3_heads.DISTOGRAM_HEAD_SCOPE)
        w_half = p_disto.get("half_logits", "weights").to(device=dev, dtype=torch.float32)
        num_bins = int(w_half.shape[-1])
        breaks = af3_heads.distogram_bin_edges(num_bins=num_bins, device=dev)
        step = breaks[1] - breaks[0]
        centers = torch.cat([breaks[:1] - 0.5 * step, 0.5 * (breaks[:-1] + breaks[1:]), breaks[-1:] + 0.5 * step])
        bin_tops = torch.cat([breaks, breaks[-1:] + step])
        m8 = af3_heads.contact_bin_mask(breaks).to(device=dev, dtype=torch.float32)
        m16 = (bin_tops <= 16.001).to(torch.float32)
        m20 = (bin_tops <= 20.001).to(torch.float32)
    else:
        p_disto = params.scope("distogram_module")
        breaks = boltz2_weights.native_boundaries().to(device=dev, dtype=torch.float32)
        step = breaks[1] - breaks[0]
        centers = torch.cat([breaks[:1] - 0.5 * step, 0.5 * (breaks[:-1] + breaks[1:]), breaks[-1:] + 0.5 * step])
        bin_tops = torch.cat([breaks, breaks[-1:] + step])
        m8 = torch.zeros(len(centers), device=dev, dtype=torch.float32)
        m8[: boltz2_heads.CONTACT_BINS] = 1.0
        m16 = (bin_tops <= 16.001).to(torch.float32)
        m20 = (bin_tops <= 20.001).to(torch.float32)

    p8 = torch.empty((n_val, n_val), device=dev, dtype=torch.float32)
    p16 = torch.empty((n_val, n_val), device=dev, dtype=torch.float32)
    p20 = torch.empty((n_val, n_val), device=dev, dtype=torch.float32)
    edist = torch.empty((n_val, n_val), device=dev, dtype=torch.float32)

    step_r = max(1, int(band_rows))
    for r0 in range(0, n_val, step_r):
        r1 = min(r0 + step_r, n_val)
        r_ids = valid_idx[r0:r1]
        rows = pair.index_select(0, r_ids).index_select(1, valid_idx).float()  # [R, N_val, C]
        cols = pair.index_select(0, valid_idx).index_select(1, r_ids).float()  # [N_val, R, C]
        if model_name == "af3":
            logits = linear(rows, w_half) + linear(cols, w_half).transpose(0, 1)
        else:
            logits = boltz2_embedders.distogram_rows(p_disto, rows, cols)
        probs = torch.softmax(logits, dim=-1)
        p8[r0:r1] = torch.einsum("ijk,k->ij", probs, m8)
        p16[r0:r1] = torch.einsum("ijk,k->ij", probs, m16)
        p20[r0:r1] = torch.einsum("ijk,k->ij", probs, m20)
        edist[r0:r1] = torch.einsum("ijk,k->ij", probs, centers)
        del rows, cols, logits, probs

    return {"p8": p8, "p16": p16, "p20": p20, "edist": edist}


# ------------------------------------------------------------------ Exact Error Helpers


def _region_error(
    pred: torch.Tensor,  # [R, S, C]
    ref: torch.Tensor,  # [R, S, C]
    region_mask: torch.Tensor,  # [R, S] bool
) -> tuple[float, float]:
    """Return ``(rel_rmse, cosine_sim)`` restricted to ``region_mask``."""
    if not bool(region_mask.any()):
        return 0.0, 1.0
    p_sel = pred[region_mask].reshape(-1)
    r_sel = ref[region_mask].reshape(-1)
    r_norm = float(torch.linalg.vector_norm(r_sel).item())
    if r_norm <= 1e-12:
        return 0.0, 1.0
    diff_norm = float(torch.linalg.vector_norm(p_sel - r_sel).item())
    cos = float(F.cosine_similarity(p_sel, r_sel, dim=0).item())
    return diff_norm / r_norm, cos


def _region_rms(x: torch.Tensor, region_mask: torch.Tensor) -> float:
    if not bool(region_mask.any()):
        return 0.0
    sel = x[region_mask].float()
    return float(torch.sqrt(torch.mean(sel * sel)).item())


def _pair_category_masks(
    dom_i: torch.Tensor,  # [R] long
    dom_j: torch.Tensor,  # [S] long
    adj: torch.Tensor,  # [M, M] bool
) -> dict[str, torch.Tensor]:
    intra = dom_i[:, None] == dom_j[None, :]
    active = adj[dom_i[:, None], dom_j[None, :]]
    contact = active & (~intra)
    distant = ~active
    return {"intra": intra, "contact": contact, "active": active, "distant": distant}


def _domain_keep_mask(
    dom_i: torch.Tensor,  # [R]
    dom_j: torch.Tensor,  # [S]
    adj: torch.Tensor,  # [M, M] bool
    rule: str,
) -> torch.Tensor:
    """Return ``[M, R, S]`` boolean mask: True iff domain ``d`` is kept at fine resolution for pair ``(i, j)``."""
    m = int(adj.shape[0])
    dev = dom_i.device
    d_ar = torch.arange(m, device=dev, dtype=torch.long)[:, None, None]  # [M, 1, 1]
    if rule == "union":
        # A[dom_i[r], d] | A[dom_j[s], d]
        return adj[dom_i, :].T[:, :, None] | adj[dom_j, :].T[:, None, :]
    if rule == "inter":
        return adj[dom_i, :].T[:, :, None] & adj[dom_j, :].T[:, None, :]
    if rule == "self":
        return (d_ar == dom_i[None, :, None]) | (d_ar == dom_j[None, None, :])
    raise ValueError(f"unknown domain mask rule: {rule!r}")


# ------------------------------------------------------------------ Exact TriMul Evaluator


@torch.no_grad()
def extract_trimul_subgrid_operands(
    act: torch.Tensor,  # [N_pad, N_pad, C]
    w: Any,
    valid_idx: torch.Tensor,  # [N_valid]
    i_sel: torch.Tensor,  # [R] indices into valid_idx
    j_sel: torch.Tensor,  # [S] indices into valid_idx
    *,
    outgoing: bool,
    fast_variance: bool,
) -> dict[str, torch.Tensor]:
    """Project exact ``TriMul`` operands for sampled pair subgrid ``(i_sel, j_sel)`` with full valid ``k``.

    Matches ``src/kernels/triangle_multiplication.py:73-80`` for both ``outgoing=True`` and
    ``outgoing=False``.
    """
    dev = act.device
    dt = act.dtype
    c = int(act.shape[-1])
    i_full = valid_idx[i_sel]
    j_full = valid_idx[j_sel]

    ln_s = w.ln_scale.to(device=dev)
    ln_o = w.ln_offset.to(device=dev)
    w_ga = w.w_gate[:, 0::2].to(device=dev, dtype=dt).contiguous()
    w_pa = w.w_projection[:, 0::2].to(device=dev, dtype=dt).contiguous()
    w_gb = w.w_gate[:, 1::2].to(device=dev, dtype=dt).contiguous()
    w_pb = w.w_projection[:, 1::2].to(device=dev, dtype=dt).contiguous()

    def _proj_side(sub: torch.Tensor, wg: torch.Tensor, wp: torch.Tensor) -> torch.Tensor:
        xn = layer_norm(sub, ln_s, ln_o, fast_variance=fast_variance)
        return (torch.sigmoid(linear(xn, wg).float()) * linear(xn, wp).float()).to(dt)

    if outgoing:
        # out[c, i, j] = sum_k a[c, i, k] * b[c, j, k]
        sub_l = act.index_select(0, i_full).index_select(1, valid_idx)  # [R, N_val, C]
        sub_r = act.index_select(0, j_full).index_select(1, valid_idx)  # [S, N_val, C]
        left = _proj_side(sub_l, w_ga, w_pa).permute(2, 0, 1).contiguous()  # [C, R, N_val]
        right = _proj_side(sub_r, w_gb, w_pb).permute(2, 0, 1).contiguous()  # [C, S, N_val]
    else:
        # incoming: out[c, i, j] = sum_k a[c, k, j] * b[c, k, i]
        # left_in[c, i, k] = b[c, k, i] from act[k, i] with b-weights!
        # right_in[c, j, k] = a[c, k, j] from act[k, j] with a-weights!
        sub_l = act.index_select(0, valid_idx).index_select(1, i_full).transpose(0, 1)  # [R, N_val, C]
        sub_r = act.index_select(0, valid_idx).index_select(1, j_full).transpose(0, 1)  # [S, N_val, C]
        left = _proj_side(sub_l, w_gb, w_pb).permute(2, 0, 1).contiguous()  # [C, R, N_val]
        right = _proj_side(sub_r, w_ga, w_pa).permute(2, 0, 1).contiguous()  # [C, S, N_val]

    sub_ij = act.index_select(0, i_full).index_select(1, j_full)  # [R, S, C]
    x_ij = layer_norm(sub_ij, ln_s, ln_o, fast_variance=fast_variance)
    out_gate = torch.sigmoid(linear(x_ij, w.w_gating.to(device=dev, dtype=dt)).float())  # [R, S, C]

    assert left.shape[0] == c and right.shape[0] == c
    return {"left": left, "right": right, "out_gate": out_gate}


@torch.no_grad()
def evaluate_trimul_domain_decomp(
    left: torch.Tensor,  # [C, R, N_val]
    right: torch.Tensor,  # [C, S, N_val]
    out_gate: torch.Tensor,  # [R, S, C]
    w: Any,
    *,
    i_sel: torch.Tensor,  # [R]
    j_sel: torch.Tensor,  # [S]
    partitions: Mapping[str, tuple[torch.Tensor, list[int]]],  # name -> (dom_ids [N_val], dom_sizes)
    graph_bundle: Mapping[str, Mapping[str, Mapping[str, Any]]],  # source -> part_name -> graph_dict
    fast_variance: bool,
) -> dict[str, Any]:
    """Exact L2 domain-decomposition audit for one ``TriMul`` call across all partitions, graphs, and modes."""
    dev = left.device
    c, r_cnt, _ = left.shape
    s_cnt = int(right.shape[1])
    cs = w.center_scale.to(device=dev, dtype=torch.float32)
    co = w.center_offset.to(device=dev, dtype=torch.float32)
    w_out = w.w_output.to(device=dev, dtype=torch.float32)

    def _finish(raw_rsc: torch.Tensor) -> torch.Tensor:
        normed = layer_norm(raw_rsc, cs, co, fast_variance=fast_variance)
        return linear(normed, w_out) * out_gate

    results: dict[str, Any] = {}
    for part_name, (dom_ids_cpu, dom_sizes) in partitions.items():
        m = len(dom_sizes)
        dom_dev = dom_ids_cpu.to(dev)
        dom_i = dom_dev[i_sel]
        dom_j = dom_dev[j_sel]

        # Precompute exact per-domain partial contractions P_exact[d] and rank-1 P_coarse[d] ONCE.
        p_exact = torch.empty((m, r_cnt, s_cnt, c), device=dev, dtype=torch.float32)
        p_coarse = torch.empty((m, r_cnt, s_cnt, c), device=dev, dtype=torch.float32)
        for d in range(m):
            idx_d = torch.nonzero(dom_dev == d, as_tuple=False).squeeze(-1)
            nd = int(idx_d.numel())
            ld = left.index_select(2, idx_d).float()  # [C, R, nd]
            rd = right.index_select(2, idx_d).float()  # [C, S, nd]
            # Exact contraction for domain d: [C, R, nd] @ [C, nd, S] -> [C, R, S] -> [R, S, C]
            p_exact[d] = torch.bmm(ld, rd.transpose(1, 2)).permute(1, 2, 0)
            # Rank-1 domain-mean summary: nd * mean_k(l) * mean_k(r)
            l_bar = ld.mean(dim=-1)  # [C, R]
            r_bar = rd.mean(dim=-1)  # [C, S]
            p_coarse[d] = (float(nd) * (l_bar[:, :, None] * r_bar[:, None, :])).permute(1, 2, 0)

        raw_ref = p_exact.sum(dim=0)  # [R, S, C]
        upd_ref = _finish(raw_ref)

        part_res: dict[str, Any] = {}
        for src_name, src_parts in graph_bundle.items():
            if part_name not in src_parts:
                continue
            gdict = src_parts[part_name]
            src_res: dict[str, Any] = {}
            for th_name in GRAPH_THRESHOLDS:
                adj = gdict["adjs"][th_name].to(dev)
                cats = _pair_category_masks(dom_i, dom_j, adj)
                rms_intra = _region_rms(upd_ref, cats["intra"])
                rms_contact = _region_rms(upd_ref, cats["contact"])
                rms_distant = _region_rms(upd_ref, cats["distant"])

                th_entry: dict[str, Any] = {
                    "update_rms": {
                        "intra": round(rms_intra, 5),
                        "contact": round(rms_contact, 5),
                        "distant": round(rms_distant, 5),
                        "distant_over_intra": round(rms_distant / max(rms_intra, 1e-12), 4),
                    },
                    "modes": {},
                }

                for rule in ("union", "inter", "self"):
                    keep = _domain_keep_mask(dom_i, dom_j, adj, rule)  # [M, R, S]
                    keep_f = keep.unsqueeze(-1).float()
                    raw_drop = (p_exact * keep_f).sum(dim=0)
                    raw_coarse = torch.where(keep.unsqueeze(-1), p_exact, p_coarse).sum(dim=0)

                    for suffix, raw_cand in (("drop", raw_drop), ("coarse", raw_coarse)):
                        upd_cand = _finish(raw_cand)
                        rmse_act, cos_act = _region_error(upd_cand, upd_ref, cats["active"])
                        rmse_intra, _ = _region_error(upd_cand, upd_ref, cats["intra"])
                        rmse_cont, _ = _region_error(upd_cand, upd_ref, cats["contact"])
                        rmse_all, cos_all = _region_error(upd_cand, upd_ref, torch.ones_like(cats["active"]))
                        rmse_dist, _ = _region_error(upd_cand, upd_ref, cats["distant"])
                        th_entry["modes"][f"{rule}_{suffix}"] = {
                            "rel_rmse_active": round(rmse_act, 5),
                            "cos_active": round(cos_act, 6),
                            "rel_rmse_intra": round(rmse_intra, 5),
                            "rel_rmse_contact": round(rmse_cont, 5),
                            "rel_rmse_all": round(rmse_all, 5),
                            "cos_all": round(cos_all, 6),
                            "rel_rmse_distant": round(rmse_dist, 5),
                        }
                src_res[th_name] = th_entry
            part_res[src_name] = src_res
        results[part_name] = part_res
    return results


# ------------------------------------------------------------------ Exact O(M) TriAttn Evaluator


@torch.no_grad()
def extract_triattn_subgrid(
    act: torch.Tensor,  # [N_pad, N_pad, C]
    w: Any,
    valid_idx: torch.Tensor,  # [N_valid]
    r_sel: torch.Tensor,  # [R] outer indices into valid_idx
    q_sel: torch.Tensor,  # [Q] query indices into valid_idx
    *,
    transpose: bool,
    conventions: Any,
    bias_row_chunk: int = 128,
) -> dict[str, torch.Tensor]:
    """Read-only projection of ``TriAttn`` ``(q_sub, k_full, v_full, gate_sub, bias_sub)`` on valid tokens."""
    dev = act.device
    dt = act.dtype
    fv = bool(conventions.triangle_attention_fast_variance)
    heads = int(w.num_heads)
    hd = int(w.q.shape[1])
    dim = hd // heads

    r_full = valid_idx[r_sel]
    q_full = valid_idx[q_sel]
    n_q = int(q_sel.numel())
    n_val = int(valid_idx.numel())

    ln_s = w.norm_scale.to(device=dev)
    ln_o = w.norm_offset.to(device=dev)
    w_bias_t = w.pair_bias.to(device=dev, dtype=dt)

    # 1. Shared bias [H, Q, N_val] respecting AF3 vs Boltz-2 transpose convention.
    bias_sub = torch.empty((heads, n_q, n_val), device=dev, dtype=torch.float32)
    trans_bias = bool(transpose) and (not bool(conventions.bias_from_untransposed))
    for q0 in range(0, n_q, max(1, int(bias_row_chunk))):
        q1 = min(q0 + max(1, int(bias_row_chunk)), n_q)
        q_ids = q_full[q0:q1]
        if trans_bias:
            sub = act.index_select(0, valid_idx).index_select(1, q_ids)  # [N_val, qc, C]
            xn = layer_norm(sub, ln_s, ln_o, fast_variance=fv)
            b_part = linear(xn, w_bias_t).float()  # [N_val, qc, H]
            bias_sub[:, q0:q1, :] = b_part.permute(2, 1, 0)
        else:
            sub = act.index_select(0, q_ids).index_select(1, valid_idx)  # [qc, N_val, C]
            xn = layer_norm(sub, ln_s, ln_o, fast_variance=fv)
            b_part = linear(xn, w_bias_t).float()  # [qc, N_val, H]
            bias_sub[:, q0:q1, :] = b_part.permute(2, 0, 1)
        del sub, xn, b_part

    # 2. Sampled rows/cols -> q_sub [R, H, Q, D], k_full/v_full [R, H, N_val, D], gate_sub [R, Q, HD]
    if transpose:
        rows_v = act.index_select(0, valid_idx).index_select(1, r_full).transpose(0, 1).contiguous()  # [R, N_val, C]
    else:
        rows_v = act.index_select(0, r_full).index_select(1, valid_idx).contiguous()  # [R, N_val, C]

    xn = layer_norm(rows_v, ln_s, ln_o, fast_variance=fv)
    w_qkvg = torch.cat([w.q, w.k, w.v, w.gate], dim=1).to(device=dev, dtype=dt)
    proj = linear(xn, w_qkvg)  # [R, N_val, 4*HD]
    q_all, k_all, v_all, g_all = proj.split(hd, dim=-1)

    q_sub = q_all.index_select(1, q_sel).unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).float().contiguous()
    k_full = k_all.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).float().contiguous()
    v_full = v_all.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).float().contiguous()
    gate_sub = g_all.index_select(1, q_sel).float().contiguous()  # [R, Q, HD]
    del rows_v, xn, proj, q_all, k_all, v_all, g_all

    return {
        "q_sub": q_sub,
        "k_full": k_full,
        "v_full": v_full,
        "gate_sub": gate_sub,
        "bias_sub": bias_sub,
    }


@torch.no_grad()
def evaluate_triattn_domain_decomp(
    q_sub: torch.Tensor,  # [R, H, Q, D]
    k_full: torch.Tensor,  # [R, H, N_val, D]
    v_full: torch.Tensor,  # [R, H, N_val, D]
    gate_sub: torch.Tensor,  # [R, Q, HD]
    bias_sub: torch.Tensor,  # [H, Q, N_val]
    w_out: torch.Tensor,  # [HD, C]
    *,
    r_sel: torch.Tensor,  # [R]
    q_sel: torch.Tensor,  # [Q]
    partitions: Mapping[str, tuple[torch.Tensor, list[int]]],
    graph_bundle: Mapping[str, Mapping[str, Mapping[str, Any]]],
    scale: float,
) -> dict[str, Any]:
    """Exact O(M) domain-LogSumExp evaluation of ``TriAttn`` under hard drop and 1-token coarse FMM."""
    dev = q_sub.device
    r_cnt, h_cnt, q_cnt, dim = q_sub.shape
    hd = h_cnt * dim
    w_out_f = w_out.to(device=dev, dtype=torch.float32)
    sig_gate = torch.sigmoid(gate_sub)  # [R, Q, HD]

    # Exact reference attention output [R, Q, HD] and post-gate update [R, Q, C]
    o_ref_all = torch.empty((r_cnt, h_cnt, q_cnt, dim), device=dev, dtype=torch.float32)

    # Precompute domain-level exact summaries for each partition cleanly in ONE pass over r_cnt.
    part_cache: dict[str, dict[str, torch.Tensor]] = {}
    for part_name, (dom_ids_cpu, dom_sizes) in partitions.items():
        m = len(dom_sizes)
        dom_dev = dom_ids_cpu.to(dev)
        dom_idx = [torch.nonzero(dom_dev == d, as_tuple=False).squeeze(-1) for d in range(m)]
        # Bias LSE per domain [M, H, Q] is shared across all outer rows r!
        lse_b_dom = torch.empty((m, h_cnt, q_cnt), device=dev, dtype=torch.float32)
        for d in range(m):
            bd = bias_sub.index_select(2, dom_idx[d])
            lse_b_dom[d] = torch.logsumexp(bd, dim=-1)

        part_cache[part_name] = {
            "dom_dev": dom_dev,
            "lse_b_dom": lse_b_dom,
            "lse_dom": torch.empty((r_cnt, m, h_cnt, q_cnt), device=dev, dtype=torch.float32),
            "o_dom": torch.empty((r_cnt, m, h_cnt, q_cnt, dim), device=dev, dtype=torch.float32),
            "mass_dom": torch.empty((r_cnt, m, h_cnt, q_cnt), device=dev, dtype=torch.float32),
            "lse_coarse": torch.empty((r_cnt, m, h_cnt, q_cnt), device=dev, dtype=torch.float32),
            "v_bar": torch.empty((r_cnt, m, h_cnt, dim), device=dev, dtype=torch.float32),
            "_dom_idx": dom_idx,  # type: ignore[dict-item]
        }

    for r in range(r_cnt):
        qr = q_sub[r]  # [H, Q, D]
        kr = k_full[r]  # [H, N_val, D]
        vr = v_full[r]  # [H, N_val, D]
        sr = torch.einsum("hqd,hkd->hqk", qr, kr) * float(scale) + bias_sub  # [H, Q, N_val]
        mr = sr.max(dim=-1, keepdim=True).values
        pr = torch.softmax(sr - mr, dim=-1)
        o_ref_all[r] = torch.einsum("hqk,hkd->hqd", pr, vr)

        for part_name, pcache in part_cache.items():
            dom_idx = pcache["_dom_idx"]
            lse_b_dom = pcache["lse_b_dom"]
            for d, idx_d in enumerate(dom_idx):
                sd = sr.index_select(2, idx_d)  # [H, Q, nd]
                kd = kr.index_select(1, idx_d)  # [H, nd, D]
                vd = vr.index_select(1, idx_d)  # [H, nd, D]
                md = sd.max(dim=-1, keepdim=True).values
                ed = torch.exp(sd - md)
                ed_sum = ed.sum(dim=-1)  # [H, Q]
                pcache["lse_dom"][r, d] = md.squeeze(-1) + torch.log(ed_sum.clamp_min(1e-38))
                pcache["o_dom"][r, d] = torch.einsum("hqk,hkd->hqd", ed / ed_sum.clamp_min(1e-38).unsqueeze(-1), vd)
                pcache["mass_dom"][r, d] = pr.index_select(2, idx_d).sum(dim=-1)

                k_bar = kd.mean(dim=1)  # [H, D]
                v_bar = vd.mean(dim=1)  # [H, D]
                pcache["v_bar"][r, d] = v_bar
                pcache["lse_coarse"][r, d] = torch.einsum("hqd,hd->hq", qr, k_bar) * float(scale) + lse_b_dom[d]
        del sr, mr, pr

    o_ref_flat = o_ref_all.permute(0, 2, 1, 3).reshape(r_cnt, q_cnt, hd)
    upd_ref = linear(o_ref_flat * sig_gate, w_out_f)  # [R, Q, C]

    results: dict[str, Any] = {}
    for part_name, pcache in part_cache.items():
        dom_dev = pcache["dom_dev"]
        dom_r = dom_dev[r_sel]  # [R]
        dom_q = dom_dev[q_sel]  # [Q]
        # Transpose domain summaries to [M, R, H, Q] and [M, R, H, Q, D] for clean O(M) broadcasting
        lse_dom = pcache["lse_dom"].permute(1, 0, 2, 3)  # [M, R, H, Q]
        o_dom = pcache["o_dom"].permute(1, 0, 2, 3, 4)  # [M, R, H, Q, D]
        mass_dom = pcache["mass_dom"].permute(1, 0, 2, 3)  # [M, R, H, Q]
        lse_coarse = pcache["lse_coarse"].permute(1, 0, 2, 3)  # [M, R, H, Q]
        v_bar = pcache["v_bar"].permute(1, 0, 2, 3).unsqueeze(3)  # [M, R, H, 1, D]

        part_res: dict[str, Any] = {}
        for src_name, src_parts in graph_bundle.items():
            if part_name not in src_parts:
                continue
            gdict = src_parts[part_name]
            src_res: dict[str, Any] = {}
            for th_name in GRAPH_THRESHOLDS:
                adj = gdict["adjs"][th_name].to(dev)
                cats = _pair_category_masks(dom_r, dom_q, adj)
                rms_intra = _region_rms(upd_ref, cats["intra"])
                rms_contact = _region_rms(upd_ref, cats["contact"])
                rms_distant = _region_rms(upd_ref, cats["distant"])

                th_entry: dict[str, Any] = {
                    "update_rms": {
                        "intra": round(rms_intra, 5),
                        "contact": round(rms_contact, 5),
                        "distant": round(rms_distant, 5),
                        "distant_over_intra": round(rms_distant / max(rms_intra, 1e-12), 4),
                    },
                    "modes": {},
                }

                for rule in ("union", "inter", "self"):
                    keep = _domain_keep_mask(dom_r, dom_q, adj, rule)  # [M, R, Q]
                    keep_hq = keep.unsqueeze(2)  # [M, R, 1, Q]

                    # Softmax mass captured by kept fine domains
                    kept_mass = (mass_dom * keep_hq.float()).sum(dim=0)  # [R, H, Q]
                    km_active = float(kept_mass.permute(0, 2, 1)[cats["active"]].mean().item()) if bool(cats["active"].any()) else 1.0
                    km_all = float(kept_mass.mean().item())

                    # 1) Hard domain drop (guard empty inter sets on distant pairs with zero output)
                    has_any = keep.any(dim=0)  # [R, Q]
                    lse_d = lse_dom.masked_fill(~keep_hq, float("-inf"))
                    m_d = lse_d.max(dim=0, keepdim=True).values
                    m_d_safe = torch.where(has_any[None, :, None, :], m_d, torch.zeros_like(m_d))
                    w_d = torch.where(keep_hq, torch.exp(lse_d - m_d_safe), torch.zeros_like(lse_d))
                    w_d = w_d / w_d.sum(dim=0, keepdim=True).clamp_min(1e-38)
                    o_drop = (w_d.unsqueeze(-1) * o_dom).sum(dim=0)  # [R, H, Q, D]

                    # 2) Coarse FMM (1 summary token per non-kept domain)
                    lse_c = torch.where(keep_hq, lse_dom, lse_coarse)
                    w_c = torch.softmax(lse_c - lse_c.max(dim=0, keepdim=True).values, dim=0)
                    o_val_c = torch.where(keep_hq.unsqueeze(-1), o_dom, v_bar.expand_as(o_dom))
                    o_coarse = (w_c.unsqueeze(-1) * o_val_c).sum(dim=0)  # [R, H, Q, D]

                    for suffix, o_cand in (("drop", o_drop), ("coarse", o_coarse)):
                        o_cand_flat = o_cand.permute(0, 2, 1, 3).reshape(r_cnt, q_cnt, hd)
                        # Measure BOTH pre-gate attention output RMSE and post-gate update RMSE!
                        attn_rmse_act, attn_cos_act = _region_error(o_cand_flat, o_ref_flat, cats["active"])
                        attn_rmse_all, attn_cos_all = _region_error(
                            o_cand_flat, o_ref_flat, torch.ones_like(cats["active"])
                        )
                        upd_cand = linear(o_cand_flat * sig_gate, w_out_f)
                        rmse_act, cos_act = _region_error(upd_cand, upd_ref, cats["active"])
                        rmse_intra, _ = _region_error(upd_cand, upd_ref, cats["intra"])
                        rmse_cont, _ = _region_error(upd_cand, upd_ref, cats["contact"])
                        rmse_all, cos_all = _region_error(upd_cand, upd_ref, torch.ones_like(cats["active"]))
                        rmse_dist, _ = _region_error(upd_cand, upd_ref, cats["distant"])
                        th_entry["modes"][f"{rule}_{suffix}"] = {
                            "kept_mass_active": round(km_active, 5),
                            "kept_mass_all": round(km_all, 5),
                            "attn_rel_rmse_active": round(attn_rmse_act, 5),
                            "attn_cos_active": round(attn_cos_act, 6),
                            "attn_rel_rmse_all": round(attn_rmse_all, 5),
                            "rel_rmse_active": round(rmse_act, 5),
                            "cos_active": round(cos_act, 6),
                            "rel_rmse_intra": round(rmse_intra, 5),
                            "rel_rmse_contact": round(rmse_cont, 5),
                            "rel_rmse_all": round(rmse_all, 5),
                            "cos_all": round(cos_all, 6),
                            "rel_rmse_distant": round(rmse_dist, 5),
                        }
                src_res[th_name] = th_entry
            part_res[src_name] = src_res
        results[part_name] = part_res
    return results


# ------------------------------------------------------------------ Live Trunk Observer


@contextlib.contextmanager
def patch_gate99_observers(
    model_name: str,
    params: Any,
    *,
    valid_idx: torch.Tensor,
    partitions: Mapping[str, tuple[torch.Tensor, list[int]]],
    i_sel: torch.Tensor,
    j_sel: torch.Tensor,
    r_sel: torch.Tensor,
    q_sel: torch.Tensor,
    final_pass: int,
    band_rows: int = 128,
):
    """Read-only observer patching ``trunk_gpu`` for causal distograms, ``TriMul``, and ``TriAttn``."""
    orig_pf = trunk_gpu.pairformer_stack
    orig_tm = trunk_gpu.triangle_multiplication
    orig_ta = trunk_gpu.triangle_attention

    state: dict[str, Any] = {
        "pf_pass": 0,
        "in_final_pf": False,
        "pf_blk": -1,
        "pf_targets": set(),
        "graphs": {},  # pass0, pass1, prev_pass, final -> part_name -> graph_dict
        "z0_sub": None,
        "zfinal_sub": None,
        "trimul_obs": [],
        "triattn_obs": [],
    }
    i_full = valid_idx[i_sel]
    j_full = valid_idx[j_sel]

    def _capture_pass_graphs(label: str, pair_w: torch.Tensor) -> None:
        t0 = time.perf_counter()
        dstats = compute_causal_distogram_stats(model_name, params, pair_w, valid_idx, band_rows=band_rows)
        per_part: dict[str, Any] = {}
        for pname, (dom_ids, dom_sizes) in partitions.items():
            per_part[pname] = build_domain_graphs(
                dom_ids, dom_sizes, p8=dstats["p8"], p16=dstats["p16"], p20=dstats["p20"], edist=dstats["edist"]
            )
        state["graphs"][label] = per_part
        del dstats
        print(
            f"[Gate99] {model_name} captured causal distogram '{label}' in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )

    @torch.no_grad()
    def w_pf(blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace=False, extra_logit_bias=None):
        if len(blocks) < MAIN_TRUNK_MIN_BLOCKS:
            return orig_pf(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )
        p_idx = int(state["pf_pass"])
        state["pf_pass"] = p_idx + 1
        is_final = p_idx == final_pass

        if not is_final:
            pair_w, single_w = orig_pf(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )
            if p_idx == 0:
                _capture_pass_graphs("pass0", pair_w)
                state["z0_sub"] = pair_w.index_select(0, i_full).index_select(1, j_full).float().cpu()
            if p_idx == 1:
                _capture_pass_graphs("pass1", pair_w)
            if final_pass >= 2 and p_idx == final_pass - 1:
                _capture_pass_graphs("prev_pass", pair_w)
            return pair_w, single_w

        # Final pass: observe 8 depth-sampled blocks for both TriMul and TriAttn using strictly causal graphs!
        state["in_final_pf"] = True
        state["pf_targets"] = set(gate93.select_triattn_sample_blocks(len(blocks)))
        pair_w = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
        single_w = trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False) if single is not None else None
        try:
            for b_idx, blk_w in enumerate(blocks):
                state["pf_blk"] = b_idx
                pair_w, single_w = trunk_gpu._pairformer_iteration(
                    blk_w, pair_w, pair_mask, single_w, seq_mask, policy, conventions, extra_logit_bias
                )
        finally:
            state["in_final_pf"] = False

        _capture_pass_graphs("final", pair_w)
        state["zfinal_sub"] = pair_w.index_select(0, i_full).index_select(1, j_full).float().cpu()
        return pair_w, single_w

    def _causal_graph_sources() -> dict[str, Mapping[str, Any]]:
        out: dict[str, Mapping[str, Any]] = {}
        if "pass0" in state["graphs"]:
            out["pass0"] = state["graphs"]["pass0"]
        if "prev_pass" in state["graphs"]:
            out["prev_pass"] = state["graphs"]["prev_pass"]
        elif "pass1" in state["graphs"]:
            out["prev_pass"] = state["graphs"]["pass1"]
        return out

    @torch.no_grad()
    def w_tm(w, act, pair_mask, *, outgoing: bool, policy, conventions):
        if state["in_final_pf"] and int(state["pf_blk"]) in state["pf_targets"]:
            g_sources = _causal_graph_sources()
            if g_sources:
                t0 = time.perf_counter()
                ops = extract_trimul_subgrid_operands(
                    act, w, valid_idx, i_sel, j_sel,
                    outgoing=outgoing,
                    fast_variance=bool(conventions.triangle_multiplication_fast_variance),
                )
                met = evaluate_trimul_domain_decomp(
                    ops["left"], ops["right"], ops["out_gate"], w,
                    i_sel=i_sel, j_sel=j_sel,
                    partitions=partitions,
                    graph_bundle=g_sources,
                    fast_variance=bool(conventions.triangle_multiplication_fast_variance),
                )
                state["trimul_obs"].append({
                    "block_idx": int(state["pf_blk"]),
                    "direction": "out" if outgoing else "in",
                    "observer_s": round(time.perf_counter() - t0, 4),
                    "metrics": met,
                })
                del ops
        return orig_tm(w, act, pair_mask, outgoing=outgoing, policy=policy, conventions=conventions)

    @torch.no_grad()
    def w_ta(w, act, pair_mask, *, transpose: bool, policy, conventions):
        if state["in_final_pf"] and int(state["pf_blk"]) in state["pf_targets"]:
            g_sources = _causal_graph_sources()
            if g_sources:
                t0 = time.perf_counter()
                sub = extract_triattn_subgrid(
                    act, w, valid_idx, r_sel, q_sel,
                    transpose=transpose,
                    conventions=conventions,
                )
                scale = float(sub["q_sub"].shape[-1]) ** -0.5
                met = evaluate_triattn_domain_decomp(
                    sub["q_sub"], sub["k_full"], sub["v_full"], sub["gate_sub"], sub["bias_sub"], w.output,
                    r_sel=r_sel, q_sel=q_sel,
                    partitions=partitions,
                    graph_bundle=g_sources,
                    scale=scale,
                )
                state["triattn_obs"].append({
                    "block_idx": int(state["pf_blk"]),
                    "direction": "end" if transpose else "start",
                    "observer_s": round(time.perf_counter() - t0, 4),
                    "metrics": met,
                })
                del sub
        return orig_ta(w, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)

    patches = [
        (trunk_gpu, "pairformer_stack", w_pf),
        (trunk_gpu, "triangle_multiplication", w_tm),
        (trunk_gpu, "triangle_attention", w_ta),
    ]
    with _patched_attrs(patches):
        yield state


# ------------------------------------------------------------------ Aggregation & Reporting


def _mean(vals: Sequence[float]) -> float:
    return round(float(sum(vals) / len(vals)), 4) if vals else 0.0


def _med(vals: Sequence[float]) -> float:
    return round(float(statistics.median(vals)), 4) if vals else 0.0


def _summarize_op_observations(
    obs: Sequence[Mapping[str, Any]],
    *,
    partitions: Sequence[str],
    sources: Sequence[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {"count": len(obs)}
    for pname in partitions:
        p_out: dict[str, Any] = {}
        for src in sources:
            s_out: dict[str, Any] = {}
            for th in GRAPH_THRESHOLDS:
                sub = [o["metrics"][pname][src][th] for o in obs if pname in o["metrics"] and src in o["metrics"][pname]]
                if not sub:
                    continue
                rms_intra = _mean([x["update_rms"]["intra"] for x in sub])
                rms_cont = _mean([x["update_rms"]["contact"] for x in sub])
                rms_dist = _mean([x["update_rms"]["distant"] for x in sub])
                modes_sum: dict[str, Any] = {}
                for mode in MASK_MODES:
                    ms = [x["modes"][mode] for x in sub]
                    entry: dict[str, float] = {
                        "rel_rmse_active_mean": _mean([m["rel_rmse_active"] for m in ms]),
                        "rel_rmse_active_max": round(max(m["rel_rmse_active"] for m in ms), 4),
                        "cos_active_mean": _mean([m["cos_active"] for m in ms]),
                        "rel_rmse_intra_mean": _mean([m["rel_rmse_intra"] for m in ms]),
                        "rel_rmse_contact_mean": _mean([m["rel_rmse_contact"] for m in ms]),
                        "rel_rmse_all_mean": _mean([m["rel_rmse_all"] for m in ms]),
                        "rel_rmse_distant_mean": _mean([m["rel_rmse_distant"] for m in ms]),
                    }
                    if "kept_mass_active" in ms[0]:
                        entry["kept_mass_active_mean"] = _mean([m["kept_mass_active"] for m in ms])
                        entry["attn_rel_rmse_active_mean"] = _mean([m["attn_rel_rmse_active"] for m in ms])
                    modes_sum[mode] = entry
                s_out[th] = {
                    "update_rms": {
                        "intra": rms_intra,
                        "contact": rms_cont,
                        "distant": rms_dist,
                        "distant_over_intra": round(rms_dist / max(rms_intra, 1e-12), 4),
                    },
                    "modes": modes_sum,
                }
            p_out[src] = s_out
        out[pname] = p_out
    return out


def _per_block_profile(
    obs: Sequence[Mapping[str, Any]],
    *,
    part_name: str,
    src_name: str,
    th_name: str,
) -> list[dict[str, Any]]:
    by_blk: dict[int, list[Mapping[str, Any]]] = {}
    for o in obs:
        if part_name in o["metrics"] and src_name in o["metrics"][part_name]:
            by_blk.setdefault(int(o["block_idx"]), []).append(o["metrics"][part_name][src_name][th_name])
    rows: list[dict[str, Any]] = []
    for b in sorted(by_blk):
        items = by_blk[b]
        row: dict[str, Any] = {
            "block": b,
            "union_drop_act": _mean([x["modes"]["union_drop"]["rel_rmse_active"] for x in items]),
            "union_coarse_act": _mean([x["modes"]["union_coarse"]["rel_rmse_active"] for x in items]),
            "inter_drop_act": _mean([x["modes"]["inter_drop"]["rel_rmse_active"] for x in items]),
            "inter_coarse_act": _mean([x["modes"]["inter_coarse"]["rel_rmse_active"] for x in items]),
            "self_drop_act": _mean([x["modes"]["self_drop"]["rel_rmse_active"] for x in items]),
            "self_coarse_act": _mean([x["modes"]["self_coarse"]["rel_rmse_active"] for x in items]),
            "distant_over_intra": _mean([x["update_rms"]["distant_over_intra"] for x in items]),
        }
        if "kept_mass_active" in items[0]["modes"]["union_drop"]:
            row["union_mass_act"] = _mean([x["modes"]["union_drop"]["kept_mass_active"] for x in items])
            row["inter_mass_act"] = _mean([x["modes"]["inter_drop"]["kept_mass_active"] for x in items])
        rows.append(row)
    return rows


def _compute_cross_recycle_drift(
    z0_sub: torch.Tensor | None,
    zfinal_sub: torch.Tensor | None,
    dom_ids: torch.Tensor,
    i_sel: torch.Tensor,
    j_sel: torch.Tensor,
    final_adj_8a: torch.Tensor,
) -> dict[str, float]:
    if z0_sub is None or zfinal_sub is None:
        return {}
    dom_i = dom_ids[i_sel.cpu()]
    dom_j = dom_ids[j_sel.cpu()]
    cats = _pair_category_masks(dom_i, dom_j, final_adj_8a.cpu())
    dz = zfinal_sub - z0_sub
    out: dict[str, float] = {}
    for name in ("intra", "contact", "distant"):
        m = cats[name]
        z0_r = _region_rms(z0_sub, m)
        zf_r = _region_rms(zfinal_sub, m)
        dz_r = _region_rms(dz, m)
        out[f"{name}_z0_rms"] = round(z0_r, 4)
        out[f"{name}_zfinal_rms"] = round(zf_r, 4)
        out[f"{name}_drift_rms"] = round(dz_r, 4)
        out[f"{name}_rel_drift"] = round(dz_r / max(zf_r, 1e-12), 4)
    return out


def _decide_verdict(
    trimul_sum: Mapping[str, Any],
    triattn_sum: Mapping[str, Any],
    graph_stats_by_src: Mapping[str, Mapping[str, Any]],
    causal_recall: Mapping[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Apply pre-registered Gate 99 GO / PARTIAL / NO-GO criteria objectively across all settings."""
    best_go: dict[str, Any] | None = None
    best_partial: dict[str, Any] | None = None

    for pname in ("chains", "subdomains_256"):
        if pname not in trimul_sum or pname not in triattn_sum:
            continue
        for src in ("pass0", "prev_pass"):
            if src not in trimul_sum[pname] or src not in triattn_sum[pname]:
                continue
            src_gstats = (graph_stats_by_src.get(src) or {}).get(pname) or {}
            for th in GRAPH_THRESHOLDS:
                tm_th = trimul_sum[pname][src].get(th)
                ta_th = triattn_sum[pname][src].get(th)
                gstat = src_gstats.get(th)
                if not tm_th or not ta_th or not gstat:
                    continue
                rec_map = (causal_recall.get(pname) or {}).get(src) or {}
                rec8 = float((rec_map.get(th) or {}).get("recall_of_final_8A", 1.0))

                # Evaluate key-restricted modes (all pairs vs active pairs)
                candidates = [
                    ("union_drop", "active", gstat["flop_active_pairs_union"]),
                    ("union_coarse", "active", gstat["flop_active_pairs_union"]),
                    ("inter_drop", "active", gstat["flop_active_pairs_inter"]),
                    ("inter_coarse", "active", gstat["flop_active_pairs_inter"]),
                    ("self_coarse", "active", gstat["flop_active_pairs_self"]),
                    ("union_drop", "all", gstat["flop_all_pairs_union"]),
                    ("union_coarse", "all", gstat["flop_all_pairs_union"]),
                ]
                for mode, scope, flop_frac in candidates:
                    key = "rel_rmse_active_mean" if scope == "active" else "rel_rmse_all_mean"
                    tm_rmse = float(tm_th["modes"][mode][key])
                    ta_rmse = float(ta_th["modes"][mode][key])
                    worst_rmse = max(tm_rmse, ta_rmse)
                    cand = {
                        "partition": pname,
                        "source": src,
                        "threshold": th,
                        "mode": mode,
                        "pair_scope": scope,
                        "flop_frac": flop_frac,
                        "speedup_ceiling": round(1.0 / max(flop_frac, 1e-6), 2),
                        "trimul_rmse": tm_rmse,
                        "triattn_rmse": ta_rmse,
                        "recall_final_8A": rec8,
                    }
                    if flop_frac <= GO_MAX_FLOP_FRAC and worst_rmse <= GO_MAX_RMSE and rec8 >= GO_MIN_RECALL:
                        if best_go is None or flop_frac < best_go["flop_frac"]:
                            best_go = cand
                    elif flop_frac <= PARTIAL_MAX_FLOP_FRAC and worst_rmse <= PARTIAL_MAX_RMSE:
                        if best_partial is None or flop_frac < best_partial["flop_frac"]:
                            best_partial = cand

    if best_go is not None:
        return "GO_DOMAIN_DECOMP_L3", best_go
    if best_partial is not None:
        return "PARTIAL_GO_DOMAIN_DECOMP", best_partial
    return "NOGO_GLOBAL_DOMAIN_COUPLING", {}


def _render_report(doc: Mapping[str, Any]) -> str:
    lines = [
        "# Gate 99: Concept 1 (#1A) Domain / Chain-Decomposed O(N^3) Co-Folding L2 Proof",
        "",
        f"- Commit: `{doc.get('commit')}` | Host: `{doc.get('hostname')}` | GPU: `{doc.get('gpu_name')}`",
        f"- Seed: `{doc.get('seed')}` | Trunk-only (zero diffusion)",
        "",
    ]
    for run_key, rdoc in (doc.get("runs") or {}).items():
        if rdoc.get("status") != "ok":
            lines.extend([f"## {run_key} — STATUS: {rdoc.get('status')}", f"- Error: `{rdoc.get('error')}`", ""])
            continue
        verdict = rdoc.get("verdict_99", "UNKNOWN")
        best = rdoc.get("best_operating_point") or {}
        lines.extend([
            f"## {run_key} — Verdict: **{verdict}** (valid tokens `{rdoc['n_valid']}`, wall `{rdoc['wall_s']} s`)",
            "",
            f"- Biological chains (`asym_id`): `M = {rdoc['partitions']['chains']['m']}`, sizes `{rdoc['partitions']['chains']['sizes']}`",
            f"- Sub-domains (`<=256` intra-chain): `M = {rdoc['partitions']['subdomains_256']['m']}`, sizes `{rdoc['partitions']['subdomains_256']['sizes']}`",
        ])
        if best:
            lines.append(
                f"- Best operating point: `{best['partition']}` / `{best['source']}` / `{best['threshold']}` / "
                f"`{best['mode']}` (`{best['pair_scope']}` pairs): FLOP frac `{100*best['flop_frac']:.1f}%` "
                f"(`{best['speedup_ceiling']}x` ceiling), `TriMul RMSE={best['trimul_rmse']:.4f}`, "
                f"`TriAttn RMSE={best['triattn_rmse']:.4f}`, recall `{100*best['recall_final_8A']:.1f}%`"
            )

        lines.extend(["", "### Q1. Causal Graph Discovery (Pass-0 / Pass-1 / Prev-Pass vs Final-Pass 8A Contacts)", ""])
        lines.append("| Partition | Source | Threshold | Final 8A Recall | Same-Thresh Precision | Active Pairs | Active-Pair Union FLOPs | Active-Pair Inter FLOPs | All-Pair Union FLOPs |")
        lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for pname in ("chains", "subdomains_256"):
            for src in ("pass0", "pass1", "prev_pass"):
                rmap = (rdoc.get("causal_recall") or {}).get(pname, {}).get(src)
                smap = (rdoc.get("graph_stats") or {}).get(src, {}).get(pname)
                if not rmap or not smap:
                    continue
                for th in ("tight_8A", "med_16A", "twohop_8A"):
                    r = rmap[th]
                    st = smap[th]
                    lines.append(
                        f"| `{pname}` | `{src}` | `{th}` | **{100*r['recall_of_final_8A']:.1f}%** | "
                        f"{100*r['same_thresh_precision']:.1f}% | {100*st['pair_active_frac']:.1f}% | "
                        f"**{100*st['flop_active_pairs_union']:.1f}%** | **{100*st['flop_active_pairs_inter']:.1f}%** | "
                        f"{100*st['flop_all_pairs_union']:.1f}% |"
                    )

        lines.extend(["", "### Q2. Final-Pass `TriMul` & `TriAttn` L2 Accuracy (Active Pairs, Mean Over 8 Depth Blocks)", ""])
        lines.append("| Partition | Causal Graph | Thresh | Active FLOPs (Union / Inter / Self) | `TriMul` Union Drop / Coarse | `TriMul` Inter Drop / Coarse | `TriAttn` Union Drop / Coarse | `TriAttn` Inter Drop / Coarse | `TriAttn` Self Drop / Coarse |")
        lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
        tm_s = rdoc.get("trimul_summary") or {}
        ta_s = rdoc.get("triattn_summary") or {}
        for pname in ("chains", "subdomains_256"):
            for src in ("pass0", "prev_pass"):
                if src not in (tm_s.get(pname) or {}):
                    continue
                for th in ("tight_8A", "med_16A", "twohop_8A"):
                    st = rdoc["graph_stats"][src][pname][th]
                    tmm = tm_s[pname][src][th]["modes"]
                    tam = ta_s[pname][src][th]["modes"]
                    lines.append(
                        f"| `{pname}` | `{src}` | `{th}` | "
                        f"{100*st['flop_active_pairs_union']:.1f}% / {100*st['flop_active_pairs_inter']:.1f}% / {100*st['flop_active_pairs_self']:.1f}% | "
                        f"`{tmm['union_drop']['rel_rmse_active_mean']:.4f}` / **`{tmm['union_coarse']['rel_rmse_active_mean']:.4f}`** | "
                        f"`{tmm['inter_drop']['rel_rmse_active_mean']:.4f}` / **`{tmm['inter_coarse']['rel_rmse_active_mean']:.4f}`** | "
                        f"`{tam['union_drop']['rel_rmse_active_mean']:.4f}` / **`{tam['union_coarse']['rel_rmse_active_mean']:.4f}`** | "
                        f"`{tam['inter_drop']['rel_rmse_active_mean']:.4f}` / **`{tam['inter_coarse']['rel_rmse_active_mean']:.4f}`** | "
                        f"`{tam['self_drop']['rel_rmse_active_mean']:.4f}` / **`{tam['self_coarse']['rel_rmse_active_mean']:.4f}`** |"
                    )

        # Depth profile (especially AF3 Block 31!) for subdomains_256 / prev_pass / med_16A
        lines.extend(["", "### Depth Profile (`subdomains_256`, `prev_pass`, `med_16A` — Checking Middle Dense Blocks)", ""])
        lines.append("| Block | `TriMul` Union Drop / Coarse | `TriMul` Inter Drop / Coarse | `TriAttn` Kept Mass (Union / Inter) | `TriAttn` Union Drop / Coarse | `TriAttn` Inter Drop / Coarse | Distant/Intra RMS (`TriMul` / `TriAttn`) |")
        lines.append("| ---: | :--- | :--- | :--- | :--- | :--- | :--- |")
        tm_prof = {r["block"]: r for r in (rdoc.get("depth_profile_trimul") or [])}
        ta_prof = {r["block"]: r for r in (rdoc.get("depth_profile_triattn") or [])}
        for b in sorted(set(tm_prof) | set(ta_prof)):
            mr = tm_prof.get(b, {})
            ar = ta_prof.get(b, {})
            lines.append(
                f"| `{b}` | `{mr.get('union_drop_act', 0):.4f}` / `{mr.get('union_coarse_act', 0):.4f}` | "
                f"`{mr.get('inter_drop_act', 0):.4f}` / `{mr.get('inter_coarse_act', 0):.4f}` | "
                f"{100*ar.get('union_mass_act', 0):.1f}% / {100*ar.get('inter_mass_act', 0):.1f}% | "
                f"`{ar.get('union_drop_act', 0):.4f}` / `{ar.get('union_coarse_act', 0):.4f}` | "
                f"`{ar.get('inter_drop_act', 0):.4f}` / `{ar.get('inter_coarse_act', 0):.4f}` | "
                f"`{mr.get('distant_over_intra', 0):.3f}` / `{ar.get('distant_over_intra', 0):.3f}` |"
            )

        # Q3 Cross-recycle pair drift
        drift = rdoc.get("cross_recycle_drift") or {}
        if drift:
            lines.extend([
                "",
                "### Q3. Outer Pair-Space Activity & Cross-Recycle Drift (`Z^(final) - Z^(0)`)",
                "",
            ])
            for pname, dr in drift.items():
                if not dr:
                    continue
                lines.append(
                    f"- `{pname}` (vs Final `8A` graph): "
                    f"Intra drift=`{dr['intra_drift_rms']:.3f}` (rel `{dr['intra_rel_drift']:.3f}`), "
                    f"Contact drift=`{dr['contact_drift_rms']:.3f}` (rel `{dr['contact_rel_drift']:.3f}`), "
                    f"Distant drift=`{dr['distant_drift_rms']:.3f}` (rel `{dr['distant_rel_drift']:.3f}`)"
                )
        lines.append("")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ Trunk-Only Drivers


def _run_trunk_only(
    model_name: str,
    params: Any,
    config: Any,
    batch: Mapping[str, torch.Tensor],
    *,
    recycles: int,
    backend: str,
    seed: int,
    band_rows: int,
    trimul_band: int,
) -> None:
    """Execute trunk-only forward (zero diffusion, zero confidence head)."""
    if model_name == "af3":
        policy = FastPolicy(
            backend=backend, dtype=torch.bfloat16, band_rows=band_rows, trimul_band_rows=trimul_band
        )
        offload_tpl = int(batch["seq_mask"].shape[0]) > 5000
        af3_model = AF3Model(
            params,
            config,
            AF3PrecisionPolicy("official"),
            fast_policy=policy,
            offload_whole_template=offload_tpl,
            offload_whole_trunk=False,
        )
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        gathers = af3_model.atom_gathers(batch)
        emb = af3_model.run_trunk(batch, num_recycles=recycles, generator=gen, gathers=gathers)
        del emb, af3_model
        return

    b2_prec = boltz2_model.Boltz2Precision(
        "native", backend=backend, band_rows=band_rows, trimul_band_rows=trimul_band
    )
    policy = b2_prec.policy()
    s_inputs = boltz2_embedders.input_embedding(params, batch, config)
    init = boltz2_embedders.PairInit(params, s_inputs, batch)
    s_init, z_init = init.s_init, init.whole(policy.band_rows)
    msa_indices = [None] * (recycles + 1)
    s, z = boltz2_trunk.trunk(params, batch, s_inputs, s_init, z_init, msa_indices, policy=policy, config=config)
    del s_inputs, init, s_init, z_init, s, z


def run_stage_audit(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    models = gate83.validate_models([m.strip() for m in args.models.split(",") if m.strip()])
    case_names = [c.strip() for c in args.cases.split(",") if c.strip()]
    cases = gate79.discover_cases_multi_root(Path(args.prepared_dir), case_names)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"

    doc: dict[str, Any] = {
        "gate": "gate99_domain_decomp_probe",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "gpu_name": gpu_name,
        "cases": case_names,
        "models": list(models),
        "seed": int(args.seed),
        "runs": {},
    }

    for case in cases:
        for model_name in models:
            run_key = f"{case.name}/{model_name}"
            bpath = case.batch_for(model_name)
            if bpath is None:
                doc["runs"][run_key] = {"status": "skipped", "error": "missing batch file"}
                continue
            wpath = e2e_driver._resolve_weights_path(model_name, Path(args.weights) if args.weights else None)
            assert wpath is not None

            recycles = int(args.af3_recycles) if model_name == "af3" else int(args.boltz2_recycles)
            ns = argparse.Namespace(
                model=model_name, weights=args.weights, backend=args.backend,
                seed=int(args.seed), band_rows=int(args.band_rows), trimul_band=int(args.trimul_band),
            )
            params = config = batch = None
            try:
                params, config = e2e_driver._load_model_params(ns, device, wpath)
                batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, bpath, device)

                if model_name == "af3":
                    mask_1d = batch["seq_mask"].to(torch.bool)
                    valid_idx = torch.nonzero(mask_1d, as_tuple=False).squeeze(-1).to(device)
                    asym_raw = batch["asym_id"][valid_idx]
                else:
                    mask_1d = batch["token_pad_mask"][0].to(torch.bool)
                    valid_idx = torch.nonzero(mask_1d, as_tuple=False).squeeze(-1).to(device)
                    asym_raw = batch["asym_id"][0][valid_idx]

                chain_ids, chain_sizes = build_chain_partition(asym_raw)
                sub_ids, sub_sizes = build_subdomain_partition(chain_ids)
                partitions = {
                    "chains": (chain_ids, chain_sizes),
                    "subdomains_256": (sub_ids, sub_sizes),
                }

                # Stratify evenly across all sub-domains (which refines chains too).
                i_sel = stratified_domain_indices(sub_ids, int(args.trimul_grid)).to(device)
                j_sel = stratified_domain_indices(sub_ids, int(args.trimul_grid)).to(device)
                r_cnt = min(int(args.triattn_rows), max(len(sub_sizes), 16))
                r_sel = stratified_domain_indices(sub_ids, r_cnt).to(device)
                q_sel = stratified_domain_indices(sub_ids, int(args.triattn_queries)).to(device)

                print(
                    f"[Gate99] START {run_key}: n_valid={int(valid_idx.numel())} "
                    f"chains={len(chain_sizes)} sub256={len(sub_sizes)} recycles={recycles}",
                    flush=True,
                )
                t0 = time.perf_counter()
                with patch_gate99_observers(
                    model_name,
                    params,
                    valid_idx=valid_idx,
                    partitions=partitions,
                    i_sel=i_sel,
                    j_sel=j_sel,
                    r_sel=r_sel,
                    q_sel=q_sel,
                    final_pass=recycles,
                    band_rows=int(args.disto_band_rows),
                ) as st:
                    _run_trunk_only(
                        model_name, params, config, batch,
                        recycles=recycles, backend=args.backend, seed=int(args.seed),
                        band_rows=int(args.band_rows), trimul_band=int(args.trimul_band),
                    )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                wall_s = time.perf_counter() - t0

                # Build compact JSON-safe graph stats and causal recall tables.
                graph_stats: dict[str, Any] = {}
                for glabel, pdict in st["graphs"].items():
                    graph_stats[glabel] = {pn: gd["stats"] for pn, gd in pdict.items()}

                causal_recall: dict[str, Any] = {"chains": {}, "subdomains_256": {}}
                if "final" in st["graphs"]:
                    for pn in ("chains", "subdomains_256"):
                        for src in ("pass0", "pass1", "prev_pass"):
                            if src in st["graphs"]:
                                causal_recall[pn][src] = compare_causal_graph_recall(
                                    st["graphs"][src][pn], st["graphs"]["final"][pn]
                                )

                avail_sources = [s for s in ("pass0", "prev_pass") if s in st["graphs"]]
                tm_sum = _summarize_op_observations(st["trimul_obs"], partitions=("chains", "subdomains_256"), sources=avail_sources)
                ta_sum = _summarize_op_observations(st["triattn_obs"], partitions=("chains", "subdomains_256"), sources=avail_sources)

                prof_src = "prev_pass" if "prev_pass" in avail_sources else (avail_sources[0] if avail_sources else "pass0")
                tm_prof = _per_block_profile(st["trimul_obs"], part_name="subdomains_256", src_name=prof_src, th_name="med_16A")
                ta_prof = _per_block_profile(st["triattn_obs"], part_name="subdomains_256", src_name=prof_src, th_name="med_16A")

                drift: dict[str, Any] = {}
                if "final" in st["graphs"]:
                    for pn, (dids, _) in partitions.items():
                        drift[pn] = _compute_cross_recycle_drift(
                            st["z0_sub"], st["zfinal_sub"], dids, i_sel, j_sel, st["graphs"]["final"][pn]["adjs"]["tight_8A"]
                        )

                verdict, best_pt = _decide_verdict(
                    tm_sum, ta_sum, graph_stats, causal_recall
                )
                doc["runs"][run_key] = {
                    "status": "ok",
                    "case": case.name,
                    "model": model_name,
                    "tokens_actual": int(tokens_actual),
                    "n_valid": int(valid_idx.numel()),
                    "recycles": recycles,
                    "wall_s": round(wall_s, 2),
                    "verdict_99": verdict,
                    "best_operating_point": best_pt,
                    "partitions": {
                        "chains": {"m": len(chain_sizes), "sizes": chain_sizes},
                        "subdomains_256": {"m": len(sub_sizes), "sizes": sub_sizes},
                    },
                    "graph_stats": graph_stats,
                    "causal_recall": causal_recall,
                    "trimul_summary": tm_sum,
                    "triattn_summary": ta_sum,
                    "depth_profile_trimul": tm_prof,
                    "depth_profile_triattn": ta_prof,
                    "cross_recycle_drift": drift,
                    "final_chain_min_edist": st["graphs"].get("final", {}).get("chains", {}).get("min_edist"),
                }
                print(
                    f"[Gate99] DONE {run_key}: verdict={verdict} best={best_pt} wall={wall_s:.1f}s",
                    flush=True,
                )
            except torch.cuda.OutOfMemoryError as exc:
                doc["runs"][run_key] = {"status": "oom", "error": str(exc)}
                print(f"[Gate99] OOM {run_key}: {exc}", flush=True)
            finally:
                del params, config, batch
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                # Atomic incremental checkpoint after every (case, model)
                bench_driver._write_json_atomic(out_dir / "gate99_summary.json", doc)
                (out_dir / "gate99_report.md").write_text(_render_report(doc), encoding="utf-8")

    return doc


# ------------------------------------------------------------------ Deterministic CPU Self-Check


def run_stage_check() -> dict[str, Any]:
    """Deterministic CPU self-check verifying graph recall, FLOP math, TriMul & TriAttn exactness, and FMM."""
    from src.kernels.triangle_multiplication import (
        TriangleMultiplicationWeights,
        reference_triangle_multiplication,
    )
    from src.ops.triangle import TriangleAttentionWeights
    from src.ops.triangle import triangle_attention as ref_triattn
    from src.stacks.conventions import TrunkConventions

    torch.manual_seed(99)
    # Synthetic 4-chain linear ring: chains 0-1-2-3 (lengths 12, 16, 20, 12 -> N=60 valid, N_pad=64)
    n_val, n_pad, c_dim = 60, 64, 16
    asym = torch.cat([
        torch.full((12,), 10),
        torch.full((16,), 20),
        torch.full((20,), 30),
        torch.full((12,), 40),
    ])
    c_ids, c_sizes = build_chain_partition(asym)
    assert c_sizes == [12, 16, 20, 12], f"unexpected chain sizes: {c_sizes}"
    s_ids, s_sizes = build_subdomain_partition(c_ids, target_size=10, max_single=14)
    assert sum(s_sizes) == n_val and len(s_sizes) == 6, f"unexpected subdomain sizes: {s_sizes}"

    # Build synthetic 3D coordinates: 4 domains spaced 14 A apart along a line (0-1, 1-2, 2-3 touch < 8 A)
    coords = torch.zeros((n_val, 3))
    centers = [0.0, 10.0, 20.0, 30.0]
    for d, cx in enumerate(centers):
        pos = torch.nonzero(c_ids == d, as_tuple=False).squeeze(-1)
        coords[pos, 0] = cx + torch.linspace(-3.5, 3.5, pos.numel())
        coords[pos, 1] = torch.randn(pos.numel()) * 0.5
    edist = torch.cdist(coords, coords)
    p8 = (edist <= 8.0).float()
    p16 = (edist <= 16.0).float()
    p20 = (edist <= 20.0).float()

    g_chain = build_domain_graphs(c_ids, c_sizes, p8=p8, p16=p16, p20=p20, edist=edist)
    adj8 = g_chain["adjs"]["tight_8A"]
    # Chain 0 touches 1, does NOT touch 2 or 3
    assert bool(adj8[0, 1]) and (not bool(adj8[0, 2])) and (not bool(adj8[0, 3]))
    st8 = g_chain["stats"]["tight_8A"]
    assert 0.40 < st8["flop_active_pairs_inter"] < 0.70, f"unexpected inter FLOPs: {st8}"
    rec = compare_causal_graph_recall(g_chain, g_chain)
    assert rec["tight_8A"]["recall_of_final_8A"] == 1.0

    # Verify TriMul exact match against reference_triangle_multiplication (both outgoing & incoming!)
    act = torch.randn((n_pad, n_pad, c_dim)) * 0.3
    mask = torch.zeros((n_pad, n_pad))
    mask[:n_val, :n_val] = 1.0
    valid_idx = torch.arange(n_val)
    w_tm = TriangleMultiplicationWeights(
        ln_scale=torch.ones(c_dim),
        ln_offset=torch.zeros(c_dim),
        w_projection=torch.randn(c_dim, 2 * c_dim) * 0.2,
        w_gate=torch.randn(c_dim, 2 * c_dim) * 0.2,
        center_scale=torch.ones(c_dim),
        center_offset=torch.zeros(c_dim),
        w_output=torch.randn(c_dim, c_dim) * 0.2,
        w_gating=torch.randn(c_dim, c_dim) * 0.2,
    )
    i_sel = stratified_domain_indices(s_ids, 20)
    j_sel = stratified_domain_indices(s_ids, 20)
    for outgoing in (True, False):
        ref_full = reference_triangle_multiplication(act, mask, w_tm, outgoing=outgoing, fast_variance=True)
        ops = extract_trimul_subgrid_operands(act, w_tm, valid_idx, i_sel, j_sel, outgoing=outgoing, fast_variance=True)
        raw_sum = torch.bmm(ops["left"].float(), ops["right"].float().transpose(1, 2)).permute(1, 2, 0)
        normed = layer_norm(raw_sum, w_tm.center_scale, w_tm.center_offset, fast_variance=True)
        got = linear(normed, w_tm.w_output) * ops["out_gate"]
        exp = ref_full.index_select(0, i_sel).index_select(1, j_sel)
        max_diff = float((got - exp).abs().max().item())
        assert max_diff < 1e-5, f"TriMul outgoing={outgoing} mismatch: {max_diff}"

    # Verify TriAttn exact match & O(M) LogSumExp equivalence for BOTH AF3 and Boltz-2 conventions!
    heads, head_dim = 4, 4
    hd = heads * head_dim
    w_ta = TriangleAttentionWeights(
        norm_scale=torch.ones(c_dim),
        norm_offset=torch.zeros(c_dim),
        pair_bias=torch.randn(c_dim, heads) * 0.2,
        q=torch.randn(c_dim, hd) * 0.2,
        k=torch.randn(c_dim, hd) * 0.2,
        v=torch.randn(c_dim, hd) * 0.2,
        gate=torch.randn(c_dim, hd) * 0.2,
        output=torch.randn(hd, c_dim) * 0.2,
        num_heads=heads,
    )
    r_sel = stratified_domain_indices(s_ids, 8)
    q_sel = stratified_domain_indices(s_ids, 16)
    g_sub = build_domain_graphs(s_ids, s_sizes, p8=p8, p16=p16, p20=p20, edist=edist)
    partitions = {"chains": (c_ids, c_sizes), "subdomains_256": (s_ids, s_sizes)}
    g_bundle = {"pass0": {"chains": g_chain, "subdomains_256": g_sub}}

    for bias_untrans in (True, False):
        conv = TrunkConventions(
            triangle_multiplication_fast_variance=bias_untrans,
            triangle_attention_fast_variance=bias_untrans,
            key_mask_swapped=bias_untrans,
            bias_from_untransposed=bias_untrans,
            triangle_mask_mode="where" if bias_untrans else "additive",
            transition_fast_variance=bias_untrans,
            single_logits_fast_variance=bias_untrans,
            single_attention_fast_variance=False,
            single_attention_mask_mode="additive",
            outer_product_mean_fast_variance=bias_untrans,
            outer_product_mean_normalization="bias_then_divide",
            msa_attention_fast_variance=bias_untrans,
            msa_mask_mode="max_additive",
            msa_transition_masked=False,
            skip_last_msa_update=False,
            msa_block_order="opm_first",
        )
        for transpose in (False, True):
            act_ref = act.clone()
            ref_triattn(
                act_ref, mask, w_ta, transpose=transpose, band_rows=32, backend="torch",
                fast_variance=bias_untrans, key_mask_swapped=bias_untrans,
                bias_from_untransposed=bias_untrans, mask_mode=conv.triangle_mask_mode,
            )
            upd_expected = act_ref - act
            sub = extract_triattn_subgrid(act, w_ta, valid_idx, r_sel, q_sel, transpose=transpose, conventions=conv)
            # Reconstruct exact update on (r_sel, q_sel)
            scale = head_dim ** -0.5
            s_ex = torch.einsum("rhqd,rhkd->rhqk", sub["q_sub"], sub["k_full"]) * scale + sub["bias_sub"][None]
            p_ex = torch.softmax(s_ex - s_ex.max(dim=-1, keepdim=True).values, dim=-1)
            o_ex = torch.einsum("rhqk,rhkd->rhqd", p_ex, sub["v_full"]).permute(0, 2, 1, 3).reshape(len(r_sel), len(q_sel), hd)
            got_upd = linear(o_ex * torch.sigmoid(sub["gate_sub"]), w_ta.output)
            if transpose:
                exp_upd = upd_expected.index_select(0, q_sel).index_select(1, r_sel).transpose(0, 1)
            else:
                exp_upd = upd_expected.index_select(0, r_sel).index_select(1, q_sel)
            diff_ta = float((got_upd - exp_upd).abs().max().item())
            assert diff_ta < 1e-5, f"TriAttn bias_untrans={bias_untrans} transpose={transpose} mismatch: {diff_ta}"

            # Also verify O(M) evaluator runs cleanly and returns zero error when adjacency is all-ones
            full_adj = torch.ones((len(c_sizes), len(c_sizes)), dtype=torch.bool)
            full_bundle = {
                "pass0": {
                    "chains": {"adjs": {t: full_adj for t in GRAPH_THRESHOLDS}},
                }
            }
            met_full = evaluate_triattn_domain_decomp(
                sub["q_sub"], sub["k_full"], sub["v_full"], sub["gate_sub"], sub["bias_sub"], w_ta.output,
                r_sel=r_sel, q_sel=q_sel, partitions={"chains": (c_ids, c_sizes)},
                graph_bundle=full_bundle, scale=scale,
            )
            assert met_full["chains"]["pass0"]["tight_8A"]["modes"]["union_drop"]["rel_rmse_active"] < 1e-5

    # Run full evaluator on sparse graph to confirm end-to-end smoke
    ops_out = extract_trimul_subgrid_operands(act, w_tm, valid_idx, i_sel, j_sel, outgoing=True, fast_variance=True)
    tm_met = evaluate_trimul_domain_decomp(
        ops_out["left"], ops_out["right"], ops_out["out_gate"], w_tm,
        i_sel=i_sel, j_sel=j_sel, partitions=partitions, graph_bundle=g_bundle, fast_variance=True,
    )
    res = {
        "status": "PASS",
        "chain_stats_tight_8A": st8,
        "sample_trimul_union_drop_rmse": tm_met["chains"]["pass0"]["tight_8A"]["modes"]["union_drop"]["rel_rmse_active"],
        "sample_trimul_union_coarse_rmse": tm_met["chains"]["pass0"]["tight_8A"]["modes"]["union_coarse"]["rel_rmse_active"],
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate 99: Concept 1 (#1A) Domain / Chain-Decomposed O(N^3) L2 Proof")
    p.add_argument("--stage", choices=VALID_STAGES, required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--prepared-dir", default="/home/tae/protein-sequence-input-data")
    p.add_argument("--models", default="af3,boltz2")
    p.add_argument("--cases", default="4k_10fd,8k_8vb4")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--af3-recycles", type=int, default=10)
    p.add_argument("--boltz2-recycles", type=int, default=3)
    p.add_argument("--trimul-grid", type=int, default=128)
    p.add_argument("--triattn-rows", type=int, default=24)
    p.add_argument("--triattn-queries", type=int, default=128)
    p.add_argument("--disto-band-rows", type=int, default=128)
    p.add_argument("--backend", default="cute")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--weights", default=None)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stage == "check":
        run_stage_check()
        return 0
    if args.out is None:
        raise ValueError("--out is required for audit")
    run_stage_audit(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
