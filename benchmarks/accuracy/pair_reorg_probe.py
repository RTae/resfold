"""Gate 43 Probe 1: Pair-grid data reorganization (Hypotheses A, B, C) x mixed precision.

Evaluates on cached real AF3 layer-36 captures (L1, 9RVY, 9GK2; starting & ending) plus released
layer-36 TriMul weights without editing src/:
  - A1: 3D-graph affinity permutations (RCM & greedy cluster64) and 64-tile vs token mass recovery.
  - A2: Near-field exact + far-field logsumexp multipole TriAttn with BF16, INT8, and FP8 summary keys.
  - A3: Permuted 64x64 block-sparse TriMul + hybrid BF16 / INT8 / FP8 precision allocation (Rule 7).
  - B:  Row-clustered (local 1D vs 3D-affinity) path-aggregated TriAttn sharing (g=2,4,8,16) + INT8 V.
  - C:  SVD singular-value spectra + sparse-subtracted rank + BF16 low-rank + quantized residual (Rule B).
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

    if not any(name in os.environ for name in VARIABLES):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import deque  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy.attention_input_error import (  # noqa: E402
    RULE_7_BAR,
    RULE_B_BAR,
    int8_max_anchored,
    summary,
)
from benchmarks.accuracy.operation_error import per_vector_errors  # noqa: E402
from benchmarks.accuracy.pair_outlier_precision_probe import (  # noqa: E402
    FP32_BYTES,
    _compute_nulls_and_ref,
    _ratio_dict,
    _repo_clean_state,
    m2_p_flex,
    quant_fp8_1x32,
    quant_int8_sym,
    quant_mxfp8,
    quant_nvfp4,
)
from benchmarks.accuracy.trimul_precision_probe import (  # noqa: E402
    _epilogue,
    _load_trimul_weights,
)
from src.kernels.constants import LAYER_NORM_EPS  # noqa: E402
from src.kernels.fused_linear import layer_norm_linear  # noqa: E402
from src.kernels.primitives import gated_linear_unit, layer_norm, linear  # noqa: E402
from src.ops.weights import TriangleAttentionWeights  # noqa: E402

# ------------------------------------------------------------------ 3D-Graph Permutations


@torch.no_grad()
def build_bias_affinity(bias_nat: torch.Tensor, seq_valid: torch.Tensor, row_chunk: int = 1024) -> torch.Tensor:
    """Symmetric non-negative affinity ``W[n_v, n_v]`` from mean-over-heads softmax of natural logits."""
    valid_idx = torch.nonzero(seq_valid, as_tuple=False).squeeze(-1)
    n_v = int(valid_idx.numel())
    if n_v == 0:
        return torch.zeros((0, 0), dtype=torch.float32, device=bias_nat.device)
    b_v = bias_nat[:, valid_idx][:, :, valid_idx].float()
    h = b_v.shape[0]
    p_sum = torch.zeros((n_v, n_v), dtype=torch.float32, device=bias_nat.device)
    for r0 in range(0, n_v, row_chunk):
        r1 = min(n_v, r0 + row_chunk)
        p_sum[r0:r1] = torch.softmax(b_v[:, r0:r1, :], dim=-1).sum(dim=0) / float(h)
    w = 0.5 * (p_sum + p_sum.t())
    w.fill_diagonal_(0.0)
    return w


def rcm_permutation(affinity: torch.Tensor, top_k: int = 16) -> torch.Tensor:
    """Pure-Python BFS Reverse Cuthill-McKee permutation from top-k symmetric affinity graph."""
    n = int(affinity.shape[0])
    if n <= 2:
        return torch.arange(n, dtype=torch.long)
    k = min(max(1, top_k), n - 1)
    w_cpu = affinity.detach().float().cpu().clone()
    w_cpu.fill_diagonal_(-1.0)
    nbrs = torch.topk(w_cpu, k=k, dim=-1).indices.tolist()

    adj: list[set[int]] = [set() for _ in range(n)]
    for u, row in enumerate(nbrs):
        for v in row:
            if v != u and float(w_cpu[u, v]) > 0.0:
                adj[u].add(v)
                adj[v].add(u)
    # Fall back to chain neighbors if any component graph was completely zero
    deg = [len(a) for a in adj]
    adj_sorted = [sorted(a, key=lambda x: (deg[x], x)) for a in adj]

    def _farthest_bfs(start: int) -> tuple[int, int]:
        seen = {start}
        q: deque[tuple[int, int]] = deque([(start, 0)])
        last, max_d = start, 0
        while q:
            u, d = q.popleft()
            if d > max_d or (d == max_d and deg[u] < deg[last]):
                last, max_d = u, d
            for v in adj_sorted[u]:
                if v not in seen:
                    seen.add(v)
                    q.append((v, d + 1))
        return last, max_d

    visited = [False] * n
    order: list[int] = []
    # Sort candidate seeds by lowest degree first so disconnected components also follow CM
    candidates = sorted(range(n), key=lambda x: (deg[x], x))
    for seed in candidates:
        if visited[seed]:
            continue
        p0, _ = _farthest_bfs(seed)
        p1, _ = _farthest_bfs(p0)
        start = p1 if deg[p1] <= deg[p0] else p0
        comp: list[int] = []
        q = deque([start])
        visited[start] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj_sorted[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        comp.reverse()
        order.extend(comp)
    return torch.tensor(order, dtype=torch.long)


@torch.no_grad()
def greedy_cluster_permutation(affinity: torch.Tensor, block_size: int = 64) -> torch.Tensor:
    """Fast greedy clustering permutation grouping each seed with its strongest unvisited neighbors."""
    n = int(affinity.shape[0])
    if n <= 1:
        return torch.arange(n, dtype=torch.long)
    w = affinity.detach().float().clone()
    w.fill_diagonal_(-1.0)
    unvisited = torch.ones(n, dtype=torch.bool, device=w.device)
    deg = w.clamp_min(0.0).sum(dim=-1)
    order: list[int] = []
    next_seed: int | None = None

    while bool(unvisited.any()):
        if next_seed is not None and bool(unvisited[next_seed]):
            seed = next_seed
        else:
            rem_deg = deg.masked_fill(~unvisited, -1.0)
            seed = int(rem_deg.argmax().item())
        rem_count = int(unvisited.sum().item())
        take = min(block_size, rem_count)
        scores = w[seed].masked_fill(~unvisited, -1e9)
        scores[seed] = 1e9
        chosen = torch.topk(scores, k=take).indices
        unvisited[chosen] = False
        chosen_list = chosen.tolist()
        order.extend(chosen_list)
        if bool(unvisited.any()):
            tail_w = w[chosen_list[-1]].masked_fill(~unvisited, -1e9)
            next_seed = int(tail_w.argmax().item())
        else:
            next_seed = None
    return torch.tensor(order, dtype=torch.long, device="cpu")


def extend_perm_with_padding(valid_perm: torch.Tensor, seq_valid: torch.Tensor) -> torch.Tensor:
    """Map valid tokens by ``valid_perm`` into ``[0:n_v]`` and place masked positions at the tail."""
    valid_idx = torch.nonzero(seq_valid, as_tuple=False).squeeze(-1)
    pad_idx = torch.nonzero(~seq_valid, as_tuple=False).squeeze(-1)
    vp = valid_perm.to(device=valid_idx.device, dtype=torch.long)
    return torch.cat([valid_idx[vp], pad_idx], dim=0)


@torch.no_grad()
def permutation_band_metrics(affinity: torch.Tensor, perm: torch.Tensor, bands: tuple[int, ...] = (32, 64, 128)) -> dict:
    """Measure diagonal affinity mass concentration under ``perm`` on valid tokens."""
    n = int(affinity.shape[0])
    if n == 0:
        return {}
    p = perm.to(device=affinity.device, dtype=torch.long)
    wp = affinity[p][:, p]
    tot = float(wp.sum().clamp_min(1e-12).item())
    idx = torch.arange(n, device=affinity.device)
    out = {}
    for b in bands:
        in_b = (idx[:, None] - idx[None, :]).abs() <= b
        out[f"band_{b}_mass"] = round(float((wp * in_b).sum().item()) / tot, 4)
    return out


# ------------------------------------------------------------------ Hypothesis A1: Mass Recovery


@torch.no_grad()
def eval_permutation_mass(
    qh: torch.Tensor,
    kh: torch.Tensor,
    bias_div_scale: torch.Tensor,
    km_b: torch.Tensor,
    seq_valid: torch.Tensor,
    scale: float,
    perms: dict[str, torch.Tensor],
    tile_size: int = 64,
) -> dict:
    """Compare row oracle, token bias selector, and 64x64 tile bias selector across token orders."""
    band, heads, _, _ = qh.shape
    n_v = int(seq_valid.sum().item())
    if n_v == 0:
        return {}
    rows_per_step = max(1, min(band, int(2 ** 30 // max(1, heads * n_v * n_v * FP32_BYTES))))
    n_tiles = -(-n_v // tile_size)
    fracs = (("1/16", 1, 16), ("1/8", 1, 8), ("1/4", 1, 4))
    out: dict[str, dict] = {}

    for pname, p_full in perms.items():
        pv = p_full[:n_v]
        qp = qh[:, :, pv, :].float()
        kp = kh[:, :, pv, :].float()
        bp = bias_div_scale[:, pv][:, :, pv].float()
        kmp = km_b[:, pv]

        # Precompute bias rankings & 64x64 tile rankings for each K
        tok_order = torch.argsort(bp, dim=-1, descending=True)  # [H, n_v, n_v]
        pad = n_tiles * tile_size - n_v
        bp_pad = F.pad(bp, (0, pad, 0, pad), value=-1e9) if pad else bp
        t2d_max = bp_pad.view(heads, n_tiles, tile_size, n_tiles, tile_size).amax(dim=(2, 4))
        t2d_ord = torch.argsort(t2d_max, dim=-1, descending=True)
        bp_kpad = F.pad(bp, (0, pad), value=-1e9) if pad else bp
        tq_max = bp_kpad.view(heads, n_v, n_tiles, tile_size).amax(dim=-1)
        tq_ord = torch.argsort(tq_max, dim=-1, descending=True)

        k_specs: list[tuple[str, int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for fname, num, den in fracs:
            k_cnt = max(1, -(-n_v * num // den))
            n_ktiles = max(1, min(n_tiles, -(-k_cnt // tile_size)))
            tok_mask = torch.zeros_like(bp, dtype=torch.bool).scatter_(-1, tok_order[..., :k_cnt], True)
            tm2 = torch.zeros_like(t2d_max, dtype=torch.bool).scatter_(-1, t2d_ord[..., :n_ktiles], True)
            tile2d_mask = tm2.repeat_interleave(tile_size, dim=1).repeat_interleave(tile_size, dim=2)[:, :n_v, :n_v]
            tmq = torch.zeros_like(tq_max, dtype=torch.bool).scatter_(-1, tq_ord[..., :n_ktiles], True)
            tileq_mask = tmq.repeat_interleave(tile_size, dim=2)[:, :, :n_v]
            k_specs.append((fname, k_cnt, tok_mask, tile2d_mask, tileq_mask))

        # Collect pooled quantiles over sampled rows
        oracle_vals: dict[str, list[torch.Tensor]] = {f: [] for f, *_ in fracs}
        tok_vals: dict[str, list[torch.Tensor]] = {f: [] for f, *_ in fracs}
        t2d_vals: dict[str, list[torch.Tensor]] = {f: [] for f, *_ in fracs}
        tq_vals: dict[str, list[torch.Tensor]] = {f: [] for f, *_ in fracs}

        for r0 in range(0, band, rows_per_step):
            r1 = min(band, r0 + rows_per_step)
            logits = (torch.matmul(qp[r0:r1], kp[r0:r1].transpose(-1, -2)) + bp[None]) * scale
            logits = logits.masked_fill(~kmp[r0:r1, None, None, :], float("-inf"))
            probs = torch.softmax(logits, dim=-1)
            del logits
            p_sorted = probs.sort(dim=-1, descending=True).values
            for fname, k_cnt, tok_mask, tile2d_mask, tileq_mask in k_specs:
                oracle_vals[fname].append(p_sorted[..., :k_cnt].sum(dim=-1).reshape(-1).cpu())
                tok_vals[fname].append((probs * tok_mask[None]).sum(dim=-1).reshape(-1).cpu())
                t2d_vals[fname].append((probs * tile2d_mask[None]).sum(dim=-1).reshape(-1).cpu())
                tq_vals[fname].append((probs * tileq_mask[None]).sum(dim=-1).reshape(-1).cpu())
            del probs, p_sorted

        p_stats: dict[str, dict] = {}
        for fname, k_cnt, *_ in k_specs:
            eo = torch.cat(oracle_vals[fname])
            et = torch.cat(tok_vals[fname])
            e2 = torch.cat(t2d_vals[fname])
            eq = torch.cat(tq_vals[fname])
            p50_tok = float(torch.quantile(et, 0.5).item())
            p50_2d = float(torch.quantile(e2, 0.5).item())
            p50_q = float(torch.quantile(eq, 0.5).item())
            p_stats[fname] = {
                "k": k_cnt,
                "row_oracle_p50": round(float(torch.quantile(eo, 0.5).item()), 4),
                "row_oracle_p10": round(float(torch.quantile(eo, 0.1).item()), 4),
                "token_p50": round(p50_tok, 4),
                "token_p10": round(float(torch.quantile(et, 0.1).item()), 4),
                "tile64_2d_p50": round(p50_2d, 4),
                "tile64_2d_p10": round(float(torch.quantile(e2, 0.1).item()), 4),
                "tile64_q_p50": round(p50_q, 4),
                "tile64_q_p10": round(float(torch.quantile(eq, 0.1).item()), 4),
                "gap_tok_minus_t2d_p50": round(p50_tok - p50_2d, 4),
                "gap_tok_minus_tq_p50": round(p50_tok - p50_q, 4),
            }
        out[pname] = p_stats
    return out


# ------------------------------------------------------------------ Hypothesis A2: Multipole TriAttn


def _quant_multipole(x: torch.Tensor, fmt: str, valid: torch.Tensor | None = None) -> torch.Tensor:
    if fmt == "bf16":
        return x.to(torch.bfloat16).float()
    if fmt == "int8":
        return quant_int8_sym(x, min(32, x.shape[-1]), valid)
    if fmt == "fp8":
        return quant_fp8_1x32(x, min(32, x.shape[-1]), valid)
    if fmt == "fp32":
        return x.float()
    raise ValueError(f"unknown multipole format {fmt!r}")


@torch.no_grad()
def eval_multipole_triattn(
    qh: torch.Tensor,
    kh: torch.Tensor,
    vh: torch.Tensor,
    bias_div_scale: torch.Tensor,
    km_b: torch.Tensor,
    seq_valid: torch.Tensor,
    scale: float,
    ref_out: torch.Tensor,
    null_qk_m: dict,
    null_v_m: dict,
    perms: dict[str, torch.Tensor],
    configs: tuple[tuple[float, int], ...] = ((0.25, 16), (0.25, 32), (0.125, 32), (0.125, 64)),
) -> dict:
    """Evaluate near-field exact + far-field logsumexp multipole TriAttn under BF16/INT8/FP8."""
    band, heads, n, dim = qh.shape
    n_v = int(seq_valid.sum().item())
    if n_v == 0:
        return {}
    valid_q = seq_valid[None].expand(band, n)
    rows_per_step = max(1, min(band, int(2 ** 30 // max(1, heads * n_v * n_v * FP32_BYTES))))
    norm_stat = {k: 0.5 * (null_qk_m[k] + null_v_m[k]) for k in ("median", "p99", "p999", "worst")}

    def _score(out_v: torch.Tensor, pv: torch.Tensor) -> dict:
        full_out = torch.zeros((band, heads, n, dim), dtype=torch.bfloat16, device=qh.device)
        full_out[:, :, pv, :] = out_v.to(torch.bfloat16)
        errs = per_vector_errors(full_out.float().transpose(1, 2).flatten(-2),
                                 ref_out.float().transpose(1, 2).flatten(-2), valid_q)
        st = summary(errs.cpu())
        r = _ratio_dict(st, norm_stat)
        r["vs_qk_worst"] = round(st["worst"] / max(null_qk_m["worst"], 1e-12), 3)
        r["vs_v_worst"] = round(st["worst"] / max(null_v_m["worst"], 1e-12), 3)
        r["pass_rule7_norm"] = (r["median_ratio"] <= RULE_7_BAR) and (r["worst_ratio"] <= RULE_7_BAR)
        return r

    results: dict[str, dict] = {}
    for pname, p_full in perms.items():
        pv = p_full[:n_v]
        qp = qh[:, :, pv, :].to(torch.bfloat16).float()
        kp = kh[:, :, pv, :].to(torch.bfloat16).float()
        vp = vh[:, :, pv, :].to(torch.bfloat16).float()
        b_nat = (bias_div_scale[:, pv][:, :, pv].float() * scale).contiguous()  # [H, n_v, n_v]
        kmp = km_b[:, pv]
        p_res: dict[str, dict] = {}

        for f_near, block_m in configs:
            n_blk = -(-n_v // block_m)
            pad = n_blk * block_m - n_v
            b_blk = F.pad(b_nat, (0, pad), value=float("-inf")).view(heads, n_v, n_blk, block_m)
            b_blk_max = b_blk.amax(dim=-1)  # [H, n_v, n_blk]
            b_blk_lse = torch.logsumexp(b_blk, dim=-1)  # [H, n_v, n_blk]
            # Cluster importance weights for bias-weighted summary
            glob_q_score = torch.where(b_blk > -1e8, b_blk, torch.zeros_like(b_blk)).mean(dim=1)  # [H, n_blk, block_m]
            valid_blk = F.pad(torch.ones(n_v, dtype=torch.bool, device=qh.device), (0, pad), value=False).view(n_blk, block_m)
            w_bw = torch.softmax(glob_q_score.masked_fill(~valid_blk[None, :, :], float("-inf")), dim=-1)  # [H, n_blk, block_m]
            cnt_blk = valid_blk.sum(dim=-1).clamp_min(1).to(torch.float32)  # [n_blk]

            k_pad = F.pad(kp, (0, 0, 0, pad), value=0.0).view(band, heads, n_blk, block_m, dim)
            v_pad = F.pad(vp, (0, 0, 0, pad), value=0.0).view(band, heads, n_blk, block_m, dim)
            k_mean = k_pad.sum(dim=3) / cnt_blk[None, None, :, None]
            v_mean = v_pad.sum(dim=3) / cnt_blk[None, None, :, None]
            k_bw = (k_pad * w_bw[None, :, :, :, None]).sum(dim=3)
            v_bw = (v_pad * w_bw[None, :, :, :, None]).sum(dim=3)

            n_near = n_blk if f_near >= 1.0 else max(1, min(n_blk, math.ceil(f_near * n_blk)))
            top_blk = torch.topk(b_blk_max, k=n_near, dim=-1).indices
            near_blk = torch.zeros((heads, n_v, n_blk), dtype=torch.bool, device=qh.device).scatter_(-1, top_blk, True)
            near_key = near_blk.repeat_interleave(block_m, dim=-1)[..., :n_v]
            k_eff = min(n_v, n_near * block_m) + max(0, n_blk - n_near)
            red = n_v / max(1, k_eff)

            arms = (
                ("mean_bf16_bf16", k_mean, v_mean, "bf16", "bf16"),
                ("mean_bf16_i8far", k_mean, v_mean, "bf16", "int8"),
                ("mean_bf16_fp8far", k_mean, v_mean, "bf16", "fp8"),
                ("mean_i8near_i8far", k_mean, v_mean, "int8", "int8"),
                ("bw_bf16_bf16", k_bw, v_bw, "bf16", "bf16"),
                ("bw_bf16_i8far", k_bw, v_bw, "bf16", "int8"),
                ("drop_only_bf16", k_mean, v_mean, "bf16", "drop"),
            )
            for aname, k_sum_src, v_sum_src, fmt_near, fmt_far in arms:
                is_drop = fmt_far == "drop"
                qn = _quant_multipole(qp, fmt_near)
                kn = _quant_multipole(kp, fmt_near)
                vn = _quant_multipole(vp, fmt_near)
                out_acc = torch.empty((band, heads, n_v, dim), dtype=torch.bfloat16, device=qh.device)
                if not is_drop:
                    kf = _quant_multipole(k_sum_src, fmt_far)
                    vf = _quant_multipole(v_sum_src, fmt_far)
                    qf = qn if fmt_far == fmt_near else _quant_multipole(qp, fmt_far)
                    # B_bar in quantized form along blocks
                    bf_raw = _quant_multipole(b_blk_lse, "bf16" if fmt_far == "bf16" else "fp8" if fmt_far == "fp8" else "fp32")
                    if fmt_far == "int8":
                        bf_raw = int8_max_anchored(b_blk_lse.to(torch.bfloat16).float(), 1, min(32, n_blk))
                for r0 in range(0, band, rows_per_step):
                    r1 = min(band, r0 + rows_per_step)
                    s_near = torch.matmul(qn[r0:r1], kn[r0:r1].transpose(-1, -2)) * scale + b_nat[None]
                    mask_n = near_key[None] & kmp[r0:r1, None, None, :]
                    s_near = s_near.masked_fill(~mask_n, float("-inf"))
                    if is_drop or n_near >= n_blk:
                        p_n = torch.softmax(s_near, dim=-1)
                        out_acc[r0:r1] = torch.matmul(p_n, vn[r0:r1]).to(torch.bfloat16)
                    else:
                        s_far = torch.matmul(qf[r0:r1], kf[r0:r1].transpose(-1, -2)) * scale + bf_raw[None]
                        s_far = s_far.masked_fill(near_blk[None], float("-inf"))
                        m_all = torch.maximum(s_near.amax(dim=-1), s_far.amax(dim=-1))
                        m_safe = torch.where(torch.isfinite(m_all), m_all, torch.zeros_like(m_all))
                        wn = torch.exp((s_near - m_safe[..., None]).clamp(max=0.0)) * mask_n
                        wf = torch.exp((s_far - m_safe[..., None]).clamp(max=0.0)) * (~near_blk[None])
                        den = (wn.sum(dim=-1) + wf.sum(dim=-1)).clamp_min(1e-30)
                        num = torch.matmul(wn, vn[r0:r1]) + torch.matmul(wf, vf[r0:r1])
                        out_acc[r0:r1] = (num / den[..., None]).to(torch.bfloat16)
                    del s_near
                key = f"f{f_near:g}_m{block_m}__{aname}"
                st = _score(out_acc, pv)
                st["key_reduction"] = round(red, 2)
                st["n_near_blk"] = n_near
                st["n_blk"] = n_blk
                p_res[key] = st
        results[pname] = p_res
    return results


# ------------------------------------------------------------------ Hypothesis A3: Permuted Block-Sparse TriMul


@torch.no_grad()
def eval_permuted_blocksparse_trimul(
    left_f32: torch.Tensor,   # [C, band, N]
    right_src: torch.Tensor,  # [C, N, N] (bf16)
    gate_sig: torch.Tensor,   # [band, N, C]
    w,
    seq_valid: torch.Tensor,
    chosen: torch.Tensor,
    perms: dict[str, torch.Tensor],
    block_size: int = 64,
    c_chunk: int = 16,
) -> dict:
    """Measure 64x64 TriMul block sparsity & Rule 7 accuracy under sequence vs 3D permutations."""
    c, band, n = left_f32.shape
    n_v = int(seq_valid.sum().item())
    if n_v == 0:
        return {}
    device = left_f32.device
    pair_valid = seq_valid[None, :].expand(band, n)

    # Exact FP32 reference, 3-seed BF16-ULP null, and BF16 full control on chosen rows
    ref_raw = torch.empty((band, n, c), device=device, dtype=torch.float32)
    for c0 in range(0, c, c_chunk):
        c1 = min(c, c0 + c_chunk)
        ref_raw[:, :, c0:c1] = torch.bmm(left_f32[c0:c1], right_src[c0:c1].float().transpose(1, 2)).permute(1, 2, 0)
    ref_blk = _epilogue(ref_raw, gate_sig, w, bf16_path=False)

    def _blk_err(got_raw: torch.Tensor, *, bf16_epi: bool = False) -> dict:
        got_b = _epilogue(got_raw, gate_sig, w, bf16_path=bf16_epi)
        eb = per_vector_errors(got_b.float().reshape(-1, c), ref_blk.reshape(-1, c), pair_valid.reshape(-1))
        return summary(eb.cpu())

    from benchmarks.accuracy.attention_input_error import bf16_ulp

    null_stats = []
    for seed in (0, 1, 2):
        g = torch.Generator(device=device).manual_seed(2000 + seed)
        yn = torch.empty((band, n, c), device=device, dtype=torch.float32)
        for c0 in range(0, c, c_chunk):
            c1 = min(c, c0 + c_chunk)
            lc = left_f32[c0:c1]
            rc = right_src[c0:c1].float()
            dl = (torch.rand(lc.shape, generator=g, device=device) - 0.5) * bf16_ulp(lc)
            dr = (torch.rand(rc.shape, generator=g, device=device) - 0.5) * bf16_ulp(rc)
            yn[:, :, c0:c1] = torch.bmm(lc + dl, (rc + dr).transpose(1, 2)).permute(1, 2, 0)
        null_stats.append(_blk_err(yn))
        del yn
    null_m = {k: statistics.mean(x[k] for x in null_stats) for k in ("median", "p99", "p999", "worst")}

    bf16_raw = torch.empty((band, n, c), device=device, dtype=torch.float32)
    for c0 in range(0, c, c_chunk):
        c1 = min(c, c0 + c_chunk)
        bf16_raw[:, :, c0:c1] = torch.bmm(
            left_f32[c0:c1].to(torch.bfloat16).float(),
            right_src[c0:c1].to(torch.bfloat16).float().transpose(1, 2),
        ).permute(1, 2, 0)
    bf16_stat = _blk_err(bf16_raw, bf16_epi=True)
    del bf16_raw

    out: dict[str, dict] = {
        "null_block_mean": {k: round(null_m[k], 6) for k in ("median", "p99", "p999", "worst")},
        "bf16_full_block": {k: round(bf16_stat[k], 6) for k in ("median", "p99", "p999", "worst")},
        "permutations": {},
    }

    n_blk = -(-n_v // block_size)
    pad = n_blk * block_size - n_v
    valid_prefix = torch.nonzero(seq_valid, as_tuple=False).squeeze(-1)

    for pname, p_full in perms.items():
        pv = p_full[:n_v]
        inv_pv = torch.argsort(pv)
        # Measure 64x64 tile energy on right_src[C, n_v, n_v] under pv x pv, shared & per-channel
        tile_e_c = torch.zeros((c, n_blk, n_blk), device=device, dtype=torch.float32)
        for c0 in range(0, c, c_chunk):
            c1 = min(c, c0 + c_chunk)
            r_pv = right_src[c0:c1][:, pv][:, :, pv].float()
            rp = F.pad(r_pv, (0, pad, 0, pad)) if pad else r_pv
            tile_e_c[c0:c1] = rp.view(c1 - c0, n_blk, block_size, n_blk, block_size).pow(2).sum(dim=(2, 4))
            del r_pv, rp
        tile_e_shared = tile_e_c.sum(dim=0)  # [n_blk, n_blk]
        tot_e = tile_e_shared.sum().clamp_min(1e-12)
        sorted_e = torch.sort(tile_e_shared.reshape(-1), descending=True).values
        cum_e = torch.cumsum(sorted_e, dim=0) / tot_e
        tiles_for = {
            f"shared_tiles_for_{int(t * 100)}pct": round(
                (int(torch.searchsorted(cum_e, torch.tensor(t, device=device)).item()) + 1) / float(sorted_e.numel()), 4
            )
            for t in (0.90, 0.95, 0.99)
        }
        sorted_ec = torch.sort(tile_e_c.reshape(c, -1), dim=-1, descending=True).values
        cum_ec = torch.cumsum(sorted_ec, dim=-1) / tile_e_c.sum(dim=(1, 2), keepdim=True).reshape(c, 1).clamp_min(1e-12)
        tiles_for["perchan_tiles_for_95pct_med"] = round(
            float(statistics.median(
                (int(torch.searchsorted(cum_ec[ci], torch.tensor(0.95, device=device)).item()) + 1) / float(sorted_ec.shape[1])
                for ci in range(c)
            )), 4,
        )

        # Measure per-channel (64x64 right tile mask + 1x64 left k-block mask) accuracy across keep fractions
        l_pv = F.pad(left_f32[:, :, pv], (0, pad)) if pad else left_f32[:, :, pv]  # [C, band, n_blk*bs]
        l_e_blk = l_pv.view(c, band, n_blk, block_size).pow(2).sum(dim=-1)  # [C, band, n_blk]

        keep_results: dict[str, dict] = {}
        n_total_tiles = n_blk * n_blk
        for keep_frac in (0.10, 0.20, 0.30, 0.50, 1.00):
            tag = f"keep{int(round(keep_frac * 100)):03d}"
            k_tiles = max(1, min(n_total_tiles, int(round(keep_frac * n_total_tiles))))
            # Per-channel right_src 64x64 tile selection
            idx_r = torch.topk(tile_e_c.reshape(c, -1), k=k_tiles, dim=-1).indices
            mask_r_blk = torch.zeros((c, n_total_tiles), dtype=torch.bool, device=device).scatter_(-1, idx_r, True).view(c, n_blk, n_blk)
            # Per-(c, r) 1x64 k-block selection on left (proportional to keep_frac)
            k_lblk = max(1, min(n_blk, int(round(keep_frac * n_blk))))
            idx_l = torch.topk(l_e_blk, k=k_lblk, dim=-1).indices
            mask_l_mat = torch.zeros((c, band, n_blk), dtype=torch.bool, device=device).scatter_(-1, idx_l, True)
            mask_l_mat = mask_l_mat.repeat_interleave(block_size, dim=-1)[..., :n_v]

            for mode in ("right_only_bf16", "both_bf16"):
                y_pv = torch.zeros((band, n, c), device=device, dtype=torch.float32)
                for c0 in range(0, c, c_chunk):
                    c1 = min(c, c0 + c_chunk)
                    lc = left_f32[c0:c1][:, :, pv].to(torch.bfloat16).float()
                    if mode == "both_bf16":
                        lc = lc * mask_l_mat[c0:c1]
                    m_r_sub = mask_r_blk[c0:c1].repeat_interleave(block_size, dim=1).repeat_interleave(block_size, dim=2)[:, :n_v, :n_v]
                    rc = right_src[c0:c1][:, pv][:, :, pv].to(torch.bfloat16).float() * m_r_sub
                    y_pv[:, valid_prefix, c0:c1] = torch.bmm(lc, rc.transpose(1, 2)).permute(1, 2, 0)[:, inv_pv, :]
                    del lc, rc, m_r_sub
                st = _blk_err(y_pv)
                r_null = _ratio_dict(st, null_m)
                r_bf16 = _ratio_dict(st, bf16_stat)
                r_null["vs_bf16_worst"] = r_bf16["worst_ratio"]
                r_null["pass_rule7_null"] = (r_null["median_ratio"] <= RULE_7_BAR) and (r_null["worst_ratio"] <= RULE_7_BAR)
                r_null["pass_rule7_bf16"] = (r_bf16["median_ratio"] <= RULE_7_BAR) and (r_bf16["worst_ratio"] <= RULE_7_BAR)
                keep_results[f"{tag}_{mode}"] = r_null
                del y_pv

        # Hybrid: top 10% BF16 + next 20% INT8/FP8 (30% active, 70% skip)
        for q_label, q_fn in (("int8_1x32", quant_int8_sym), ("fp8_1x32", quant_fp8_1x32)):
            k10 = max(1, min(n_total_tiles, int(round(0.10 * n_total_tiles))))
            k30 = max(1, min(n_total_tiles, int(round(0.30 * n_total_tiles))))
            idx10 = torch.topk(tile_e_c.reshape(c, -1), k=k10, dim=-1).indices
            idx30 = torch.topk(tile_e_c.reshape(c, -1), k=k30, dim=-1).indices
            m10 = torch.zeros((c, n_total_tiles), dtype=torch.bool, device=device).scatter_(-1, idx10, True).view(c, n_blk, n_blk)
            m30 = torch.zeros((c, n_total_tiles), dtype=torch.bool, device=device).scatter_(-1, idx30, True).view(c, n_blk, n_blk)
            m_lo_blk = m30 & ~m10
            y_pv = torch.zeros((band, n, c), device=device, dtype=torch.float32)
            for c0 in range(0, c, c_chunk):
                c1 = min(c, c0 + c_chunk)
                m_bf_sub = m10[c0:c1].repeat_interleave(block_size, dim=1).repeat_interleave(block_size, dim=2)[:, :n_v, :n_v]
                m_lo_sub = m_lo_blk[c0:c1].repeat_interleave(block_size, dim=1).repeat_interleave(block_size, dim=2)[:, :n_v, :n_v]
                lc = left_f32[c0:c1][:, :, pv].to(torch.bfloat16).float()
                rc_f = right_src[c0:c1][:, pv][:, :, pv].to(torch.bfloat16).float()
                rc_q = q_fn(rc_f, 32)
                rc = torch.where(m_bf_sub, rc_f, torch.where(m_lo_sub, rc_q, torch.zeros_like(rc_f)))
                y_pv[:, valid_prefix, c0:c1] = torch.bmm(lc, rc.transpose(1, 2)).permute(1, 2, 0)[:, inv_pv, :]
                del lc, rc_f, rc_q, rc, m_bf_sub, m_lo_sub
            st = _blk_err(y_pv)
            r_null = _ratio_dict(st, null_m)
            r_bf16 = _ratio_dict(st, bf16_stat)
            r_null["vs_bf16_worst"] = r_bf16["worst_ratio"]
            r_null["pass_rule7_null"] = (r_null["median_ratio"] <= RULE_7_BAR) and (r_null["worst_ratio"] <= RULE_7_BAR)
            keep_results[f"hybrid10bf16_20{q_label}_70skip"] = r_null
            del y_pv

        out["permutations"][pname] = {"sparsity": tiles_for, "arms": keep_results}
    return out


# ------------------------------------------------------------------ Hypothesis B: Row-Clustered Sharing


@torch.no_grad()
def eval_row_clustered_triattn(
    qh: torch.Tensor,
    kh: torch.Tensor,
    vh: torch.Tensor,
    bias_div_scale: torch.Tensor,
    km_b: torch.Tensor,
    seq_valid: torch.Tensor,
    scale: float,
    *,
    cluster_size: int = 16,
    group_sizes: tuple[int, ...] = (2, 4, 8, 16),
    q_chunk: int = 512,
) -> dict:
    """Measure within-cluster softmax similarity and Rule 7 accuracy when sharing P across g rows."""
    band, heads, n, dim = qh.shape
    if band % cluster_size != 0:
        raise ValueError(f"band {band} must be divisible by cluster_size {cluster_size}")
    n_clusters = band // cluster_size
    n_v = int(seq_valid.sum().item())
    valid_q = seq_valid[None].expand(band, n)
    rows_per_step = max(1, min(band, int(2 ** 30 // max(1, heads * n * n * FP32_BYTES))))

    ref_out, _, _, null_qk, null_v = _compute_nulls_and_ref(
        qh, kh, vh, bias_div_scale * scale, km_b, scale, rows_per_step=rows_per_step,
    )
    null_qk_m = {k: statistics.mean(x[k] for x in null_qk) for k in ("median", "p99", "p999", "worst")}
    null_v_m = {k: statistics.mean(x[k] for x in null_v) for k in ("median", "p99", "p999", "worst")}
    norm_m = {k: 0.5 * (null_qk_m[k] + null_v_m[k]) for k in ("median", "p99", "p999", "worst")}

    # Top-1/4 keys per (H, query) by bias for hybrid near-exact / far-shared test
    b_nat = bias_div_scale.float() * scale
    b_val = b_nat.masked_fill(~seq_valid[None, None, :], float("-inf"))
    k_near = max(1, -(-n_v // 4))
    near_idx = torch.topk(b_val, k=k_near, dim=-1).indices
    near_mask = torch.zeros_like(b_val, dtype=torch.bool).scatter_(-1, near_idx, True) & seq_valid[None, None, :]
    del b_nat, b_val, near_idx

    sim_acc = {g: {"tv_sum": 0.0, "cos_sum": 0.0, "count": 0} for g in group_sizes}
    qf, kf, vf = qh.to(torch.bfloat16).float(), kh.to(torch.bfloat16).float(), vh.to(torch.bfloat16).float()
    v_i8 = quant_int8_sym(vf, min(32, n), seq_valid[None, None, :, None].expand(band, heads, n, dim))

    out_bufs: dict[str, torch.Tensor] = {}
    for g in group_sizes:
        for mode in ("full_bf16v", "full_i8v", "hybrid_near14_bf16v", "hybrid_near14_i8v"):
            out_bufs[f"g{g}_{mode}"] = torch.empty((band, heads, n, dim), dtype=torch.bfloat16, device=qh.device)

    for c_idx in range(n_clusters):
        r0 = c_idx * cluster_size
        r1 = r0 + cluster_size
        kc_t = kf[r0:r1].transpose(-1, -2).contiguous()
        km_c = ~km_b[r0:r1, None, None, :]
        v_sub_bf_by_g, v_sub_i8_by_g, kg_t_by_g, km_g_by_g, km_sub_by_g = {}, {}, {}, {}, {}
        for g in group_sizes:
            n_sub = cluster_size // g
            v_sub_bf_by_g[g] = vf[r0:r1].view(n_sub, g, heads, n, dim)
            v_sub_i8_by_g[g] = v_i8[r0:r1].view(n_sub, g, heads, n, dim)
            kg_t_by_g[g] = kf[r0:r1].view(n_sub, g, heads, n, dim).mean(dim=1).transpose(-1, -2).contiguous()
            km_g_by_g[g] = ~km_b[r0:r1].view(n_sub, g, n).any(dim=1)[:, None, None, :]
            km_sub_by_g[g] = ~km_b[r0:r1].view(n_sub, g, 1, 1, n)

        # Chunk query dimension to bound [cluster_size, heads, q_len, n] live memory on long complexes
        for q0 in range(0, n, q_chunk):
            q1 = min(n, q0 + q_chunk)
            q_len = q1 - q0
            qv = seq_valid[q0:q1]
            n_qv = int(qv.sum().item())
            b_q = bias_div_scale[None, :, q0:q1, :].float()
            qc_q = qf[r0:r1, :, q0:q1, :]

            s_c = (torch.matmul(qc_q, kc_t) + b_q) * scale
            s_c = s_c.masked_fill(km_c, float("-inf"))
            p_c = torch.softmax(s_c, dim=-1)

            for g in group_sizes:
                n_sub = cluster_size // g
                s_sub = s_c.view(n_sub, g, heads, q_len, n)
                p_sub = p_c.view(n_sub, g, heads, q_len, n)
                qg = qc_q.view(n_sub, g, heads, q_len, dim).mean(dim=1)
                sg = (torch.matmul(qg, kg_t_by_g[g]) + b_q) * scale
                sg_masked = sg.masked_fill(km_g_by_g[g], float("-inf"))
                pg = torch.softmax(sg_masked, dim=-1)

                if n_qv > 0:
                    p_v = p_sub[:, :, :, qv]
                    pg_v = pg[:, None, :, qv].expand_as(p_v)
                    sim_acc[g]["tv_sum"] += float((0.5 * (p_v - pg_v).abs().sum(dim=-1)).sum().item())
                    sim_acc[g]["cos_sum"] += float(F.cosine_similarity(p_v, pg_v, dim=-1).sum().item())
                    sim_acc[g]["count"] += int(n_sub * g * heads * n_qv)
                    del p_v, pg_v

                v_sub_bf = v_sub_bf_by_g[g]
                v_sub_i8 = v_sub_i8_by_g[g]
                out_bufs[f"g{g}_full_bf16v"][r0:r1, :, q0:q1, :] = (
                    torch.matmul(pg[:, None], v_sub_bf).reshape(cluster_size, heads, q_len, dim).to(torch.bfloat16)
                )
                out_bufs[f"g{g}_full_i8v"][r0:r1, :, q0:q1, :] = (
                    torch.matmul(pg[:, None], v_sub_i8).reshape(cluster_size, heads, q_len, dim).to(torch.bfloat16)
                )

                # Hybrid: exact per-row logits on near 1/4 bias keys + centroid logits on far 3/4 keys
                s_hyb = torch.where(near_mask[None, None, :, q0:q1, :], s_sub, sg[:, None, :, :, :])
                s_hyb = s_hyb.masked_fill(km_sub_by_g[g], float("-inf"))
                p_hyb = torch.softmax(s_hyb, dim=-1)
                out_bufs[f"g{g}_hybrid_near14_bf16v"][r0:r1, :, q0:q1, :] = (
                    torch.matmul(p_hyb, v_sub_bf).reshape(cluster_size, heads, q_len, dim).to(torch.bfloat16)
                )
                out_bufs[f"g{g}_hybrid_near14_i8v"][r0:r1, :, q0:q1, :] = (
                    torch.matmul(p_hyb, v_sub_i8).reshape(cluster_size, heads, q_len, dim).to(torch.bfloat16)
                )
                del s_hyb, p_hyb, sg, sg_masked, pg
            del s_c, p_c

    arms = {}
    for kname, got in out_bufs.items():
        errs = per_vector_errors(got.float().transpose(1, 2).flatten(-2),
                                 ref_out.float().transpose(1, 2).flatten(-2), valid_q)
        r = _ratio_dict(summary(errs.cpu()), norm_m)
        r["pass_rule7"] = (r["median_ratio"] <= RULE_7_BAR) and (r["worst_ratio"] <= RULE_7_BAR)
        arms[kname] = r
    sim = {
        f"g{g}": {
            "mean_tv_dist": round(sim_acc[g]["tv_sum"] / max(1, sim_acc[g]["count"]), 4),
            "mean_cosine_sim": round(sim_acc[g]["cos_sum"] / max(1, sim_acc[g]["count"]), 4),
        }
        for g in group_sizes
    }
    return {"similarity": sim, "arms": arms}


# ------------------------------------------------------------------ Hypothesis C: Low-Rank Spectrum & Residual


def _rank_metrics_from_sv(sv: torch.Tensor) -> dict:
    e = sv.float().pow(2)
    tot = e.sum().clamp_min(1e-30)
    cum = torch.cumsum(e, dim=0) / tot
    n = int(sv.numel())
    out = {}
    for lvl in (0.90, 0.95, 0.99, 0.999):
        idx = int(torch.searchsorted(cum, torch.tensor(lvl, device=sv.device)).item()) + 1
        out[f"r_frac_{int(round(lvl * 1000)):04d}"] = round(min(idx, n) / max(n, 1), 4)
    return out


@torch.no_grad()
def eval_sparse_lowrank_spectrum(
    bias_nat: torch.Tensor,
    bias_bf16: torch.Tensor,
    qh: torch.Tensor,
    kh: torch.Tensor,
    vh: torch.Tensor,
    km_b: torch.Tensor,
    seq_valid: torch.Tensor,
    scale: float,
    ref_out: torch.Tensor,
    null_bias_m: dict,
    act_cpu: torch.Tensor | None = None,
    trimul_a_sample: torch.Tensor | None = None,
) -> dict:
    """Measure SVD spectrum of full/contact-subtracted grids + Rule B for BF16 low-rank + quantized residual."""
    valid_idx = torch.nonzero(seq_valid, as_tuple=False).squeeze(-1)
    n_v = int(valid_idx.numel())
    n = int(seq_valid.shape[0])
    band, heads, _, _ = qh.shape
    rows_per_step = max(1, min(band, int(2 ** 30 // max(1, heads * n * n * FP32_BYTES))))
    valid_q = seq_valid[None].expand(band, n)
    b_v = bias_nat[:, valid_idx][:, :, valid_idx].float()
    sv_diag = {}

    # 1. Exact singular-value spectrum of Bias heads + contact-subtracted Bias
    b_ranks, b_sub_ranks = [], []
    idx_v = torch.arange(n_v, device=b_v.device)
    non_diag = (idx_v[:, None] - idx_v[None, :]).abs() > 32
    for h in range(min(heads, 2)):
        sv = torch.linalg.svdvals(b_v[h])
        b_ranks.append(_rank_metrics_from_sv(sv))
        bh_sub = b_v[h] * non_diag
        sv_sub = torch.linalg.svdvals(bh_sub)
        b_sub_ranks.append(_rank_metrics_from_sv(sv_sub))
    sv_diag["bias_full"] = b_ranks[0]
    sv_diag["bias_no_diag32"] = b_sub_ranks[0]

    # 2. Pair activation Z channels (first 2 channels) if available
    if act_cpu is not None:
        v_cpu = valid_idx.cpu()
        for ci, c in enumerate((0, min(64, act_cpu.shape[-1] - 1))):
            zc = act_cpu[v_cpu][:, v_cpu, c].to(device=b_v.device, dtype=torch.float32)
            sv_diag[f"pair_z_ch{c}"] = _rank_metrics_from_sv(torch.linalg.svdvals(zc))
            del zc

    if trimul_a_sample is not None:
        ta_v = trimul_a_sample[valid_idx][:, valid_idx].float()
        sv_diag["trimul_a_ch0"] = _rank_metrics_from_sv(torch.linalg.svdvals(ta_v))
        del ta_v

    # 3. Rule B test for bias = BF16_low_rank(r) + quantized_residual(bias - low_rank_bf16)
    ranks = [r for r in (16, 32, 64, 128) if r <= n_v]
    max_r = max(ranks) if ranks else 0
    lr_factors = []
    if max_r > 0:
        for h in range(heads):
            u, s, vh_t = torch.svd_lowrank(b_v[h], q=min(n_v, max_r + 16), niter=2)
            lr_factors.append((u[:, :max_r], s[:max_r], vh_t[:, :max_r]))

    pair_valid = (seq_valid[:, None] & seq_valid[None, :]).to(device=qh.device, dtype=torch.bool)
    lr_arms: dict[str, dict] = {}
    for r in ranks:
        b_lr = torch.zeros_like(bias_nat)
        b_lr_v = torch.empty_like(b_v)
        for h in range(heads):
            uh, sh, vh_h = lr_factors[h]
            approx = torch.matmul(uh[:, :r] * sh[:r], vh_h[:, :r].t()).to(torch.bfloat16).float()
            b_lr_v[h] = approx
            b_lr[h][valid_idx[:, None], valid_idx[None, :]] = approx
        res_v = bias_bf16[:, valid_idx][:, :, valid_idx].to(torch.bfloat16).float() - b_lr_v
        res_full = bias_bf16.to(torch.bfloat16).float() - b_lr

        for qname, enc_fn in (
            ("int8_max_1x32", lambda x: int8_max_anchored(x.to(torch.bfloat16).float(), 1, 32, valid_k=seq_valid)),
            ("fp8_e4m3_1x32", lambda x: quant_fp8_1x32(x, 32, pair_valid)),
            ("mxfp8_1x32", lambda x: quant_mxfp8(x, 32, pair_valid)),
            ("nvfp4_1x16", lambda x: quant_nvfp4(x, 16, pair_valid)),
        ):
            b_rec = (b_lr + enc_fn(res_full)) / scale
            got = m2_p_flex(qh, kh, vh, b_rec, km_b, scale=scale, rows_per_step=rows_per_step)
            errs = per_vector_errors(got.float().transpose(1, 2).flatten(-2),
                                     ref_out.float().transpose(1, 2).flatten(-2), valid_q)
            rd = _ratio_dict(summary(errs.cpu()), null_bias_m)
            rd["res_rms_over_full"] = round(float(res_v.pow(2).mean().sqrt().item() / b_v.pow(2).mean().sqrt().clamp_min(1e-12).item()), 4)
            rd["pass_ruleB"] = (rd["median_ratio"] <= RULE_B_BAR) and (rd["p999_ratio"] <= RULE_B_BAR)
            lr_arms[f"lr{r}__{qname}"] = rd
            del b_rec
    return {"spectrum": sv_diag, "lowrank_bias_arms": lr_arms}


# ------------------------------------------------------------------ End-to-End Cache & Dry Runners


@torch.no_grad()
def _project_qkv(rows: torch.Tensor, w: TriangleAttentionWeights, transpose: bool, backend: str):
    w_qkvg = torch.cat([w.q, w.k, w.v, w.gate], dim=1).to(rows.dtype).contiguous()
    proj = layer_norm_linear(rows, w.norm_scale, w.norm_offset, w_qkvg, fast_variance=True, backend=backend)
    hd = w.q.shape[1]
    heads = w.num_heads
    dim = hd // heads
    q, k, v, _ = proj.split(hd, dim=-1)

    def by_head(t: torch.Tensor) -> torch.Tensor:
        t = t.unflatten(-1, (heads, dim))
        return (t.permute(1, 2, 0, 3) if transpose else t.permute(0, 2, 1, 3)).contiguous()

    return by_head(q), by_head(k), by_head(v)


@torch.no_grad()
def evaluate_cached_cell_reorg(
    cache_dir: Path,
    target: str,
    node: str,
    device: torch.device,
    *,
    sample_rows: int = 32,
    cluster_rows: int = 16,
    num_clusters: int = 4,
) -> dict:
    """Run Hypotheses A1, A2, B, and C on one cached real AF3 layer-36 TriAttn capture."""
    cap_path = cache_dir / f"{target}_{node}_nat1.pt"
    if not cap_path.exists():
        raise FileNotFoundError(f"missing capture cache {cap_path}")
    blob = torch.load(cap_path, map_location="cpu", weights_only=False)
    rec = blob["record"]
    act_cpu = blob["act_orig"]
    pair_mask = blob["pair_mask"].to(device)
    wd = blob["weights"]
    w = TriangleAttentionWeights(
        norm_scale=wd["norm_scale"].to(device), norm_offset=wd["norm_offset"].to(device),
        pair_bias=wd["pair_bias"].to(device), q=wd["q"].to(device), k=wd["k"].to(device),
        v=wd["v"].to(device), gate=wd["gate"].to(device), output=wd["output"].to(device),
        num_heads=int(wd["num_heads"]),
    )
    del blob
    transpose = node == "ending"
    n = act_cpu.shape[0]
    heads, hd = w.num_heads, w.q.shape[1]
    dim = hd // heads
    scale = dim ** -0.5
    backend = "triton" if device.type == "cuda" else "torch"

    key_mask = pair_mask.transpose(0, 1).to(torch.bool)
    seq_valid = key_mask.any(dim=0)
    row_valid = key_mask.any(dim=1)
    valid_row_idx = torch.nonzero(row_valid, as_tuple=False).squeeze(-1)
    n_v = int(seq_valid.sum().item())

    # 1. Build chunked bias [H, N, N]
    bias = torch.empty((heads, n, n), device=device, dtype=act_cpu.dtype)
    for r0 in range(0, n, 256):
        r1 = min(n, r0 + 256)
        chunk = act_cpu[r0:r1].to(device)
        layer_norm_linear(chunk, w.norm_scale, w.norm_offset, w.pair_bias,
                          out=bias[:, r0:r1, :].permute(1, 2, 0), fast_variance=True, backend=backend)
        del chunk

    # 2. Affinity & 3D permutations (RCM & greedy cluster64)
    bias_nat = bias.float()
    aff = build_bias_affinity(bias_nat, seq_valid)
    p_seq_v = torch.arange(n_v, dtype=torch.long)
    p_rcm_v = rcm_permutation(aff, top_k=16)
    p_c64_v = greedy_cluster_permutation(aff, block_size=64)
    perms = {
        "seq": extend_perm_with_padding(p_seq_v, seq_valid),
        "rcm": extend_perm_with_padding(p_rcm_v, seq_valid),
        "cluster64": extend_perm_with_padding(p_c64_v, seq_valid),
    }
    perm_diag = {k: permutation_band_metrics(aff, pv) for k, pv in (("seq", p_seq_v), ("rcm", p_rcm_v), ("cluster64", p_c64_v))}
    del aff

    # 3. Extract evenly-spaced rows (A1/A2/C, matching _acc32.pt!) BEFORE freeing act_cpu
    step = max(1, len(valid_row_idx) // sample_rows)
    chosen = valid_row_idx[::step][:sample_rows]
    rows_even = (act_cpu[:, chosen.cpu()] if transpose else act_cpu[chosen.cpu()]).to(device)
    qh, kh, vh = _project_qkv(rows_even, w, transpose, backend)
    del rows_even

    # Also extract num_clusters x cluster_rows local-1D and 3D-affinity clustered rows for Hypothesis B BEFORE freeing act_cpu
    frac_centers = [(i + 1) / (num_clusters + 1) for i in range(num_clusters)]
    loc1d_idx_list = []
    for fc in frac_centers:
        c_pos = max(0, min(len(valid_row_idx) - cluster_rows, int(fc * len(valid_row_idx))))
        loc1d_idx_list.append(valid_row_idx[c_pos:c_pos + cluster_rows])
    loc1d_idx = torch.cat(loc1d_idx_list, dim=0)

    c64_full = perms["cluster64"][:n_v]
    n_cblocks = max(1, n_v // 64)
    aff3d_idx_list = []
    for fc in frac_centers:
        b_idx = min(n_cblocks - 1, max(0, int(fc * n_cblocks)))
        start_tok = b_idx * 64
        if start_tok + cluster_rows > n_v:
            start_tok = max(0, n_v - cluster_rows)
        aff3d_idx_list.append(c64_full[start_tok:start_tok + cluster_rows])
    aff3d_idx = torch.cat(aff3d_idx_list, dim=0)

    rows_l1d = (act_cpu[:, loc1d_idx.cpu()] if transpose else act_cpu[loc1d_idx.cpu()]).to(device)
    ql1, kl1, vl1 = _project_qkv(rows_l1d, w, transpose, backend)
    del rows_l1d
    rows_a3d = (act_cpu[:, aff3d_idx.cpu()] if transpose else act_cpu[aff3d_idx.cpu()]).to(device)
    qa3, ka3, va3 = _project_qkv(rows_a3d, w, transpose, backend)
    del rows_a3d

    # Load exact FP32 ref + nulls if _acc32.pt matches
    km_b = key_mask[chosen]
    rows_per_step = max(1, min(4, int(2 ** 30 // max(1, heads * n * n * FP32_BYTES))))
    acc_path = cache_dir / f"{target}_{node}_nat1_acc32.pt"
    if acc_path.exists():
        ab = torch.load(acc_path, map_location="cpu", weights_only=False)
        ref_out = ab["ref_out"].to(device=device, dtype=torch.float32)
        null_bias, null_qk, null_v = ab["null_bias"], ab["null_qk"], ab["null_v"]
        acc_source = f"cache:{acc_path.name}"
    else:
        ref_out, _, null_bias, null_qk, null_v = _compute_nulls_and_ref(
            qh, kh, vh, bias, km_b, scale, rows_per_step=rows_per_step,
        )
        acc_source = "recomputed"

    null_b_m = {k: statistics.mean(x[k] for x in null_bias) for k in ("median", "p99", "p999", "worst")}
    null_qk_m = {k: statistics.mean(x[k] for x in null_qk) for k in ("median", "p99", "p999", "worst")}
    null_v_m = {k: statistics.mean(x[k] for x in null_v) for k in ("median", "p99", "p999", "worst")}
    b_div = (bias_nat / scale).contiguous()

    # Run A1, A2, C, B cleanly
    a1_mass = eval_permutation_mass(qh, kh, b_div, km_b, seq_valid, scale, perms, tile_size=64)
    a2_multipole = eval_multipole_triattn(
        qh, kh, vh, b_div, km_b, seq_valid, scale, ref_out, null_qk_m, null_v_m,
        {"seq": perms["seq"], "cluster64": perms["cluster64"]},
    )
    c_spec = eval_sparse_lowrank_spectrum(
        bias_nat, bias, qh, kh, vh, km_b, seq_valid, scale, ref_out, null_b_m,
        act_cpu=act_cpu if node == "starting" else None,
    )
    del act_cpu, qh, kh, vh, bias, bias_nat

    b_local1d = eval_row_clustered_triattn(
        ql1, kl1, vl1, b_div, key_mask[loc1d_idx], seq_valid, scale, cluster_size=cluster_rows,
    )
    del ql1, kl1, vl1
    b_aff3d = eval_row_clustered_triattn(
        qa3, ka3, va3, b_div, key_mask[aff3d_idx], seq_valid, scale, cluster_size=cluster_rows,
    )
    del qa3, ka3, va3, b_div

    return {
        "cell": f"{target}/{node}",
        "capture_record": {
            "batch_sha256": rec.get("batch_sha256", ""),
            "tokens": rec.get("tokens"),
            "bucket": rec.get("run_bucket"),
        },
        "shape": {"bucket_n": n, "valid_tokens": n_v, "heads": heads, "dim": dim},
        "acc_source": acc_source,
        "perm_band_diag": perm_diag,
        "A1_mass": a1_mass,
        "A2_multipole": a2_multipole,
        "B_row_cluster": {"local1d": b_local1d, "aff3d": b_aff3d},
        "C_spectrum": c_spec,
        "perms_valid": {k: v[:n_v].cpu() for k, v in perms.items()},
    }


@torch.no_grad()
def evaluate_trimul_cell_reorg(
    cache_dir: Path,
    target: str,
    orientation: str,
    w,
    device: torch.device,
    *,
    perms_valid: dict[str, torch.Tensor] | None = None,
    sample_rows: int = 64,
    c_chunk: int = 16,
) -> dict:
    """Load cached real AF3 layer-36 pair activation capture and run Hypothesis A3 TriMul block-sparsity."""
    cap_path = cache_dir / f"{target}_starting_nat1.pt"
    if not cap_path.exists():
        raise FileNotFoundError(f"missing capture cache {cap_path}")
    blob = torch.load(cap_path, map_location="cpu", weights_only=False)
    act_cpu = blob["act_orig"]
    pair_mask = blob["pair_mask"].to(device=device, dtype=torch.bool)
    del blob

    n, _, c = act_cpu.shape
    outgoing = orientation == "outgoing"
    seq_valid = pair_mask.any(dim=1)
    n_v = int(seq_valid.sum().item())
    valid_rows = torch.nonzero(seq_valid, as_tuple=False).squeeze(-1)
    step = max(1, len(valid_rows) // sample_rows)
    chosen = valid_rows[::step][:sample_rows]
    band = len(chosen)

    glu_w = torch.stack([w.w_gate.float(), w.w_projection.float()], dim=1)
    ln_s, ln_o = w.ln_scale.float(), w.ln_offset.float()
    w_gat = w.w_gating.float()

    right_src = torch.empty((c, n, n), device=device, dtype=torch.bfloat16)
    left_f32 = torch.empty((c, band, n), device=device, dtype=torch.float32)
    x_chosen = layer_norm(act_cpu[chosen.cpu()].to(device=device, dtype=torch.float32), ln_s, ln_o,
                          eps=LAYER_NORM_EPS, fast_variance=True)
    gate_sig = torch.sigmoid(linear(x_chosen, w_gat))
    if outgoing:
        p_ch = gated_linear_unit(x_chosen, glu_w, "sigmoid").permute(2, 0, 1) * pair_mask[chosen][None].float()
        left_f32.copy_(p_ch[0::2])
        del p_ch
    del x_chosen

    for r0 in range(0, n, 256):
        r1 = min(n, r0 + 256)
        chunk = act_cpu[r0:r1].to(device=device, dtype=torch.float32)
        xc = layer_norm(chunk, ln_s, ln_o, eps=LAYER_NORM_EPS, fast_variance=True)
        pc = gated_linear_unit(xc, glu_w, "sigmoid").permute(2, 0, 1) * pair_mask[r0:r1][None].float()
        if outgoing:
            right_src[:, r0:r1, :].copy_(pc[1::2].to(torch.bfloat16))
        else:
            left_f32[:, :, r0:r1].copy_(pc[1::2][:, :, chosen].transpose(1, 2))
            right_src[:, :, r0:r1].copy_(pc[0::2].transpose(1, 2).to(torch.bfloat16))
        del chunk, xc, pc
    del act_cpu

    # Build TriMul k-energy affinity perm too (and reuse TriAttn bias RCM / Cluster64 perms if provided)
    k_energy = torch.zeros(n_v, device=device, dtype=torch.float32)
    for c0 in range(0, c, c_chunk):
        c1 = min(c, c0 + c_chunk)
        r_sub = right_src[c0:c1][:, valid_rows][:, :, valid_rows].float()
        k_energy += r_sub.pow(2).sum(dim=(0, 1))
        del r_sub
    k_energy_sort = torch.argsort(k_energy, descending=True)
    perms_use: dict[str, torch.Tensor] = {
        "seq": extend_perm_with_padding(torch.arange(n_v, dtype=torch.long), seq_valid),
        "k_energy_sort": extend_perm_with_padding(k_energy_sort.cpu(), seq_valid),
    }
    if perms_valid is not None:
        for k, pv in perms_valid.items():
            if k != "seq":
                perms_use[k] = extend_perm_with_padding(pv, seq_valid)

    res = eval_permuted_blocksparse_trimul(
        left_f32, right_src, gate_sig, w, seq_valid, chosen, perms_use, block_size=64, c_chunk=c_chunk,
    )
    res["cell"] = f"{target}/{orientation}"
    res["shape"] = {"bucket_n": n, "valid_tokens": n_v, "channels": c, "sample_rows": band}
    return res


def run_dry_probe() -> dict:
    """Synthetic 3D-block-structured N=128 CPU pipeline self-check exercising A1, A2, A3, B, C."""
    from src.kernels.triangle_multiplication import TriangleMultiplicationWeights

    g = torch.Generator().manual_seed(42)
    n, valid_n, c, heads, dim = 128, 120, 32, 4, 32
    hd = heads * dim
    scale = dim ** -0.5

    # Plant hidden 3D clusters shuffled into random sequence order so 3D permutation beats seq!
    rng_perm = torch.randperm(valid_n, generator=g)
    cluster_id = rng_perm // 30
    same_c = (cluster_id[:, None] == cluster_id[None, :]).float()
    seq_valid = torch.arange(n) < valid_n
    bias_nat = (torch.randn((heads, n, n), generator=g) * 0.2) + 4.5 * F.pad(same_c, (0, n - valid_n, 0, n - valid_n))
    bias_bf16 = bias_nat.bfloat16()
    b_div = (bias_bf16.float() / scale).contiguous()

    band_idx = torch.arange(0, valid_n, max(1, valid_n // 16))[:16]
    km_b = seq_valid[None].expand(16, n)
    q = (torch.randn((16, heads, n, dim), generator=g) * 0.4).bfloat16()
    k = (torch.randn((16, heads, n, dim), generator=g) * 0.4).bfloat16()
    v = (torch.randn((16, heads, n, dim), generator=g) * 0.4).bfloat16()

    aff = build_bias_affinity(bias_bf16.float(), seq_valid)
    p_seq = torch.arange(valid_n)
    p_rcm = rcm_permutation(aff, top_k=16)
    p_c64 = greedy_cluster_permutation(aff, block_size=32)
    perms = {
        "seq": extend_perm_with_padding(p_seq, seq_valid),
        "rcm": extend_perm_with_padding(p_rcm, seq_valid),
        "cluster64": extend_perm_with_padding(p_c64, seq_valid),
    }

    ref_out, _, null_b, null_qk, null_v = _compute_nulls_and_ref(q, k, v, bias_bf16, km_b, scale, rows_per_step=4)
    null_bm = {m: statistics.mean(x[m] for x in null_b) for m in ("median", "p99", "p999", "worst")}
    null_qkm = {m: statistics.mean(x[m] for x in null_qk) for m in ("median", "p99", "p999", "worst")}
    null_vm = {m: statistics.mean(x[m] for x in null_v) for m in ("median", "p99", "p999", "worst")}

    a1 = eval_permutation_mass(q, k, b_div, km_b, seq_valid, scale, perms, tile_size=32)
    a2 = eval_multipole_triattn(
        q, k, v, b_div, km_b, seq_valid, scale, ref_out, null_qkm, null_vm,
        {"seq": perms["seq"], "cluster64": perms["cluster64"]}, configs=((0.25, 16), (0.25, 32)),
    )
    b_res = eval_row_clustered_triattn(q, k, v, b_div, km_b, seq_valid, scale, cluster_size=8, group_sizes=(2, 4, 8))
    c_res = eval_sparse_lowrank_spectrum(bias_bf16.float(), bias_bf16, q, k, v, km_b, seq_valid, scale, ref_out, null_bm)

    # Synthetic TriMul A3
    wtm = TriangleMultiplicationWeights(
        ln_scale=torch.ones(c), ln_offset=torch.zeros(c),
        w_projection=torch.randn((c, 2 * c), generator=g) * 0.2,
        w_gate=torch.randn((c, 2 * c), generator=g) * 0.2,
        center_scale=torch.ones(c), center_offset=torch.zeros(c),
        w_output=torch.randn((c, c), generator=g) * 0.2,
        w_gating=torch.randn((c, c), generator=g) * 0.2,
    )
    left_tm = torch.randn((c, 16, n), generator=g) * F.pad(same_c[band_idx], (0, n - valid_n))[None]
    right_tm = (torch.randn((c, n, n), generator=g) * F.pad(same_c, (0, n - valid_n, 0, n - valid_n))[None]).bfloat16()
    gate_sig = torch.sigmoid(torch.randn((16, n, c), generator=g))
    a3 = eval_permuted_blocksparse_trimul(
        left_tm, right_tm, gate_sig, wtm, seq_valid, band_idx,
        {"seq": perms["seq"], "cluster64": perms["cluster64"]}, block_size=32, c_chunk=16,
    )
    _ = hd
    return {"A1_mass": a1, "A2_multipole": a2, "B_row_cluster": b_res, "C_spectrum": c_res, "A3_trimul": a3}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--cache-dir", type=Path, default=Path("/mnt/fuse4_data/tae/run/sm90_mp_capture_cache"))
    p.add_argument("--weights", type=Path,
                   default=Path(os.environ.get("STREAMFOLD_AF3_WEIGHTS",
                                               "/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst")))
    p.add_argument("--layer", type=int, default=36)
    p.add_argument("--targets", nargs="+", default=["L1", "9RVY", "9GK2"])
    p.add_argument("--nodes", nargs="+", default=["starting", "ending"])
    p.add_argument("--orientations", nargs="+", default=["outgoing", "incoming"], choices=["outgoing", "incoming"])
    p.add_argument("--sample-rows", type=int, default=32)
    p.add_argument("--trimul-rows", type=int, default=64)
    p.add_argument("--c-chunk", type=int, default=16)
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--unclean", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    sha, dirty = _repo_clean_state()
    if dirty and not args.unclean and not args.dry_run:
        print(f"REFUSED: dirty tracked checkout at {sha}; commit first or pass --unclean", file=sys.stderr)
        return 1
    dev_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device("cpu" if args.dry_run else dev_name)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "gate": "gate43-probe1-pair-reorg",
        "level": "Level-2 discovery (data reorganization x mixed precision, no deployment claim)",
        "commit": sha,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "sf_card_bus": os.environ.get("SF_CARD_BUS", ""),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "triattn_cells": [],
        "trimul_cells": [],
    }
    if args.dry_run:
        t0 = time.perf_counter()
        report["dry_cell"] = run_dry_probe()
        report["elapsed_s"] = round(time.perf_counter() - t0, 2)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[dry-run OK] elapsed={report['elapsed_s']}s -> {args.out}")
        return 0

    perms_by_target: dict[str, dict[str, torch.Tensor]] = {}
    for target in args.targets:
        for node in args.nodes:
            t0 = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            cell = evaluate_cached_cell_reorg(args.cache_dir, target, node, device, sample_rows=args.sample_rows)
            pv = cell.pop("perms_valid")
            if node == "starting":
                perms_by_target[target] = pv
            cell["elapsed_s"] = round(time.perf_counter() - t0, 2)
            if device.type == "cuda":
                cell["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
                cell["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved(device) / 2**30, 3)
            report["triattn_cells"].append(cell)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
            seq_gap = cell["A1_mass"]["seq"]["1/4"]["gap_tok_minus_t2d_p50"]
            c64_gap = cell["A1_mass"]["cluster64"]["1/4"]["gap_tok_minus_t2d_p50"]
            m_bf16 = cell["A2_multipole"]["cluster64"]["f0.25_m16__mean_bf16_bf16"]["worst_ratio"]
            m_i8 = cell["A2_multipole"]["cluster64"]["f0.25_m16__mean_bf16_i8far"]["worst_ratio"]
            print(
                f"[TriAttn {target}/{node}] {cell['elapsed_s']}s peak={cell.get('peak_allocated_gib')}GiB | "
                f"A1_gap(1/4) seq={seq_gap} -> c64={c64_gap} | "
                f"A2(f.25,m16) bf16={m_bf16}x i8far={m_i8}x | "
                f"B(g4_a3d_full)={cell['B_row_cluster']['aff3d']['arms']['g4_full_bf16v']['worst_ratio']}x",
                flush=True,
            )

    if args.weights.exists():
        w_by_ori = _load_trimul_weights(args.weights, args.layer, device)
        for target in args.targets:
            for ori in args.orientations:
                t0 = time.perf_counter()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                tcell = evaluate_trimul_cell_reorg(
                    args.cache_dir, target, ori, w_by_ori[ori], device,
                    perms_valid=perms_by_target.get(target), sample_rows=args.trimul_rows, c_chunk=args.c_chunk,
                )
                tcell["elapsed_s"] = round(time.perf_counter() - t0, 2)
                if device.type == "cuda":
                    tcell["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
                    tcell["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved(device) / 2**30, 3)
                report["trimul_cells"].append(tcell)
                args.out.write_text(json.dumps(report, indent=2) + "\n")
                p_c64 = tcell["permutations"].get("cluster64", tcell["permutations"]["seq"])
                print(
                    f"[TriMul {target}/{ori}] {tcell['elapsed_s']}s | "
                    f"c64 tiles_95%={p_c64['sparsity']['shared_tiles_for_95pct']} | "
                    f"keep20_w={p_c64['arms']['keep020_right_only_bf16']['worst_ratio']}x | "
                    f"hybrid70skip_w={p_c64['arms']['hybrid10bf16_20int8_1x32_70skip']['worst_ratio']}x",
                    flush=True,
                )
    else:
        print(f"WARN: AF3 weights not found at {args.weights}; skipped TriMul A3", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
