"""Diagonal-first online-softmax & deep-score tile-skipping probe on cached real AF3 captures."""

from __future__ import annotations

import os

from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

if not any(name in os.environ for name in VARIABLES):
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmarks.accuracy.attention_input_error import RULE_7_BAR, summary
from benchmarks.accuracy.operation_error import per_vector_errors
from src.kernels.constants import SM90_KEY_TILE, SM90_QUERY_TILE
from src.kernels.fused_linear import layer_norm_linear

RULE_B_BAR = 1.25
THRESHOLDS_DEFAULT = (10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 24.0)
SUB_CHUNK = 32
CHUNKS_PER_STEP = SM90_KEY_TILE // SUB_CHUNK  # 4
LOG2E = math.log2(math.e)
FTZ_THRESHOLD = 2.0**-126


def _build_kt_schedule(
    n_qt: int,
    n_kt: int,
    bias_div_pad: torch.Tensor,
    q_has_valid: torch.Tensor,
    k_tile_valid: torch.Tensor,
    *,
    order: str,
    scale_log2: float,
) -> torch.Tensor:
    """Build ``[H, n_qt, n_kt]`` key-tile visitation order for ``sequential``, ``diagonal``, or ``bias_argmax``."""
    h = bias_div_pad.shape[0]
    dev = bias_div_pad.device
    steps = torch.arange(n_kt, device=dev, dtype=torch.int64)
    qt_idx = torch.arange(n_qt, device=dev, dtype=torch.int64)
    if order == "sequential":
        sched = steps[None, None, :].expand(h, n_qt, n_kt)
        return sched.contiguous()
    if order == "diagonal":
        kt0 = qt_idx % n_kt
        sched = (kt0[None, :, None] + steps[None, None, :]) % n_kt
        return sched.expand(h, n_qt, n_kt).contiguous()
    if order == "bias_argmax":
        # Choose first kt with largest valid bias logit for each (head, qt).
        b_tiles = bias_div_pad.view(h, n_qt, SM90_QUERY_TILE, n_kt, SM90_KEY_TILE)
        valid_qk = q_has_valid[None, :, :, None, None] & k_tile_valid[None, None, None, :, :]
        b_masked = torch.where(valid_qk, b_tiles * scale_log2, torch.full_like(b_tiles, float("-inf")))
        tile_max = b_masked.amax(dim=(2, 4))  # [H, n_qt, n_kt]
        kt0 = tile_max.argmax(dim=-1)
        return ((kt0[..., None] + steps[None, None, :]) % n_kt).contiguous()
    raise ValueError(f"unsupported traversal order: {order!r}")


@torch.no_grad()
def eval_online_diag_skip(
    qh: torch.Tensor,
    kh: torch.Tensor,
    vh: torch.Tensor,
    bias_bf16: torch.Tensor,
    key_mask: torch.Tensor,
    *,
    scale: float,
    order: str = "diagonal",
    skip_threshold: float | None = None,
    skip_granularity: str = "warp16x32",
    collect_stats: bool = False,
    thresholds: tuple[float, ...] = THRESHOLDS_DEFAULT,
    chunk_r: int = 4,
) -> tuple[torch.Tensor, dict | None]:
    """Run exact BF16-bias online softmax with configurable tile order and optional deep-score tile skipping.

    Args:
        qh, kh, vh: ``[B, H, N, D]`` tensors (BF16/FP32).
        bias_bf16: ``[H, N, N]`` raw bias BEFORE dividing by ``scale`` (staged in BF16 after ``/ scale``).
        key_mask: ``[B, N]`` bool tensor, True for allowed keys.
        order: ``"sequential"``, ``"diagonal"``, or ``"bias_argmax"``.
        skip_threshold: Log2 threshold ``T`` (> 0). On ``step >= 1``, tiles with ``max(S_log2 - m_row) < -T`` skip P/PV.
        skip_granularity: ``"warp16x32"``, ``"warp32x32"``, ``"half64x32"``, or ``"wg128x32"``.
    """
    if skip_granularity not in ("warp16x32", "warp32x32", "half64x32", "wg128x32"):
        raise ValueError(f"unsupported skip_granularity: {skip_granularity!r}")

    band, heads, n, dim = qh.shape
    dev = qh.device
    scale_log2 = float(scale * LOG2E)
    n_qt = -(-n // SM90_QUERY_TILE)
    n_kt = -(-n // SM90_KEY_TILE)
    qp = n_qt * SM90_QUERY_TILE
    kp = n_kt * SM90_KEY_TILE

    q_pad_f = F.pad(qh.float(), (0, 0, 0, qp - n))
    k_pad_f = F.pad(kh.float(), (0, 0, 0, kp - n))
    v_pad_f = F.pad(vh.float(), (0, 0, 0, kp - n))

    # Match the SM90 BF16 staged pair bias: (bias / scale) rounded to BF16.
    bias_div = (bias_bf16.float() / scale).to(torch.bfloat16).float()
    bias_pad = F.pad(bias_div, (0, kp - n, 0, qp - n))

    q_valid_row = torch.arange(qp, device=dev) < n
    q_has_valid = q_valid_row.view(n_qt, SM90_QUERY_TILE)
    km_pad = F.pad(key_mask.to(torch.bool), (0, kp - n), value=False)  # [B, kp]
    # All real AF3 inputs have rank-1 key masks; take union for head-level bias_argmax schedule.
    k_any_valid = km_pad.any(dim=0).view(n_kt, SM90_KEY_TILE)

    sched = _build_kt_schedule(
        n_qt, n_kt, bias_pad, q_has_valid, k_any_valid, order=order, scale_log2=scale_log2
    )  # [H, n_qt, n_kt]

    q_tiles = q_pad_f.view(band, heads, n_qt, SM90_QUERY_TILE, dim)
    k_tiles = k_pad_f.view(band, heads, n_kt, CHUNKS_PER_STEP, SUB_CHUNK, dim)
    v_tiles = v_pad_f.view(band, heads, n_kt, CHUNKS_PER_STEP, SUB_CHUNK, dim)
    b_tiles = bias_pad.view(heads, n_qt, SM90_QUERY_TILE, n_kt, CHUNKS_PER_STEP, SUB_CHUNK)
    b_tiles_kt = b_tiles.permute(0, 1, 3, 2, 4, 5).contiguous()  # [H, n_qt, n_kt, 128, 4, 32]
    km_sub = km_pad.view(band, n_kt, CHUNKS_PER_STEP, SUB_CHUNK)

    # Precompute norm bounds and max(B_c) for offline bias_bound check when collect_stats=True.
    q_norm_tile = None
    k_norm_sub = None
    b_max_sub = None
    if collect_stats:
        q_norms = torch.where(q_has_valid[None, None, :, :], torch.linalg.vector_norm(q_tiles, dim=-1), 0.0)
        q_norm_tile = q_norms.amax(dim=-1)  # [B, H, n_qt]
        k_norms = torch.where(km_sub[:, None, :, :, :], torch.linalg.vector_norm(k_tiles, dim=-1), 0.0)
        k_norm_sub = k_norms.amax(dim=-1)  # [B, H, n_kt, 4]
        valid_b = q_has_valid[None, :, :, None, None, None] & k_any_valid.view(1, 1, 1, n_kt, CHUNKS_PER_STEP, SUB_CHUNK)
        b_masked_sub = torch.where(valid_b, b_tiles * scale_log2, torch.full_like(b_tiles, float("-inf")))
        b_max_sub = b_masked_sub.amax(dim=(2, 5))  # [H, n_qt, n_kt, 4]
        del valid_b, b_masked_sub

    out = torch.empty((band, heads, n, dim), dtype=torch.bfloat16, device=dev)

    # Counters for collect_stats
    tot_chunks_after = 0
    tot_chunks_all = 0
    tot_spec_ovf_after = 0
    skip_wg_after = {t: 0 for t in thresholds}
    skip_half_after = {t: 0 for t in thresholds}
    skip_w32_after = {t: 0 for t in thresholds}
    skip_w16_after = {t: 0 for t in thresholds}
    skip_bias_after = {t: 0 for t in thresholds}
    tot_half_after = 0
    tot_w32_after = 0
    tot_w16_after = 0

    h_idx = torch.arange(heads, device=dev, dtype=torch.int64)[:, None]
    qt_grid = torch.arange(n_qt, device=dev, dtype=torch.int64)[None, :]
    h_i3 = torch.arange(heads, device=dev, dtype=torch.int64)[None, :, None]
    qt_has_q = q_has_valid.any(dim=-1)  # [n_qt]
    w16_has_q = q_has_valid.view(n_qt, 2, 4, 16).any(dim=-1)  # [n_qt, 2, 4]
    w32_has_q = q_has_valid.view(n_qt, 2, 4, 16).any(dim=(1, 3))  # [n_qt, 4]
    h64_has_q = q_has_valid.view(n_qt, 2, 64).any(dim=-1)  # [n_qt, 2]

    for r0 in range(0, band, chunk_r):
        r1 = min(band, r0 + chunk_r)
        br = r1 - r0
        br_idx = torch.arange(r0, r1, device=dev, dtype=torch.int64)[:, None, None]
        qt_blk = q_tiles[r0:r1]  # [br, H, n_qt, 128, D]
        acc_o = torch.zeros((br, heads, n_qt, SM90_QUERY_TILE, dim), dtype=torch.float32, device=dev)
        acc_l = torch.zeros((br, heads, n_qt, SM90_QUERY_TILE), dtype=torch.float32, device=dev)
        m_log2 = torch.full((br, heads, n_qt, SM90_QUERY_TILE), float("-inf"), dtype=torch.float32, device=dev)

        for step in range(n_kt):
            kt_hq = sched[:, :, step]  # [H, n_qt]
            k_step = k_tiles[br_idx, h_i3, kt_hq[None]]  # [br, H, n_qt, 4, 32, D]
            v_step = v_tiles[br_idx, h_i3, kt_hq[None]]  # [br, H, n_qt, 4, 32, D]
            b_step = b_tiles_kt[h_idx, qt_grid, kt_hq]  # [H, n_qt, 128, 4, 32]
            km_step = km_sub[br_idx, kt_hq[None]]  # [br, H, n_qt, 4, 32]

            for c in range(CHUNKS_PER_STEP):
                kc_sub = k_step[:, :, :, c]  # [br, H, n_qt, 32, D]
                vc_sub = v_step[:, :, :, c]
                bc_sub = b_step[:, :, :, c]  # [H, n_qt, 128, 32]
                kmc = km_step[:, :, :, c]    # [br, H, n_qt, 32]

                # BF16 tensor-core Q@K^T equivalent with FP32 accumulator + BF16 staged bias/scale
                qk = torch.matmul(qt_blk, kc_sub.transpose(-1, -2)) + bc_sub[None]
                sc_l2 = qk * scale_log2
                sc_l2 = torch.where(kmc[:, :, :, None, :], sc_l2, torch.full_like(sc_l2, float("-inf")))

                if collect_stats:
                    active_k = kmc.any(dim=-1)  # [br, H, n_qt]
                    active_wg = active_k & qt_has_q[None, None, :]  # [br, H, n_qt]
                    n_wg_act = int(active_wg.sum().item())
                    tot_chunks_all += n_wg_act
                    if step >= 1 and n_wg_act > 0:
                        tot_chunks_after += n_wg_act
                        diff = sc_l2 - m_log2[..., None]  # [br, H, n_qt, 128, 32]
                        diff_qmask = torch.where(
                            q_has_valid[None, None, :, :, None], diff, torch.full_like(diff, float("-inf"))
                        )
                        wg_max = diff_qmask.amax(dim=(-2, -1))  # [br, H, n_qt]
                        tot_spec_ovf_after += int(((wg_max > 8.0) & active_wg).sum().item())

                        w16_max = diff_qmask.view(br, heads, n_qt, 2, 4, 16, SUB_CHUNK).amax(dim=(-2, -1))
                        active_w16 = active_k[:, :, :, None, None] & w16_has_q[None, None, :, :, :]
                        tot_w16_after += int(active_w16.sum().item())

                        w32_max = w16_max.amax(dim=3)  # [br, H, n_qt, 4]
                        active_w32 = active_k[:, :, :, None] & w32_has_q[None, None, :, :]
                        tot_w32_after += int(active_w32.sum().item())

                        h64_max = w16_max.amax(dim=4)  # [br, H, n_qt, 2]
                        active_h64 = active_k[:, :, :, None] & h64_has_q[None, None, :, :]
                        tot_half_after += int(active_h64.sum().item())

                        # Cauchy-Schwarz + staged max(B_c) bound vs min valid m_row in WG tile.
                        qn = q_norm_tile[r0:r1]  # [br, H, n_qt]
                        kn = k_norm_sub[br_idx, h_i3, kt_hq[None], c]  # [br, H, n_qt]
                        bm = b_max_sub[h_idx, qt_grid, kt_hq, c]  # [H, n_qt]
                        ub_s = qn * kn * scale_log2 + bm[None]
                        m_valid_min = torch.where(
                            q_has_valid[None, None, :, :], m_log2, torch.full_like(m_log2, float("inf"))
                        ).amin(dim=-1)

                        for t in thresholds:
                            skip_wg_after[t] += int(((wg_max < -t) & active_wg).sum().item())
                            skip_half_after[t] += int(((h64_max < -t) & active_h64).sum().item())
                            skip_w32_after[t] += int(((w32_max < -t) & active_w32).sum().item())
                            skip_w16_after[t] += int(((w16_max < -t) & active_w16).sum().item())
                            skip_bias_after[t] += int(((ub_s - m_valid_min < -t) & active_wg).sum().item())

                if skip_threshold is not None and step >= 1:
                    diff = sc_l2 - m_log2[..., None]
                    if skip_granularity == "wg128x32":
                        d_q = torch.where(
                            q_has_valid[None, None, :, :, None], diff, torch.full_like(diff, float("-inf"))
                        )
                        keep = (d_q.amax(dim=(-2, -1)) >= -skip_threshold)[..., None, None]
                    elif skip_granularity == "half64x32":
                        d_h = torch.where(
                            q_has_valid[None, None, :, :, None], diff, torch.full_like(diff, float("-inf"))
                        ).view(br, heads, n_qt, 2, 64, SUB_CHUNK)
                        keep = (d_h.amax(dim=(-2, -1)) >= -skip_threshold)[:, :, :, :, None, None]
                        keep = keep.expand(br, heads, n_qt, 2, 64, SUB_CHUNK).reshape(
                            br, heads, n_qt, SM90_QUERY_TILE, 1
                        )
                    elif skip_granularity == "warp32x32":
                        d_w = torch.where(
                            q_has_valid[None, None, :, :, None], diff, torch.full_like(diff, float("-inf"))
                        ).view(br, heads, n_qt, 2, 4, 16, SUB_CHUNK)
                        keep = (d_w.amax(dim=(3, 5, 6)) >= -skip_threshold)[:, :, :, None, :, None, None]
                        keep = keep.expand(br, heads, n_qt, 2, 4, 16, SUB_CHUNK).reshape(
                            br, heads, n_qt, SM90_QUERY_TILE, SUB_CHUNK
                        )
                    else:  # warp16x32
                        d_w = torch.where(
                            q_has_valid[None, None, :, :, None], diff, torch.full_like(diff, float("-inf"))
                        ).view(br, heads, n_qt, 2, 4, 16, SUB_CHUNK)
                        keep = (d_w.amax(dim=(-2, -1)) >= -skip_threshold)[..., None, None]
                        keep = keep.expand(br, heads, n_qt, 2, 4, 16, SUB_CHUNK).reshape(
                            br, heads, n_qt, SM90_QUERY_TILE, SUB_CHUNK
                        )
                    sc_l2 = torch.where(keep, sc_l2, torch.full_like(sc_l2, float("-inf")))

                mx_l2 = sc_l2.amax(dim=-1)
                old = m_log2
                new = torch.maximum(old, mx_l2)
                grow = (new - old) > 0.0
                alpha = torch.where(grow, torch.exp2(old - new), torch.ones_like(old))
                m_log2 = torch.where(grow, new, old)
                acc_o = acc_o * alpha[..., None]
                acc_l = acc_l * alpha
                neg = torch.where(m_log2 == float("-inf"), torch.zeros_like(m_log2), -m_log2)
                p = torch.exp2(sc_l2 + neg[..., None])
                p = torch.where(p < FTZ_THRESHOLD, torch.zeros_like(p), p)
                p_bf = p.to(torch.bfloat16).float()
                acc_o = acc_o + torch.matmul(p_bf, vc_sub)
                acc_l = acc_l + p_bf.sum(dim=-1)

        inv_l = torch.where(acc_l > 0.0, 1.0 / acc_l, torch.zeros_like(acc_l))
        flat_o = (acc_o * inv_l[..., None]).reshape(br, heads, qp, dim)[:, :, :n, :].to(torch.bfloat16)
        out[r0:r1] = flat_o

    stats = None
    if collect_stats:
        all_scale = tot_chunks_after / max(tot_chunks_all, 1)
        stats = {
            "order": order,
            "n_qt": n_qt,
            "n_kt": n_kt,
            "active_chunks_all_steps": tot_chunks_all,
            "active_chunks_after_step0": tot_chunks_after,
            "after_step0_fraction": round(all_scale, 4),
            "spec_overflow_after_step0_pct": round(tot_spec_ovf_after / max(tot_chunks_after, 1) * 100.0, 3),
            "thresholds": {},
        }
        for t in thresholds:
            stats["thresholds"][str(int(t))] = {
                "wg128x32_after_pct": round(skip_wg_after[t] / max(tot_chunks_after, 1) * 100.0, 2),
                "wg128x32_all_pct": round(skip_wg_after[t] / max(tot_chunks_all, 1) * 100.0, 2),
                "half64x32_after_pct": round(skip_half_after[t] / max(tot_half_after, 1) * 100.0, 2),
                "half64x32_all_pct": round(skip_half_after[t] / max(tot_half_after, 1) * all_scale * 100.0, 2),
                "warp32x32_after_pct": round(skip_w32_after[t] / max(tot_w32_after, 1) * 100.0, 2),
                "warp32x32_all_pct": round(skip_w32_after[t] / max(tot_w32_after, 1) * all_scale * 100.0, 2),
                "warp16x32_after_pct": round(skip_w16_after[t] / max(tot_w16_after, 1) * 100.0, 2),
                "warp16x32_all_pct": round(skip_w16_after[t] / max(tot_w16_after, 1) * all_scale * 100.0, 2),
                "bias_bound_wg128x32_all_pct": round(skip_bias_after[t] / max(tot_chunks_all, 1) * 100.0, 2),
            }
    return out, stats


def _accuracy_metrics(
    got: torch.Tensor,
    ref_out: torch.Tensor,
    valid_q: torch.Tensor,
    kept_stat: dict,
    null_qk: list[dict],
    null_bias: list[dict],
    null_v: list[dict],
) -> dict:
    errs = per_vector_errors(got.float().transpose(1, 2).flatten(-2), ref_out.transpose(1, 2).flatten(-2), valid_q)
    st = summary(errs.cpu())
    qk_med = statistics.mean(nl["median"] for nl in null_qk)
    qk_wst = statistics.mean(nl["worst"] for nl in null_qk)
    b_med = statistics.mean(nl["median"] for nl in null_bias)
    b_p999 = statistics.mean(nl["p999"] for nl in null_bias)
    v_med = statistics.mean(nl["median"] for nl in null_v)
    v_wst = statistics.mean(nl["worst"] for nl in null_v)

    med_r = st["median"] / max(qk_med, 1e-12)
    wst_r = st["worst"] / max(qk_wst, 1e-12)
    b_med_r = st["median"] / max(b_med, 1e-12)
    b_p999_r = st["p999"] / max(b_p999, 1e-12)
    v_med_r = st["median"] / max(v_med, 1e-12)
    v_wst_r = st["worst"] / max(v_wst, 1e-12)
    return {
        "median": st["median"],
        "p999": st["p999"],
        "worst": st["worst"],
        "vs_kept_med": round(st["median"] / max(kept_stat["median"], 1e-12), 3),
        "vs_kept_p999": round(st["p999"] / max(kept_stat["p999"], 1e-12), 3),
        "ruleB_median_ratio": round(b_med_r, 3),
        "ruleB_p999_ratio": round(b_p999_r, 3),
        "pass_ruleB": bool(b_med_r <= RULE_B_BAR and b_p999_r <= RULE_B_BAR),
        "rule7_median_ratio": round(med_r, 3),
        "rule7_worst_ratio": round(wst_r, 3),
        "rule7_v_median_ratio": round(v_med_r, 3),
        "rule7_v_worst_ratio": round(v_wst_r, 3),
        "pass_rule7": bool(med_r <= RULE_7_BAR and wst_r <= RULE_7_BAR and v_med_r <= RULE_7_BAR and v_wst_r <= RULE_7_BAR),
    }


@torch.no_grad()
def run_probe(
    out_dir: Path,
    targets: list[str],
    nodes: list[str],
    *,
    cache_dir: Path | None = None,
    sample_rows: int = 32,
) -> dict:
    """Run traversal order & deep-score tile-skipping probe across cached real AF3 captures."""
    from benchmarks.kernels.triattn_int8_bench import (
        _REAL_SUMS_MAP,
        _gpu_info,
        _load_or_capture_real,
        _real_accuracy_gpu,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    weights = Path(os.environ["STREAMFOLD_AF3_WEIGHTS"])
    report: dict = {"gpu": _gpu_info(), "sample_rows": sample_rows, "cells": []}

    for target in targets:
        for node in nodes:
            t0 = time.perf_counter()
            sums_path, pin_sha = _REAL_SUMS_MAP.get(target, (None, None))
            cap_rec, act_orig, pair_mask, w = _load_or_capture_real(
                target, node, weights=weights, natural=True, sums_path=sums_path, pin_sha=pin_sha,
                cache_dir=cache_dir,
            )
            transpose = (node == "ending")
            n = act_orig.shape[0]
            heads = w.num_heads
            hd = w.q.shape[1]
            dim = hd // heads
            scale = dim**-0.5
            dtype = act_orig.dtype
            w_qkvg = torch.cat([w.q, w.k, w.v, w.gate], dim=1).to(dtype).contiguous()
            key_mask = pair_mask.transpose(0, 1).to(torch.bool)
            seq_valid = key_mask.any(dim=0)
            row_valid = key_mask.any(dim=1)
            valid_row_idx = torch.nonzero(row_valid, as_tuple=False).squeeze(-1)
            step = max(1, len(valid_row_idx) // sample_rows)
            chosen = valid_row_idx[::step][:sample_rows]
            band = len(chosen)

            bias = torch.empty((heads, n, n), device=act_orig.device, dtype=dtype)
            layer_norm_linear(act_orig, w.norm_scale, w.norm_offset, w.pair_bias, out=bias.permute(1, 2, 0),
                              fast_variance=True, backend="triton")
            rows = act_orig[:, chosen] if transpose else act_orig[chosen]
            proj = layer_norm_linear(rows, w.norm_scale, w.norm_offset, w_qkvg, fast_variance=True, backend="triton")
            q, k, v, _ = proj.split(hd, dim=-1)

            def by_head(t):
                t = t.unflatten(-1, (heads, dim))
                return (t.permute(1, 2, 0, 3) if transpose else t.permute(0, 2, 1, 3)).contiguous()

            qh, kh, vh = by_head(q), by_head(k), by_head(v)
            km_b = key_mask[chosen]
            valid_q = seq_valid[None].expand(band, n)

            acc_cache_path = (
                (cache_dir / f"{target}_{node}_nat1_acc{sample_rows}.pt")
                if cache_dir is not None else None
            )
            acc = _real_accuracy_gpu(
                act_orig, pair_mask, w, transpose=transpose, variants=[], sample_rows=sample_rows,
                acc_cache_path=acc_cache_path, batch_sha=cap_rec.get("batch_sha256"),
            )
            ab = torch.load(acc_cache_path, map_location="cpu", weights_only=False)
            ref_out = ab["ref_out"].to(device=act_orig.device, dtype=torch.float32)
            kept_stat = acc["kept_bf16"]
            null_qk = ab["null_qk"]
            null_bias = ab["null_bias"]
            null_v = ab["null_v"]

            order_stats = {}
            for ord_name in ("sequential", "diagonal", "bias_argmax"):
                out_ord, st_ord = eval_online_diag_skip(
                    qh, kh, vh, bias, km_b, scale=scale, order=ord_name,
                    skip_threshold=None, collect_stats=True,
                )
                order_stats[ord_name] = {
                    **st_ord,
                    "baseline_acc": _accuracy_metrics(out_ord, ref_out, valid_q, kept_stat, null_qk, null_bias, null_v),
                }

            diag_skip_acc = {"warp16x32": {}, "wg128x32": {}}
            for thr in (10.0, 12.0, 14.0, 16.0, 18.0, 20.0):
                out_w16, _ = eval_online_diag_skip(
                    qh, kh, vh, bias, km_b, scale=scale, order="diagonal",
                    skip_threshold=thr, skip_granularity="warp16x32",
                )
                diag_skip_acc["warp16x32"][str(int(thr))] = _accuracy_metrics(
                    out_w16, ref_out, valid_q, kept_stat, null_qk, null_bias, null_v
                )
            for thr in (14.0, 16.0, 18.0):
                out_wg, _ = eval_online_diag_skip(
                    qh, kh, vh, bias, km_b, scale=scale, order="diagonal",
                    skip_threshold=thr, skip_granularity="wg128x32",
                )
                diag_skip_acc["wg128x32"][str(int(thr))] = _accuracy_metrics(
                    out_wg, ref_out, valid_q, kept_stat, null_qk, null_bias, null_v
                )

            elapsed_s = round(time.perf_counter() - t0, 2)
            cell_rec = {
                "target": target,
                "node": node,
                "n": n,
                "elapsed_s": elapsed_s,
                "orders": order_stats,
                "diag_skip_accuracy": diag_skip_acc,
            }
            report["cells"].append(cell_rec)
            print(f"\n=== {target}/{node} (n={n}, {elapsed_s:.2f}s) ===")
            for ord_name in ("sequential", "diagonal", "bias_argmax"):
                os_rec = order_stats[ord_name]
                t14 = os_rec["thresholds"]["14"]
                t16 = os_rec["thresholds"]["16"]
                t20 = os_rec["thresholds"]["20"]
                ba = os_rec["baseline_acc"]
                print(
                    f"  {ord_name:11s}: ovf={os_rec['spec_overflow_after_step0_pct']:5.2f}% | "
                    f"T14(w16/wg)={t14['warp16x32_all_pct']:5.1f}/{t14['wg128x32_all_pct']:4.1f}% | "
                    f"T16(w16/w32/h64/wg/bb)={t16['warp16x32_all_pct']:5.1f}/{t16['warp32x32_all_pct']:4.1f}/"
                    f"{t16['half64x32_all_pct']:4.1f}/{t16['wg128x32_all_pct']:4.1f}/{t16['bias_bound_wg128x32_all_pct']:4.1f}% | "
                    f"T20(w16/wg)={t20['warp16x32_all_pct']:5.1f}/{t20['wg128x32_all_pct']:4.1f}% | "
                    f"baseAcc B={ba['ruleB_median_ratio']}/{ba['ruleB_p999_ratio']}x({ba['pass_ruleB']}) "
                    f"7qk={ba['rule7_worst_ratio']}x({ba['pass_rule7']})"
                )
            for gran in ("warp16x32", "wg128x32"):
                parts = []
                for thr_s, m in diag_skip_acc[gran].items():
                    parts.append(
                        f"T{thr_s}:B={m['ruleB_p999_ratio']:.3f}({m['pass_ruleB']}),7={m['rule7_worst_ratio']:.2f}({m['pass_rule7']})"
                    )
                print(f"  diag {gran:<9s}: " + " | ".join(parts))

            del act_orig, pair_mask, w, bias, q, k, v, qh, kh, vh
            torch.cuda.empty_cache()

    # Aggregate 6-cell summary
    summary_6 = {"orders": {}, "diag_acc_pass_counts": {"warp16x32": {}, "wg128x32": {}}}
    for ord_name in ("sequential", "diagonal", "bias_argmax"):
        summary_6["orders"][ord_name] = {
            "spec_overflow_mean_pct": round(
                statistics.mean(c["orders"][ord_name]["spec_overflow_after_step0_pct"] for c in report["cells"]), 3
            ),
            "thresholds_mean_all_pct": {},
        }
        for t in THRESHOLDS_DEFAULT:
            ts = str(int(t))
            summary_6["orders"][ord_name]["thresholds_mean_all_pct"][ts] = {
                k: round(statistics.mean(c["orders"][ord_name]["thresholds"][ts][k] for c in report["cells"]), 2)
                for k in (
                    "warp16x32_all_pct",
                    "warp32x32_all_pct",
                    "half64x32_all_pct",
                    "wg128x32_all_pct",
                    "bias_bound_wg128x32_all_pct",
                )
            }
    for gran, thrs in (("warp16x32", ("10", "12", "14", "16", "18", "20")), ("wg128x32", ("14", "16", "18"))):
        for ts in thrs:
            nb = sum(c["diag_skip_accuracy"][gran][ts]["pass_ruleB"] for c in report["cells"])
            n7 = sum(c["diag_skip_accuracy"][gran][ts]["pass_rule7"] for c in report["cells"])
            n_both = sum(
                c["diag_skip_accuracy"][gran][ts]["pass_ruleB"] and c["diag_skip_accuracy"][gran][ts]["pass_rule7"]
                for c in report["cells"]
            )
            summary_6["diag_acc_pass_counts"][gran][ts] = {
                "ruleB": nb, "rule7": n7, "both": n_both, "total": len(report["cells"]),
            }

    report["summary_6cell"] = summary_6
    (out_dir / "diag_skip_probe.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n=== 6-CELL MEAN SUMMARY ===")
    for ord_name in ("sequential", "diagonal", "bias_argmax"):
        o = summary_6["orders"][ord_name]
        t16 = o["thresholds_mean_all_pct"]["16"]
        print(
            f"  {ord_name:11s}: ovf={o['spec_overflow_mean_pct']:.3f}% | "
            f"T16 mean all-step skips w16={t16['warp16x32_all_pct']}% w32={t16['warp32x32_all_pct']}% "
            f"h64={t16['half64x32_all_pct']}% wg={t16['wg128x32_all_pct']}% bias_ub={t16['bias_bound_wg128x32_all_pct']}%"
        )
    print("  diag pass counts (Rule B & Rule 7):", summary_6["diag_acc_pass_counts"])
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--targets", default="L1,9RVY,9GK2")
    p.add_argument("--nodes", default="starting,ending")
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--sample-rows", type=int, default=32)
    args = p.parse_args()
    targets = [x.strip() for x in args.targets.split(",") if x.strip()]
    nodes = [x.strip() for x in args.nodes.split(",") if x.strip()]
    run_probe(args.out, targets, nodes, cache_dir=args.cache_dir, sample_rows=args.sample_rows)


if __name__ == "__main__":
    main()
