"""Round 046 Track A Level-2 accuracy gate for FP16-acc PV, HADD2 row-sum, and 1-byte bias formats."""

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
from src.kernels.flash_attention import reference_attention
from src.kernels.fused_linear import layer_norm_linear

RULE_B_BAR = 1.25
SUB_CHUNK = 32
CHUNKS_PER_STEP = SM90_KEY_TILE // SUB_CHUNK  # 4
KEY_CHUNK = 64
LOG2E = math.log2(math.e)
_E4M3_MAX = 448.0
_E5M2_MAX = 57344.0

# Match src/kernels/_triattn_sm90_fp16_cute.py QUAD_MASKS per 8 words (each word = 2 adjacent keys, alternating i=0/i=1).
_QUAD_MASKS: dict[int, tuple[bool, ...]] = {
    3: (True, False, False, True, False, False, True, False),
    4: (True, False, False, True, True, False, False, True),
    8: (True, True, True, True, True, True, True, True),
}


def _exp2_quad_fp16_exact(z_f16: torch.Tensor) -> torch.Tensor:
    """Bit-exact PyTorch model of exp2_quad_fp16x2 (hmin/hmax clamp + 1039 shift + Horner deg-2 + shf.l.clamp)."""
    zc = z_f16.clamp(min=-15.0, max=16.0).to(torch.float16)
    c_1039 = torch.tensor(1039.0, dtype=torch.float16, device=z_f16.device)
    c_m1039 = torch.tensor(-1039.0, dtype=torch.float16, device=z_f16.device)
    c2 = torch.tensor(0.239990234375, dtype=torch.float16, device=z_f16.device)
    c1 = torch.tensor(0.703125, dtype=torch.float16, device=z_f16.device)
    c_one = torch.tensor(1.0, dtype=torch.float16, device=z_f16.device)

    t = (zc + c_1039).to(torch.float16)
    fl = (t + c_m1039).to(torch.float16)
    f = (zc - fl).to(torch.float16)
    p = (c2 * f + c1).to(torch.float16)
    p = (p * f + c_one).to(torch.float16)

    t_u16 = t.view(torch.uint16).to(torch.int32)
    s_u16 = ((t_u16 << 10) & 0x7C00).to(torch.uint16).view(torch.float16)
    return (p.float() * s_u16.float()).to(torch.float16)


def _eval_p_fp16_hybrid(
    raw_scores_f16: torch.Tensor,
    neg_f16: torch.Tensor,
    scale_log2_f16: torch.Tensor,
    quad_pairs: int,
) -> torch.Tensor:
    """Evaluate exact SM90 hybrid (HFMA2-quad / ex2.approx.f16) weights for [..., 64] FP16 raw scores."""
    # Order along last axis = [..., 2 sub-chunks, 4 k-quads, 8 keys]
    z = (raw_scores_f16.float() * scale_log2_f16.float() + neg_f16[..., None].float()).to(torch.float16)
    p_mufu = torch.exp2(z.float()).to(torch.float16)
    if quad_pairs == 8:
        return _exp2_quad_fp16_exact(z)
    p_quad = _exp2_quad_fp16_exact(z)
    # In each 32-key subchunk (8 blocks of 4 keys distributed across lc=0..3), word pair w//2 picks mask entry:
    # row i=0 uses even entries (0,2,4,6), row i=1 uses odd entries (1,3,5,7); approximate 50%/50% per key block.
    mask8 = _QUAD_MASKS[quad_pairs]
    # Use balanced per-4-block pattern (i=0: [0,2,4,6], i=1: [1,3,5,7] matching 8-row MMA row pairs).
    n_q = z.shape[-2]
    row_odd = ((torch.arange(n_q, device=z.device) // 8) % 2) == 1  # [n_q]
    blk_even = torch.tensor([mask8[2 * b] for b in range(4)], device=z.device, dtype=torch.bool)
    blk_odd = torch.tensor([mask8[2 * b + 1] for b in range(4)], device=z.device, dtype=torch.bool)
    qmask = torch.where(row_odd[:, None], blk_odd[None, :], blk_even[None, :])  # [n_q, 4]
    z_view = p_quad.view(*z.shape[:-1], 2, 4, 8)
    m_view = p_mufu.view(*z.shape[:-1], 2, 4, 8)
    sel = qmask.view(*([1] * (z.ndim - 2)), n_q, 1, 4, 1)
    return torch.where(sel, z_view, m_view).reshape_as(z)


def _hadd2_rowsum_fp16_chunk(p_f16: torch.Tensor) -> torch.Tensor:
    """Exact HADD2 sequential FP16 rowsum tree (8 pairs per lc lane -> cast lo/hi to F32 -> sum)."""
    # p_f16: [..., 64]. Reshape into [..., 8_groups_of_8] = [..., 8 (k_word), 4 (lc), 2 (lo/hi)]
    lanes = p_f16.view(*p_f16.shape[:-1], 8, 4, 2).to(torch.float16)
    acc = torch.zeros((*p_f16.shape[:-1], 4, 2), dtype=torch.float16, device=p_f16.device)
    for w in range(8):
        acc = (acc.float() + lanes[..., w, :, :].float()).to(torch.float16)
    return acc.float().sum(dim=(-2, -1))


def _quant_bias_1byte(b_f16: torch.Tensor, mode: str) -> torch.Tensor:
    """Reconstruct dequantized FP16 bias after 1-byte compression."""
    heads = b_f16.shape[0]
    if mode == "fp16":
        return b_f16
    if mode == "e5m2_hi_byte":
        fin = torch.isfinite(b_f16)
        clamped = torch.where(fin, b_f16.float().clamp(-_E5M2_MAX, _E5M2_MAX), b_f16.float())
        q = clamped.to(torch.float8_e5m2).to(torch.float16)
        return torch.where(fin, q, b_f16)
    if mode in ("u8_max_k32", "u8_max_k64", "e4m3_row_k64"):
        grp = 32 if mode == "u8_max_k32" else 64
        n_q, n_k = b_f16.shape[1], b_f16.shape[2]
        pad_k = (-n_k) % grp
        bf = F.pad(b_f16.float(), (0, pad_k), value=float("-inf"))
        blk = bf.view(heads, n_q, -1, grp)
        fin = torch.isfinite(blk)
        if mode == "e4m3_row_k64":
            mx = torch.where(fin, blk.abs(), 0.0).amax(dim=-1, keepdim=True)
            sc = (mx / _E4M3_MAX).clamp(min=1e-12)
            q = torch.where(fin, (blk / sc).to(torch.float8_e4m3fn).float() * sc, float("-inf")).reshape(heads, n_q, -1)
            return torch.where(torch.isfinite(q), q.clamp(-65504.0, 65504.0), q).to(torch.float16)[:, :, :n_k]
        # u8 max-anchored per row per grp keys: encode (b_max - b) / step in [0..255]
        b_max = torch.where(fin, blk, -1e9).amax(dim=-1, keepdim=True)
        b_min = torch.where(fin, blk, +1e9).amin(dim=-1, keepdim=True)
        span = (b_max - b_min).clamp(min=0.0)
        step = torch.where(span > 0.0, span / 255.0, 1.0)
        codes = torch.round(((b_max - blk) / step).clamp(0.0, 255.0))
        rec = torch.where(fin, b_max - codes * step, float("-inf")).reshape(heads, n_q, -1)
        return torch.where(torch.isfinite(rec), rec.clamp(-65504.0, 65504.0), rec).to(torch.float16)[:, :, :n_k]
    raise ValueError(f"unknown bias mode {mode!r}")


def _make_variant_specs() -> list[dict]:
    specs: list[dict] = [
        {"name": "ctrl_fp32pv_smma_s7_hyb3", "pv": "fp32", "rsum": "f32", "shift": 7.0, "thresh": 32768.0, "qp": 3, "bias": "fp16"},
        {"name": "hadd2_fp32pv_s7_t4096_hyb3", "pv": "fp32", "rsum": "hadd2", "shift": 7.0, "thresh": 4096.0, "qp": 3, "bias": "fp16"},
        {"name": "hadd2_fp32pv_s7_t2048_hyb4", "pv": "fp32", "rsum": "hadd2", "shift": 7.0, "thresh": 2048.0, "qp": 4, "bias": "fp16"},
    ]
    for s in (0, 2, 3, 4, 5):
        specs.append({
            "name": f"fp16pv_pure_s{s}_hyb3", "pv": "fp16_pure", "rsum": "hadd2",
            "shift": float(s), "thresh": float(min(4096, 2 ** (s + 5))), "qp": 3, "bias": "fp16", "dyn": False,
        })
    for s in (2, 3):
        specs.append({
            "name": f"fp16pv_pure_s{s}_dyn_hyb3", "pv": "fp16_pure", "rsum": "hadd2",
            "shift": float(s), "thresh": float(min(4096, 2 ** (s + 5))), "qp": 3, "bias": "fp16", "dyn": True,
        })
    for qp in (4, 8):
        for s in (2, 3):
            specs.append({
                "name": f"fp16pv_pure_s{s}_hyb{qp}", "pv": "fp16_pure", "rsum": "hadd2",
                "shift": float(s), "thresh": float(min(4096, 2 ** (s + 5))), "qp": qp, "bias": "fp16", "dyn": False,
            })
    for k_flush, s in ((1, 4.0), (2, 3.0), (4, 2.0)):
        specs.append({
            "name": f"fp16pv_flush{k_flush}_s{int(s)}_hyb3", "pv": f"flush_{k_flush}", "rsum": "hadd2",
            "shift": s, "thresh": float(min(4096, 2 ** (int(s) + 5))), "qp": 3, "bias": "fp16",
        })
    for bmode in ("e5m2_hi_byte", "u8_max_k32", "u8_max_k64", "e4m3_row_k64"):
        specs.append({
            "name": f"bias_{bmode}", "pv": "fp32", "rsum": "hadd2",
            "shift": 7.0, "thresh": 4096.0, "qp": 3, "bias": bmode,
        })
    return specs


@torch.no_grad()
def eval_fp16pv_variants(
    qh: torch.Tensor,
    kh: torch.Tensor,
    vh: torch.Tensor,
    bias_bf16: torch.Tensor,
    key_mask: torch.Tensor,
    *,
    scale: float,
    specs: list[dict],
) -> tuple[dict[str, torch.Tensor], dict]:
    """Run exact SM90 k=64 online-softmax + 16-key-blocked HGMMA PV emulation across all specs."""
    band, heads, n, dim = qh.shape
    dev = qh.device
    scale_log2_f32 = float(scale * LOG2E)
    scale_log2_f16 = torch.tensor(scale_log2_f32, dtype=torch.float16, device=dev)

    n_qt = -(-n // SM90_QUERY_TILE)
    n_kt64 = -(-n // KEY_CHUNK)
    qp = n_qt * SM90_QUERY_TILE
    kp = n_kt64 * KEY_CHUNK
    chunk_r = 2 if n > 4096 else 4

    q_pad_f16 = F.pad(qh.to(torch.float16), (0, 0, 0, qp - n))
    k_pad_f16 = F.pad(kh.to(torch.float16), (0, 0, 0, kp - n))
    v_pad_f16 = F.pad(vh.to(torch.float16), (0, 0, 0, kp - n))
    km_pad = F.pad(key_mask.to(torch.bool), (0, kp - n), value=False)

    b_div = bias_bf16.float() / scale
    b_div_f16 = torch.where(torch.isfinite(b_div), b_div.clamp(-65504.0, 65504.0), b_div).to(torch.float16)

    bias_modes = sorted({sp["bias"] for sp in specs})
    b_pads: dict[str, torch.Tensor] = {}
    for bm in bias_modes:
        bq = _quant_bias_1byte(b_div_f16, bm)
        b_pads[bm] = F.pad(bq, (0, kp - n, 0, qp - n), value=float("-inf")).view(heads, n_qt, SM90_QUERY_TILE, n_kt64, KEY_CHUNK)

    q_tiles = q_pad_f16.view(band, heads, n_qt, SM90_QUERY_TILE, dim)
    k_tiles = k_pad_f16.view(band, heads, n_kt64, KEY_CHUNK, dim)
    v_tiles = v_pad_f16.view(band, heads, n_kt64, KEY_CHUNK, dim)
    km_tiles = km_pad.view(band, n_kt64, KEY_CHUNK)

    outputs = {sp["name"]: torch.empty((band, heads, n, dim), dtype=torch.float16, device=dev) for sp in specs}
    stats = {
        sp["name"]: {"max_abs_acc_o": 0.0, "all_finite": True, "slow_triggers": 0, "total_chunks": 0, "dyn_rescales": 0}
        for sp in specs
    }

    for r0 in range(0, band, chunk_r):
        r1 = min(band, r0 + chunk_r)
        br = r1 - r0
        shape_o = (br, heads, n_qt, SM90_QUERY_TILE, dim)
        shape_l = (br, heads, n_qt, SM90_QUERY_TILE)

        acc_o: dict[str, torch.Tensor] = {}
        acc_o_tmp: dict[str, torch.Tensor] = {}
        acc_l: dict[str, torch.Tensor] = {}
        neg_f16: dict[str, torch.Tensor] = {}
        for sp in specs:
            nm = sp["name"]
            acc_o[nm] = torch.zeros(shape_o, dtype=(torch.float16 if sp["pv"] == "fp16_pure" else torch.float32), device=dev)
            if sp["pv"].startswith("flush_"):
                acc_o_tmp[nm] = torch.zeros(shape_o, dtype=torch.float16, device=dev)
            acc_l[nm] = torch.zeros(shape_l, dtype=torch.float32, device=dev)
            neg_f16[nm] = torch.empty(shape_l, dtype=torch.float16, device=dev)

        qt = q_tiles[r0:r1].float()
        qt0, qt1 = qt[..., :16], qt[..., 16:]

        for kt in range(n_kt64):
            kc = k_tiles[r0:r1, :, kt].float()
            kc0 = kc[:, :, None, :, :16].transpose(-1, -2)
            kc1 = kc[:, :, None, :, 16:].transpose(-1, -2)
            dot0 = torch.matmul(qt0, kc0)
            dot1 = torch.matmul(qt1, kc1)
            vc = v_tiles[r0:r1, :, kt][:, :, None, :, :]  # [br, H, 1, 64, 32] float16
            kmc = km_tiles[r0:r1, kt][:, None, None, None, :]

            raw_by_bias: dict[str, torch.Tensor] = {}
            for bm in bias_modes:
                bc = b_pads[bm][:, :, :, kt, :][None]  # [1, H, qt, 128, 64] float16
                s0 = (dot0 + bc.float()).to(torch.float16)
                s1 = (s0.float() + dot1).to(torch.float16)
                raw_by_bias[bm] = torch.where(kmc, s1, torch.full_like(s1, float("-inf")))

            for sp in specs:
                nm = sp["name"]
                st = stats[nm]
                raw = raw_by_bias[sp["bias"]]
                shift = sp["shift"]
                thresh = sp["thresh"]
                if kt == 0:
                    mx_l2 = (raw.amax(dim=-1).float() * scale_log2_f32)
                    fin = mx_l2 > float("-inf")
                    neg_raw = torch.where(fin, shift - mx_l2, 1031.0)
                    neg_f16[nm] = neg_raw.clamp(-65504.0, 65504.0).to(torch.float16)
                    p = _eval_p_fp16_hybrid(raw, neg_f16[nm], scale_log2_f16, sp["qp"])
                    p = torch.where(kmc, p, torch.zeros_like(p))
                else:
                    p = _eval_p_fp16_hybrid(raw, neg_f16[nm], scale_log2_f16, sp["qp"])
                    p = torch.where(kmc, p, torch.zeros_like(p))
                    st["total_chunks"] += 1
                    ovf = (p.float() > thresh) | (~torch.isfinite(p))
                    if bool(ovf.any().item()):
                        st["slow_triggers"] += 1
                        mx_l2 = (raw.amax(dim=-1).float() * scale_log2_f32)
                        fin = mx_l2 > float("-inf")
                        old_neg = neg_f16[nm].float()
                        cand = torch.where(fin, shift - mx_l2, old_neg).clamp(-65504.0, 65504.0).to(torch.float16)
                        grow = fin & (cand.float() < old_neg)
                        if bool(grow.any().item()):
                            alpha = torch.where(grow, torch.exp2(cand.float() - old_neg), 1.0)
                            neg_f16[nm] = torch.where(grow, cand, neg_f16[nm])
                            if sp["pv"] == "fp16_pure":
                                a16 = alpha.to(torch.float16)[..., None]
                                acc_o[nm] = (acc_o[nm].float() * a16.float()).to(torch.float16)
                            elif sp["pv"].startswith("flush_"):
                                acc_o[nm] = acc_o[nm] * alpha[..., None]
                                a16 = alpha.to(torch.float16)[..., None]
                                acc_o_tmp[nm] = (acc_o_tmp[nm].float() * a16.float()).to(torch.float16)
                            else:
                                acc_o[nm] = acc_o[nm] * alpha[..., None]
                            acc_l[nm] = acc_l[nm] * alpha
                            p = _eval_p_fp16_hybrid(raw, neg_f16[nm], scale_log2_f16, sp["qp"])
                            p = torch.where(kmc, p, torch.zeros_like(p))

                # Update rowsum
                if sp["rsum"] == "hadd2":
                    acc_l[nm] = acc_l[nm] + _hadd2_rowsum_fp16_chunk(p)
                else:
                    acc_l[nm] = acc_l[nm] + p.float().sum(dim=-1)

                # Dynamic FP16-PV guard if acc_l grows large (> 4096.0)
                if sp.get("dyn", False):
                    need_dyn = acc_l[nm] > 4096.0
                    if bool(need_dyn.any().item()):
                        st["dyn_rescales"] += 1
                        scale_d = torch.where(need_dyn, 0.25, 1.0)
                        acc_o[nm] = (acc_o[nm].float() * scale_d[..., None]).to(torch.float16)
                        acc_l[nm] = acc_l[nm] * scale_d
                        neg_f16[nm] = torch.where(need_dyn, (neg_f16[nm].float() - 2.0).to(torch.float16), neg_f16[nm])

                # PV update
                if sp["pv"] == "fp32":
                    acc_o[nm] = acc_o[nm] + torch.matmul(p.float(), vc.float())
                else:
                    # Exact 4x k=16 HGMMA.F16.F16.F16 accumulation
                    target_o = acc_o[nm] if sp["pv"] == "fp16_pure" else acc_o_tmp[nm]
                    pf = p.float()
                    vf = vc.float()
                    for kb in range(4):
                        k0, k1 = kb * 16, (kb + 1) * 16
                        target_o = (target_o.float() + torch.matmul(pf[..., k0:k1], vf[..., k0:k1, :])).to(torch.float16)
                        fin_o = bool(torch.isfinite(target_o).all().item())
                        st["all_finite"] = st["all_finite"] and fin_o
                        mx_o = float(torch.nan_to_num(target_o.float(), nan=65536.0).abs().amax().item())
                        st["max_abs_acc_o"] = max(st["max_abs_acc_o"], mx_o)
                    if sp["pv"] == "fp16_pure":
                        acc_o[nm] = target_o
                    else:
                        acc_o_tmp[nm] = target_o
                        k_flush = int(sp["pv"].split("_")[1])
                        step_mod = k_flush * 2  # k_flush is 128-key steps -> 2x 64-key chunks per 128-key step
                        if (kt + 1) % step_mod == 0 or kt == n_kt64 - 1:
                            acc_o[nm] = acc_o[nm] + acc_o_tmp[nm].float()
                            acc_o_tmp[nm].zero_()

        for sp in specs:
            nm = sp["name"]
            inv = torch.where(acc_l[nm] > 0.0, 1.0 / acc_l[nm], torch.zeros_like(acc_l[nm]))
            out = (acc_o[nm].float() * inv[..., None]).reshape(br, heads, qp, dim)[:, :, :n, :].to(torch.float16)
            outputs[nm][r0:r1] = out

    return outputs, stats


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
        "median": round(st["median"], 6),
        "p999": round(st["p999"], 6),
        "worst": round(st["worst"], 6),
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
def run_adversarial(specs: list[dict], device: torch.device) -> dict:
    """Evaluate 1-peak-2048-tail and flat-8192 adversarial stress cases against FP32 reference_attention."""
    out: dict = {}
    g = torch.Generator(device="cpu").manual_seed(46001)
    heads, dim = 4, 32
    scale = dim ** -0.5

    # Case 1: 1-peak + 2047-tail (n=2048)
    n1 = 2048
    q1 = torch.randn((2, heads, n1, dim), generator=g, dtype=torch.bfloat16).to(device) * 0.8
    k1 = torch.randn((2, heads, n1, dim), generator=g, dtype=torch.bfloat16).to(device) * 0.8
    v1 = torch.randn((2, heads, n1, dim), generator=g, dtype=torch.bfloat16).to(device) * 1.2
    b1 = torch.randn((heads, n1, n1), generator=g, dtype=torch.bfloat16).to(device) * 0.2
    b1[:, :, 0] = 12.0  # strong +12 logit peak on key 0 with 2047-key tail
    km1 = torch.ones((2, n1), dtype=torch.bool, device=device)

    # Case 2: flat-8192 (n=8192)
    n2 = 8192
    q2 = (torch.ones((1, heads, n2, dim), dtype=torch.bfloat16, device=device) * 0.25)
    k2 = (torch.ones((1, heads, n2, dim), dtype=torch.bfloat16, device=device) * 0.25)
    v2 = torch.randn((1, heads, n2, dim), generator=g, dtype=torch.bfloat16).to(device) * 1.5
    b2 = torch.zeros((heads, n2, n2), dtype=torch.bfloat16, device=device)
    km2 = torch.ones((1, n2), dtype=torch.bool, device=device)

    for cname, q, k, v, b, km in (
        ("adv_1peak_2048tail", q1, k1, v1, b1, km1),
        ("adv_flat_8192", q2, k2, v2, b2, km2),
    ):
        ref = reference_attention(q.float(), k.float(), v.float(), bias=b[None].float(), key_mask=km, mask_mode="where")
        outs, stats = eval_fp16pv_variants(q, k, v, b, km, scale=scale, specs=specs)
        valid_q = torch.ones((q.shape[0], q.shape[2]), dtype=torch.bool, device=device)
        res_c: dict[str, dict] = {}
        for nm, val in outs.items():
            errs = per_vector_errors(val.float().transpose(1, 2).flatten(-2), ref.transpose(1, 2).flatten(-2), valid_q)
            st_e = summary(errs.cpu())
            diff = (val.float() - ref).abs()
            max_abs = float(torch.nan_to_num(diff, nan=999.0).max().item())
            res_c[nm] = {
                "all_finite": bool(torch.isfinite(val).all().item()) and stats[nm]["all_finite"],
                "max_abs_acc_o": round(stats[nm]["max_abs_acc_o"], 2),
                "max_abs_err": round(max_abs, 5),
                "med_rel_err": round(st_e["median"], 6),
                "p999_rel_err": round(st_e["p999"], 6),
                "dyn_rescales": stats[nm]["dyn_rescales"],
                "slow_triggers": stats[nm]["slow_triggers"],
            }
        out[cname] = res_c
        del ref, outs
        torch.cuda.empty_cache()
    return out


@torch.no_grad()
def run_probe(
    out_dir: Path,
    targets: list[str],
    nodes: list[str],
    *,
    cache_dir: Path | None = None,
    sample_rows: int = 32,
) -> dict:
    from benchmarks.kernels.triattn_int8_bench import (
        _REAL_SUMS_MAP,
        _gpu_info,
        _load_or_capture_real,
        _real_accuracy_gpu,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    weights = Path(os.environ["STREAMFOLD_AF3_WEIGHTS"])
    specs = _make_variant_specs()
    report: dict = {"gpu": _gpu_info(), "sample_rows": sample_rows, "cells": [], "adversarial": {}}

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
            scale = dim ** -0.5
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
            layer_norm_linear(
                act_orig, w.norm_scale, w.norm_offset, w.pair_bias, out=bias.permute(1, 2, 0),
                fast_variance=True, backend="triton",
            )
            rows = act_orig[:, chosen] if transpose else act_orig[chosen]
            proj = layer_norm_linear(rows, w.norm_scale, w.norm_offset, w_qkvg, fast_variance=True, backend="triton")
            q, k, v, _ = proj.split(hd, dim=-1)

            def by_head(t):
                t = t.unflatten(-1, (heads, dim))
                return (t.permute(1, 2, 0, 3) if transpose else t.permute(0, 2, 1, 3)).contiguous()

            qh, kh, vh = by_head(q), by_head(k), by_head(v)
            km_b = key_mask[chosen]
            valid_q = seq_valid[None].expand(band, n)

            acc_cache_path = (cache_dir / f"{target}_{node}_nat1_acc{sample_rows}.pt") if cache_dir is not None else None
            acc = _real_accuracy_gpu(
                act_orig, pair_mask, w, transpose=transpose, variants=[], sample_rows=sample_rows,
                acc_cache_path=acc_cache_path, batch_sha=cap_rec.get("batch_sha256"),
            )
            ab = torch.load(acc_cache_path, map_location="cpu", weights_only=False)
            ref_out = ab["ref_out"].to(device=act_orig.device, dtype=torch.float32)
            kept_stat = acc["kept_bf16"]
            null_qk, null_bias, null_v = ab["null_qk"], ab["null_bias"], ab["null_v"]

            outs, stats = eval_fp16pv_variants(qh, kh, vh, bias, km_b, scale=scale, specs=specs)
            acc_map: dict[str, dict] = {}
            for sp in specs:
                nm = sp["name"]
                m = _accuracy_metrics(outs[nm], ref_out, valid_q, kept_stat, null_qk, null_bias, null_v)
                st_nm = stats[nm]
                trig_pct = (st_nm["slow_triggers"] / max(st_nm["total_chunks"], 1)) * 100.0
                m["max_abs_acc_o"] = round(st_nm["max_abs_acc_o"], 2)
                m["all_finite"] = st_nm["all_finite"] and bool(torch.isfinite(outs[nm]).all().item())
                m["slow_trigger_pct"] = round(trig_pct, 2)
                m["dyn_rescales"] = st_nm["dyn_rescales"]
                acc_map[nm] = m

            elapsed_s = round(time.perf_counter() - t0, 2)
            report["cells"].append({"target": target, "node": node, "n": n, "elapsed_s": elapsed_s, "accuracy": acc_map})
            print(f"\n=== {target}/{node} (n={n}, {elapsed_s:.2f}s) ===")
            for nm, m in acc_map.items():
                print(
                    f"  {nm:30s}: B={m['ruleB_median_ratio']:5.3f}/{m['ruleB_p999_ratio']:6.3f}x({str(m['pass_ruleB']):5s}) "
                    f"7qk={m['rule7_median_ratio']:5.3f}/{m['rule7_worst_ratio']:5.3f}x "
                    f"7v={m['rule7_v_median_ratio']:5.3f}/{m['rule7_v_worst_ratio']:5.3f}x({str(m['pass_rule7']):5s}) "
                    f"maxO={m['max_abs_acc_o']:7.1f} fin={m['all_finite']} slow={m['slow_trigger_pct']:5.1f}%"
                )
            del outs, bias, proj, q, k, v, qh, kh, vh, ref_out, ab, act_orig, pair_mask, w
            torch.cuda.empty_cache()

    report["adversarial"] = run_adversarial(specs, torch.device("cuda"))
    print("\n=== ADVERSARIAL STRESS SUMMARY ===")
    for cname, cmap in report["adversarial"].items():
        print(f"-- {cname} --")
        for nm, r in cmap.items():
            print(
                f"  {nm:30s}: fin={str(r['all_finite']):5s} maxO={r['max_abs_acc_o']:8.1f} "
                f"maxAbs={r['max_abs_err']:8.4f} medRel={r['med_rel_err']:8.5f} dyn={r['dyn_rescales']}"
            )

    summary_6 = {"variants": {}}
    for sp in specs:
        nm = sp["name"]
        rows = [c["accuracy"][nm] for c in report["cells"]]
        summary_6["variants"][nm] = {
            "pass_ruleB_count": sum(1 for r in rows if r["pass_ruleB"]),
            "pass_rule7_count": sum(1 for r in rows if r["pass_rule7"]),
            "pass_both_count": sum(1 for r in rows if r["pass_ruleB"] and r["pass_rule7"]),
            "all_finite_6": all(r["all_finite"] for r in rows),
            "max_ruleB_p999": max(r["ruleB_p999_ratio"] for r in rows),
            "max_rule7_qk_worst": max(r["rule7_worst_ratio"] for r in rows),
            "max_rule7_v_worst": max(r["rule7_v_worst_ratio"] for r in rows),
            "max_abs_acc_o_6": max(r["max_abs_acc_o"] for r in rows),
            "max_slow_trigger_pct": max(r["slow_trigger_pct"] for r in rows),
            "total_cells": len(rows),
        }
    report["summary_6cell"] = summary_6
    (out_dir / "fp16pv_probe.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n=== 6-CELL FP16-PV + 1B-BIAS SUMMARY ===")
    for nm, s in summary_6["variants"].items():
        print(
            f"  {nm:30s}: B={s['pass_ruleB_count']}/6(max={s['max_ruleB_p999']:6.3f}x) "
            f"7={s['pass_rule7_count']}/6(qk={s['max_rule7_qk_worst']:5.3f},v={s['max_rule7_v_worst']:5.3f}) "
            f"both={s['pass_both_count']}/6 fin={s['all_finite_6']} maxO={s['max_abs_acc_o_6']:7.1f} "
            f"slow={s['max_slow_trigger_pct']:5.1f}%"
        )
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
