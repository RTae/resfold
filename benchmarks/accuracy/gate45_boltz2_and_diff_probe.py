"""Gate 45 Part B: Bug-fixed AF3 Diffusion L_anti check + Cross-Model Boltz-2 Universal Law Verification.

1. Bug-fixed AF3 Diffusion Transformer L_anti attention error (7NU0 and L1):
   Re-runs analyze_diffusion_logits_symmetry after fixing the +1e9 padding attn_mask sign bug in
   contraction_symmetry_probe.py:260, verifying drop_0bit, drop_far32, int4_1x32, int5_1x32, and int6_1x32
   across all 6 super-blocks (24 diffusion layers).

2. Cross-Model Universal Law on Released Boltz-2 (64-block Pairformer, boltz2_conf.state_dict.pt):
   Runs real Boltz-2 batches (complex.npz, protein.npz, smoke_n1024.npz) through the real 64-block Boltz-2
   Pairformer and measures:
   - All 64 blocks Pre-LN Z vs Post-LN X_ln outlier anatomy (verifies Pre-LN vs Post-LN LightNobel Discontinuity)
   - All 64 blocks 2D pair symmetry Z_sym
   - Layer-48 (3/4 depth, matching AF3 Layer-36 of 48) TriAttn (starting + ending) and TriMul (outgoing + incoming)
     under exact FP32 reference & BF16-ULP null (Rule B / Rule 7) across H1 (MXFP8 E4M3, E3M4, E2M5, FP8 E2M5,
     INT8, MXINT8, INT6, MXINT6, MXFP6 E2M3, NVFP4) and H4 (Symmetry-Split S_int8/uint6 + A_0bit/int4/int5).
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

    if not any(name in os.environ for name in VARIABLES):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

_BENCH_RUN_DIR = str(Path(__file__).resolve().parents[1] / "run")
if _BENCH_RUN_DIR not in sys.path:
    sys.path.insert(0, _BENCH_RUN_DIR)

from boltz2_model import load_batch as load_boltz2_batch  # noqa: E402
from official_model import load_batch as load_af3_batch  # noqa: E402

from benchmarks.accuracy.attention_input_error import (  # noqa: E402
    RULE_7_BAR,
    RULE_B_BAR,
    bf16_ulp,
    int8_max_anchored,
    summary,
)
from benchmarks.accuracy.contraction_symmetry_probe import (  # noqa: E402
    _kurtosis,
    analyze_diffusion_logits_symmetry,
)
from benchmarks.accuracy.operation_error import per_vector_errors  # noqa: E402
from benchmarks.accuracy.pair_outlier_precision_probe import (  # noqa: E402
    _ratio_dict,
    _repo_clean_state,
)
from benchmarks.accuracy.pair_scaling_probe import axis_outlier_anatomy  # noqa: E402
from benchmarks.accuracy.triop_xray_probe import (  # noqa: E402
    encode_bias_peak_custom,
    quant_mx_custom,
    symmetry_stats_2d,
)
from src.kernels.primitives import gated_linear_unit, layer_norm, linear  # noqa: E402
from src.models.af3 import OfficialAF3Config, PrecisionPolicy, load_official_params  # noqa: E402
from src.models.af3.features import batch_from_arrays  # noqa: E402
from src.models.af3.model import Model  # noqa: E402
from src.models.boltz2 import embedders as b2_embedders  # noqa: E402
from src.models.boltz2 import trunk as b2_trunk  # noqa: E402
from src.models.boltz2.config import Boltz2Config  # noqa: E402
from src.models.boltz2.weights import load_params as load_boltz2_params  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu  # noqa: E402

GIB = 2**30
MASKED = -1e9


# ------------------------------------------------------------------ Boltz-2 Layer-48 TriAttn & TriMul Evaluators


def _tensor_outlier_stats(t: torch.Tensor, sample_idx: torch.Tensor, valid_idx: torch.Tensor) -> dict:
    sub = t[sample_idx][:, valid_idx].float()
    anat = axis_outlier_anatomy(sub.reshape(-1, sub.shape[-1]))
    return {
        "ch_max_med": round(float(anat["ch_amax_max_over_med"]), 3),
        "row_max_med": round(float(anat["row_amax_max_over_med"]), 3),
        "kurtosis": _kurtosis(sub),
    }


def _eval_ratio_metrics(
    err: torch.Tensor,
    null_rec: dict,
) -> dict:
    s = summary(err)
    rd = _ratio_dict(s, null_rec)
    rd["pass_ruleB"] = bool(rd["p999_ratio"] <= RULE_B_BAR)
    rd["pass_rule7"] = bool(rd["worst_ratio"] <= RULE_7_BAR)
    return rd


@torch.no_grad()
def evaluate_boltz2_triattn_layer(
    pair_z: torch.Tensor,
    pair_mask: torch.Tensor,
    w,
    *,
    transpose: bool,
    sample_rows: int = 32,
) -> dict:
    """Evaluate H1 (E4M3 vs E3M4 vs E2M5 vs INT8/6/NVFP4) and H4 Symmetry-Split on real Boltz-2 TriAttn weights."""
    dev = pair_z.device
    n = int(pair_z.shape[0])
    valid_1d = pair_mask.diagonal() > 0.5
    valid_idx = torch.nonzero(valid_1d, as_tuple=False).squeeze(-1)
    n_v = int(valid_idx.numel())
    z = pair_z.float()
    pair_valid = pair_mask > 0.5

    # Boltz-2 uses two-pass LayerNorm (fast_variance=False) and bias_from_untransposed=False.
    x_ln = layer_norm(z, w.norm_scale.float(), w.norm_offset.float(), fast_variance=False)
    bias_raw = linear(x_ln, w.pair_bias.float()).permute(2, 0, 1).contiguous()  # [H, N, N]
    bias_eff = bias_raw.transpose(-1, -2).contiguous() if transpose else bias_raw
    b_sym_stats = symmetry_stats_2d(bias_eff, valid_idx, channels_last=False, chunk_ch=4, device=dev)

    # Sample evenly spaced valid rows (or columns when transposed)
    stride = max(1, n_v // min(sample_rows, n_v))
    row_idx = valid_idx[::stride][:sample_rows]
    rows_x = x_ln[:, row_idx].permute(1, 0, 2).contiguous() if transpose else x_ln[row_idx].contiguous()  # [R, N, C]
    heads = int(w.num_heads)
    hd = int(w.q.shape[-1])
    dim = hd // heads

    q = linear(rows_x, w.q.float()).unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()  # [R, H, N, D]
    k = linear(rows_x, w.k.float()).unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
    v = linear(rows_x, w.v.float()).unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
    row_mask = pair_mask[:, row_idx].T if transpose else pair_mask[row_idx]  # [R, N]
    key_mask = (row_mask > 0.5)[:, None, None, :]  # [R, 1, 1, N]
    scale = dim ** -0.5

    def _run_attn(q_t: torch.Tensor, k_t: torch.Tensor, v_t: torch.Tensor, b_t: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q_t.float() * scale, k_t.float().transpose(-1, -2)) + b_t.float()[None]
        scores = torch.where(key_mask, scores, torch.full_like(scores, MASKED))
        p = torch.softmax(scores, dim=-1)
        return torch.matmul(p, v_t.float())  # [R, H, N, D]

    ref = _run_attn(q, k, v, bias_eff)
    # Valid query positions inside each sampled row
    q_valid = row_mask > 0.5  # [R, N]

    def _vec_err(got: torch.Tensor) -> torch.Tensor:
        g_m = got.permute(0, 2, 1, 3).reshape(*q_valid.shape, hd)
        r_m = ref.permute(0, 2, 1, 3).reshape(*q_valid.shape, hd)
        return per_vector_errors(g_m, r_m, q_valid)

    # Genuine FP32 half-ULP BF16 nulls (matching Gate 44 protocol)
    b_null = _run_attn(q, k, v, bias_eff + 0.5 * bf16_ulp(bias_eff))
    null_b = summary(_vec_err(b_null))
    qk_null = _run_attn(q + 0.5 * bf16_ulp(q), k + 0.5 * bf16_ulp(k), v, bias_eff)
    null_qk = summary(_vec_err(qk_null))
    pv_null = _run_attn(q, k, v + 0.5 * bf16_ulp(v), bias_eff)
    null_pv = summary(_vec_err(pv_null))

    # H1 Bias arms
    bias_arms: dict[str, dict] = {}
    b_int8_max = int8_max_anchored(bias_eff.to(torch.bfloat16).float(), 1, 32, valid_k=valid_1d)
    bias_arms["ctrl_int8_max_anchored"] = _eval_ratio_metrics(_vec_err(_run_attn(q, k, v, b_int8_max)), null_b)
    for bname in ("bias_uint6_peak", "bias_ufp6_e2m4_peak", "bias_mxfp8_e2m5_peak"):
        bq = encode_bias_peak_custom(bias_eff, pair_valid, bname)
        bias_arms[bname] = _eval_ratio_metrics(_vec_err(_run_attn(q, k, v, bq)), null_b)
    for fmt in ("mxfp8_e4m3_1x32", "mxfp8_e3m4_1x32", "mxfp8_e2m5_1x32", "fp8_e2m5_1x32", "mxfp6_e2m3_1x32"):
        bq = quant_mx_custom(bias_eff, fmt, 32, pair_valid)
        bias_arms[f"signed_{fmt}"] = _eval_ratio_metrics(_vec_err(_run_attn(q, k, v, bq)), null_b)

    # H1 Q/K arms
    qk_arms: dict[str, dict] = {}
    for fmt in (
        "int8_1x32", "mxint8_1x32", "int6_1x32", "mxint6_1x32",
        "mxfp8_e4m3_1x32", "mxfp8_e3m4_1x32", "mxfp8_e2m5_1x32", "fp8_e2m5_1x32",
        "mxfp6_e2m3_1x32", "nvfp4_1x16",
    ):
        gs = 16 if fmt == "nvfp4_1x16" else 32
        qq = quant_mx_custom(q, fmt, gs)
        kq = quant_mx_custom(k, fmt, gs)
        qk_arms[fmt] = _eval_ratio_metrics(_vec_err(_run_attn(qq, kq, v, bias_eff)), null_qk)

    # H1 P/V (V-only BF16 P x quant V) arms
    pv_arms: dict[str, dict] = {}
    for fmt in ("int8_1x32", "int6_1x32", "mxfp8_e4m3_1x32", "mxfp8_e2m5_1x32", "fp8_e2m5_1x32", "mxfp6_e2m3_1x32"):
        vq = quant_mx_custom(v.transpose(-1, -2).contiguous(), fmt, 32).transpose(-1, -2).contiguous()
        pv_arms[f"bf16p_{fmt}"] = _eval_ratio_metrics(_vec_err(_run_attn(q, k, vq, bias_eff)), null_pv)

    # H4 Symmetry-Split Bias arms
    b_sym = 0.5 * (bias_eff + bias_eff.transpose(-1, -2))
    b_anti = 0.5 * (bias_eff - bias_eff.transpose(-1, -2))
    triu = torch.triu(torch.ones((n, n), device=dev, dtype=torch.bool))
    strict_triu = torch.triu(torch.ones((n, n), device=dev, dtype=torch.bool), diagonal=1)
    eye = torch.eye(n, device=dev, dtype=torch.bool)

    def _sym_mirror(t: torch.Tensor, anti: bool) -> torch.Tensor:
        if anti:
            m = torch.where(strict_triu[None], t, -t.transpose(-1, -2))
            return torch.where(eye[None], torch.zeros_like(m), m)
        return torch.where(triu[None], t, t.transpose(-1, -2))

    h4_split: dict[str, dict] = {}
    s_i8 = _sym_mirror(int8_max_anchored(b_sym.to(torch.bfloat16).float(), 1, 32, valid_k=valid_1d), anti=False)
    s_u6 = _sym_mirror(encode_bias_peak_custom(b_sym, pair_valid, "bias_uint6_peak"), anti=False)
    a_i4 = _sym_mirror(quant_mx_custom(b_anti, "int4_1x32", 32, pair_valid), anti=True)
    a_i5 = _sym_mirror(quant_mx_custom(b_anti, "int5_1x32", 32, pair_valid), anti=True)
    for label, b_rec in (
        ("sym_bf16__anti_drop_0bit", b_sym.to(torch.bfloat16).float()),
        ("sym_int8_max__anti_int4_1x32", s_i8 + a_i4),
        ("sym_int8_max__anti_int5_1x32", s_i8 + a_i5),
        ("sym_uint6_peak__anti_int4_1x32", s_u6 + a_i4),
    ):
        h4_split[label] = _eval_ratio_metrics(_vec_err(_run_attn(q, k, v, b_rec)), null_b)

    return {
        "n": n,
        "valid_tokens": n_v,
        "heads": heads,
        "dim": dim,
        "b_symmetry": b_sym_stats,
        "h1_bias_arms": bias_arms,
        "h1_qk_arms": qk_arms,
        "h1_pv_arms": pv_arms,
        "h4_bias_split_arms": h4_split,
    }


@torch.no_grad()
def evaluate_boltz2_trimul_layer(
    pair_z: torch.Tensor,
    pair_mask: torch.Tensor,
    w,
    *,
    outgoing: bool,
    sample_rows: int = 48,
) -> dict:
    """Evaluate H1 (E4M3 vs E3M4 vs E2M5 vs FP8 E2M5 vs INT8/6/NVFP4) and symmetry on real Boltz-2 TriMul weights."""
    dev = pair_z.device
    n, _, c = pair_z.shape
    valid_1d = pair_mask.diagonal() > 0.5
    valid_idx = torch.nonzero(valid_1d, as_tuple=False).squeeze(-1)
    n_v = int(valid_idx.numel())
    z = pair_z.float()
    x_ln = layer_norm(z, w.ln_scale.float(), w.ln_offset.float(), fast_variance=False)
    glu = torch.stack([w.w_gate.float(), w.w_projection.float()], dim=1)
    p = gated_linear_unit(x_ln, glu, "sigmoid").permute(2, 0, 1) * pair_mask[None].float()
    p = p.reshape(c, 2, n, n)
    a, b = p[:, 0].contiguous(), p[:, 1].contiguous()  # [C, N, N]

    sym_a = symmetry_stats_2d(a, valid_idx, channels_last=False, chunk_ch=32, device=dev)
    sym_b = symmetry_stats_2d(b, valid_idx, channels_last=False, chunk_ch=32, device=dev)

    stride = max(1, n_v // min(sample_rows, n_v))
    r_idx = valid_idx[::stride][:sample_rows]
    # Sampled left band vs full right operand along contraction axis k
    if outgoing:
        a_s = a[:, r_idx, :].contiguous()  # [C, R, N]
        b_s = b  # [C, N, N]
        x_s = x_ln[r_idx]  # [R, N, C]
        mask_s = pair_mask[r_idx] > 0.5  # [R, N]
    else:
        a_s = a[:, :, r_idx].transpose(1, 2).contiguous()  # [C, R, N] (k is last)
        b_s = b.transpose(1, 2).contiguous()  # [C, N, N] (k is last)
        x_s = x_ln[:, r_idx].transpose(0, 1).contiguous()  # [R, N, C]
        mask_s = pair_mask[:, r_idx].T > 0.5  # [R, N]

    gate_out = torch.sigmoid(linear(x_s, w.w_gating.float()))  # [R, N, C]

    def _run_block(a_t: torch.Tensor, b_t: torch.Tensor) -> torch.Tensor:
        cij = torch.matmul(a_t.float(), b_t.float().transpose(-1, -2))  # [C, R, N]
        out_ln = layer_norm(cij.permute(1, 2, 0), w.center_scale.float(), w.center_offset.float(), fast_variance=False)
        return linear(out_ln, w.w_output.float()) * gate_out

    ref = _run_block(a_s, b_s)

    def _vec_err(got: torch.Tensor) -> torch.Tensor:
        return per_vector_errors(got, ref, mask_s)

    null_rec = summary(_vec_err(_run_block(a_s + 0.5 * bf16_ulp(a_s), b_s + 0.5 * bf16_ulp(b_s))))
    arms: dict[str, dict] = {}
    arms["bf16"] = _eval_ratio_metrics(_vec_err(_run_block(a_s.to(torch.bfloat16), b_s.to(torch.bfloat16))), null_rec)
    for fmt in (
        "int8_1x32", "mxint8_1x32", "int6_1x32", "mxint6_1x32",
        "mxfp8_e4m3_1x32", "mxfp8_e3m4_1x32", "mxfp8_e2m5_1x32", "fp8_e2m5_1x32",
        "mxfp6_e2m3_1x32", "nvfp4_1x16",
    ):
        gs = 16 if fmt == "nvfp4_1x16" else 32
        aq = quant_mx_custom(a_s, fmt, gs)
        bq = quant_mx_custom(b_s, fmt, gs)
        arms[fmt] = _eval_ratio_metrics(_vec_err(_run_block(aq, bq)), null_rec)

    # Measure sparsity & kurtosis of a (valid tokens)
    av = a[:, valid_idx][:, :, valid_idx].float()
    av_flat = av.reshape(-1)
    kurt = float(((av_flat - av_flat.mean()) ** 4).mean() / (av_flat.var().clamp_min(1e-12) ** 2))
    frac_lt_01 = float((av_flat.abs() < 0.1).float().mean().item())

    return {
        "n": n,
        "valid_tokens": n_v,
        "channels": c,
        "a_kurtosis": round(kurt, 2),
        "a_frac_lt_01": round(frac_lt_01, 4),
        "a_symmetry": sym_a,
        "b_symmetry": sym_b,
        "h1_trimul_arms": arms,
    }


@torch.no_grad()
def run_boltz2_cross_model_check(
    *,
    weights_path: Path,
    batch_specs: list[tuple[str, Path]],
    device: torch.device,
    probe_layer: int = 48,
) -> dict:
    """Run Boltz-2 64-block Pairformer on real batches: 64-block LightNobel/Symmetry + Layer-48 H1 & H4."""
    t0 = time.perf_counter()
    params = load_boltz2_params(weights_path).to(device)
    print(f"[Gate 45-B] loaded Boltz-2 weights in {time.perf_counter() - t0:.2f}s", flush=True)
    cfg = Boltz2Config()
    pol = FastPolicy(backend="triton" if device.type == "cuda" else "torch", dtype=torch.bfloat16)

    out: dict = {"weights": str(weights_path), "probe_layer": probe_layer, "targets": {}}
    for tname, bpath in batch_specs:
        if not bpath.is_file():
            print(f"[Gate 45-B] skipping missing Boltz-2 batch {bpath}", flush=True)
            continue
        t_start = time.perf_counter()
        feats = load_boltz2_batch(bpath, device)
        s_inputs = b2_embedders.input_embedding(params, feats, cfg)
        init = b2_embedders.PairInit(params, s_inputs, feats)
        s_init = init.s_init
        z_init = init.whole(pol.band_rows)
        # Run Boltz-2's standard 4-pass trunk (recycling_steps=3), tracing all 64 Pairformer blocks on final pass 3.
        mask = feats["token_pad_mask"].float()  # [1, N]
        pair_mask = mask[:, :, None] * mask[:, None, :]  # [1, N, N]
        valid_idx = torch.nonzero(mask[0] > 0.5, as_tuple=False).squeeze(-1)
        n_v = int(valid_idx.numel())
        has_tpl = b2_embedders.has_template(feats)

        g = torch.Generator().manual_seed(1)
        passes = 4
        msa_list = [b2_trunk.msa_subsample(feats["msa"].shape[1], g, keep=1024) for _ in range(passes)]
        s = torch.zeros_like(s_init)
        z = torch.zeros_like(z_init)
        for pidx, msa_idx in enumerate(msa_list):
            s, z = b2_embedders.recycle(params, s_init, z_init, s, z, band_rows=pol.band_rows)
            if has_tpl:
                z = z + b2_trunk.template_module(
                    params, z, feats, pair_mask, num_blocks=cfg.template_blocks, policy=pol
                )
            z = z + b2_trunk.msa_module(
                params, z, s_inputs, feats, msa_idx, num_blocks=cfg.msa_blocks, policy=pol
            ).to(z)
            if pidx < passes - 1:
                z = z.to(pol.dtype)
                s, z = b2_trunk.pairformer(
                    params, s, z, mask, pair_mask, num_blocks=cfg.pairformer_blocks, policy=pol, inplace=True
                )
                s, z = s.float(), z.float()

        del s_init, z_init, init, s_inputs
        pair_w = z[0].to(pol.dtype).contiguous()  # [N, N, C]
        single_w = s[0].to(pol.single_track_dtype).contiguous()  # [N, C_s]
        pm2 = pair_mask[0].float()
        sm1 = mask[0].float()
        del z, s

        blocks = b2_trunk._blocks(params, b2_trunk.PAIRFORMER, cfg.pairformer_blocks, single=True)
        stride_s = max(1, n_v // min(32, n_v))
        sample_idx = valid_idx[::stride_s][:32]
        depth_trace = []
        layer48_results = {}
        for blk_idx, w_blk in enumerate(blocks):
            pw = w_blk.pair
            z_stats = _tensor_outlier_stats(pair_w, sample_idx, valid_idx)
            z_sym = symmetry_stats_2d(pair_w, valid_idx, channels_last=True, chunk_ch=32, device=device)
            # Post-LN TriAttn & TriMul inputs on sampled rows
            sub_z = pair_w[sample_idx][:, valid_idx].float()
            xln_ta = layer_norm(
                sub_z, pw.triangle_attention_starting.norm_scale.float(),
                pw.triangle_attention_starting.norm_offset.float(), fast_variance=False,
            )
            xln_tm = layer_norm(
                sub_z, pw.triangle_multiplication_outgoing.ln_scale.float(),
                pw.triangle_multiplication_outgoing.ln_offset.float(), fast_variance=False,
            )
            ta_a = axis_outlier_anatomy(xln_ta.reshape(-1, xln_ta.shape[-1]))
            tm_a = axis_outlier_anatomy(xln_tm.reshape(-1, xln_tm.shape[-1]))
            depth_trace.append({
                "block": blk_idx,
                "z_pre_ln": z_stats,
                "xln_triattn": {
                    "ch_max_med": round(float(ta_a["ch_amax_max_over_med"]), 3),
                    "row_max_med": round(float(ta_a["row_amax_max_over_med"]), 3),
                    "kurtosis": _kurtosis(xln_ta),
                },
                "xln_trimul": {
                    "ch_max_med": round(float(tm_a["ch_amax_max_over_med"]), 3),
                    "row_max_med": round(float(tm_a["row_amax_max_over_med"]), 3),
                    "kurtosis": _kurtosis(xln_tm),
                },
                "z_sym_share": z_sym["sym_energy_share"],
            })
            del sub_z, xln_ta, xln_tm

            if blk_idx == probe_layer:
                layer48_results["triattn_start"] = evaluate_boltz2_triattn_layer(
                    pair_w, pm2, pw.triangle_attention_starting, transpose=False
                )
                layer48_results["triattn_end"] = evaluate_boltz2_triattn_layer(
                    pair_w, pm2, pw.triangle_attention_ending, transpose=True
                )
                layer48_results["trimul_out"] = evaluate_boltz2_trimul_layer(
                    pair_w, pm2, pw.triangle_multiplication_outgoing, outgoing=True
                )
                layer48_results["trimul_in"] = evaluate_boltz2_trimul_layer(
                    pair_w, pm2, pw.triangle_multiplication_incoming, outgoing=False
                )

            pair_w, single_w = gpu.pairformer_iteration(
                w_blk, pair_w, pm2, single_w, sm1,
                policy=pol, conventions=b2_trunk.BOLTZ2_TRUNK_CONVENTIONS, inplace=True,
            )

        elapsed = round(time.perf_counter() - t_start, 2)
        z_ch = [b["z_pre_ln"]["ch_max_med"] for b in depth_trace]
        z_rw = [b["z_pre_ln"]["row_max_med"] for b in depth_trace]
        ta_rw = [b["xln_triattn"]["row_max_med"] for b in depth_trace]
        z_sy = [b["z_sym_share"] for b in depth_trace]
        rec = {
            "target": tname,
            "batch": str(bpath),
            "valid_tokens": n_v,
            "bucket": int(mask.shape[1]),
            "num_blocks": len(blocks),
            "elapsed_s": elapsed,
            "depth_summary_64blocks": {
                "z_pre_ln_ch_mm": [round(min(z_ch), 3), round(statistics.median(z_ch), 3), round(max(z_ch), 3)],
                "z_pre_ln_row_mm": [round(min(z_rw), 3), round(statistics.median(z_rw), 3), round(max(z_rw), 3)],
                "xln_triattn_row_mm": [round(min(ta_rw), 3), round(statistics.median(ta_rw), 3), round(max(ta_rw), 3)],
                "z_sym_share": [round(min(z_sy), 5), round(statistics.median(z_sy), 5), round(max(z_sy), 5)],
            },
            "depth_trace_64blocks": depth_trace,
            f"layer_{probe_layer}": layer48_results,
        }
        out["targets"][tname] = rec
        ta_s = layer48_results["triattn_start"]
        tm_o = layer48_results["trimul_out"]
        print(
            f"[Boltz-2 {tname} N={n_v}] {elapsed}s | Z_sym=[{min(z_sy):.4f},{max(z_sy):.4f}] "
            f"B_sym={ta_s['b_symmetry']['sym_energy_share']:.4f} | "
            f"QK E4M3={ta_s['h1_qk_arms']['mxfp8_e4m3_1x32']['p999_ratio']:.2f}x "
            f"E2M5={ta_s['h1_qk_arms']['mxfp8_e2m5_1x32']['p999_ratio']:.2f}x | "
            f"TriMul E4M3={tm_o['h1_trimul_arms']['mxfp8_e4m3_1x32']['p999_ratio']:.2f}x "
            f"E2M5={tm_o['h1_trimul_arms']['mxfp8_e2m5_1x32']['p999_ratio']:.2f}x "
            f"FP8_E2M5={tm_o['h1_trimul_arms']['fp8_e2m5_1x32']['p999_ratio']:.2f}x "
            f"INT8={tm_o['h1_trimul_arms']['int8_1x32']['p999_ratio']:.2f}x | "
            f"SymSplit(8+4)={ta_s['h4_bias_split_arms']['sym_int8_max__anti_int4_1x32']['p999_ratio']:.2f}x",
            flush=True,
        )
        del feats, pair_w, single_w, pm2, sm1, blocks
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del params
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ------------------------------------------------------------------ Bug-Fixed AF3 Diffusion L_anti Check


@torch.no_grad()
def run_af3_diffusion_l_anti_check(
    *,
    af3_weights: Path,
    af3_batches: list[tuple[str, Path]],
    device: torch.device,
) -> dict:
    t0 = time.perf_counter()
    params = load_official_params(af3_weights).to(device=device)
    print(f"[Gate 45-B] loaded AF3 weights for Diffusion L_anti check in {time.perf_counter() - t0:.2f}s", flush=True)
    cfg = OfficialAF3Config()
    fast_pol = FastPolicy(backend="triton" if device.type == "cuda" else "torch", dtype=torch.bfloat16)
    model = Model(params, config=cfg, policy=PrecisionPolicy("official"), fast_policy=fast_pol)

    out: dict = {"targets": {}}
    for tname, bpath in af3_batches:
        raw = load_af3_batch(bpath)
        batch = batch_from_arrays(raw["batch"], device=device)
        g = torch.Generator(device=device).manual_seed(1)
        emb = model.run_trunk(batch, num_recycles=10, generator=g)
        ds = analyze_diffusion_logits_symmetry(model, batch, emb)
        # Sanity assertion: with fixed attn_mask (-1e9 on padding), drop_0bit must be > 0.0!
        if ds["anti_attn_rel_err_mean"]["drop_0bit"] <= 0.0:
            raise RuntimeError(f"Diffusion L_anti check still gave 0.0 on {tname}; attn_mask bug not fixed!")
        out["targets"][tname] = ds
        print(
            f"[AF3 Diff L_anti {tname}] sym={ds['mean_sym_share']:.5f} | "
            f"mean_rel_err: {ds['anti_attn_rel_err_mean']}",
            flush=True,
        )
        del emb, batch, raw
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del params, model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--af3-weights", type=Path, default=Path("/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst"))
    ap.add_argument(
        "--boltz2-weights",
        type=Path,
        default=Path("/mnt/fuse4_data/tae/weights/bench_v2/boltz2/boltz2_conf.state_dict.pt"),
    )
    ap.add_argument("--data", type=Path, default=Path("/mnt/fuse4_data/tae"))
    ap.add_argument("--skip-af3-diff", action="store_true")
    ap.add_argument("--skip-boltz2", action="store_true")
    ap.add_argument("--unclean", action="store_true")
    args = ap.parse_args()

    commit, dirty = _repo_clean_state()
    if dirty and not args.unclean:
        raise SystemExit(f"refusing dirty repo at {commit}; commit cleanly or pass --unclean")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    payload: dict = {
        "gate": "gate45_partB_boltz2_and_diff_l_anti",
        "commit": commit,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "sf_card_bus": os.environ.get("SF_CARD_BUS"),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
    }

    if not args.skip_boltz2:
        b2_dir = args.data / "streamfold-reference-boltz2/batch"
        b2_specs = [
            ("protein", b2_dir / "protein.npz"),
            ("complex", b2_dir / "complex.npz"),
            ("smoke_n1024", b2_dir / "smoke_n1024.npz"),
        ]
        payload["boltz2_cross_model"] = run_boltz2_cross_model_check(
            weights_path=args.boltz2_weights, batch_specs=b2_specs, device=device, probe_layer=48
        )
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if not args.skip_af3_diff:
        af3_specs = [
            ("7NU0", args.data / "run/accuracy_t3/features/7NU0/7nu0_seed-1_batch.pkl.zst"),
            ("L1", args.data / "run/accuracy_long_20260924/features/L1/7uxt-assembly1_seed-1_batch.pkl.zst"),
        ]
        payload["af3_diffusion_l_anti_fixed"] = run_af3_diffusion_l_anti_check(
            af3_weights=args.af3_weights, af3_batches=af3_specs, device=device
        )
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== Gate 45-B complete: wrote {args.out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
