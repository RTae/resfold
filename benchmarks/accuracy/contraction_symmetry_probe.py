"""Gate 44 Probe 2: 48-Block Depth Profile, Diffusion-Logits Symmetry (H4), and Fixed-Point Contraction (H5).

Runs full real AF3 trunks (7NU0 & L1, PrecisionPolicy('official'), FastPolicy(), identical msa_pass_permutations)
without editing src/, measuring:
  1. Clean BF16 control + 48-block Pre-LN Z vs Post-LN X_ln anatomy (direct LightNobel ISCA '25 cross-check) +
     sym_energy_share of Z (full & far32) across passes 0..10 + diffusion pair logits L symmetry & L_anti error.
  2. H5-A: Boundary kick at pass 5 (none=0.0 sanity check, mxfp8, nvfp4, gauss_20pct) -> contraction rho(6..10).
  3. H5-B: Per-block low-precision early passes (0..polish_start-1) + BF16 polish -> distogram KL & contact agreement.
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

    if not any(name in os.environ for name in VARIABLES):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy.pair_outlier_precision_probe import _repo_clean_state  # noqa: E402
from benchmarks.accuracy.pair_scaling_probe import axis_outlier_anatomy  # noqa: E402
from benchmarks.accuracy.triop_xray_probe import quant_mx_custom, symmetry_stats_2d  # noqa: E402
from benchmarks.run.triattn_sparsity import load_complex  # noqa: E402
from src.kernels.constants import LAYER_NORM_EPS  # noqa: E402
from src.kernels.primitives import layer_norm, linear  # noqa: E402
from src.models.af3 import OfficialAF3Config, PrecisionPolicy, diffusion, load_official_params  # noqa: E402
from src.models.af3.blocks import adaptive_layernorm, self_attention, transition_block  # noqa: E402
from src.models.af3.evoformer import evoformer  # noqa: E402
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS, pairformer_block  # noqa: E402
from src.models.af3.model import Model, msa_pass_permutations  # noqa: E402
from src.models.af3.trunk import TRUNK_PAIRFORMER_SCOPE, _layers  # noqa: E402
from src.models.af3.weights import ParamScope  # noqa: E402
from src.runtime.memory import working_copy  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu  # noqa: E402

# ------------------------------------------------------------------ Helpers: Chunked Pair Metrics & Distogram/Contacts


@torch.no_grad()
def pair_error_vs_ref(
    curr_pair: torch.Tensor,
    ref_pair_cpu: torch.Tensor,
    valid_idx: torch.Tensor,
    *,
    chunk_rows: int = 256,
) -> dict:
    """Relative Frobenius error and global cosine similarity of ``curr_pair`` vs ``ref_pair_cpu`` on valid tokens."""
    n_v = int(valid_idx.numel())
    dev = curr_pair.device
    v_dev = valid_idx.to(device=dev)
    v_cpu = valid_idx.cpu()
    err_sq = 0.0
    ref_sq = 0.0
    cur_sq = 0.0
    dot = 0.0
    for r0 in range(0, n_v, chunk_rows):
        r1 = min(n_v, r0 + chunk_rows)
        ri_d = v_dev[r0:r1]
        ri_c = v_cpu[r0:r1]
        cb = curr_pair[ri_d][:, v_dev].float()
        rb = ref_pair_cpu[ri_c][:, v_cpu].to(device=dev, dtype=torch.float32)
        err_sq += float((cb - rb).pow(2).sum(dtype=torch.float64).item())
        ref_sq += float(rb.pow(2).sum(dtype=torch.float64).item())
        cur_sq += float(cb.pow(2).sum(dtype=torch.float64).item())
        dot += float((cb * rb).sum(dtype=torch.float64).item())
        del cb, rb
    return {
        "rel_err": round((err_sq ** 0.5) / max(ref_sq ** 0.5, 1e-12), 6),
        "cos": round(dot / max((cur_sq ** 0.5) * (ref_sq ** 0.5), 1e-12), 6),
    }


def contraction_ratio(curr_err: float, prev_err: float) -> float | None:
    """Empirical fixed-point contraction factor ``rho = err(t) / err(t-1)``."""
    if prev_err <= 1e-12:
        return None
    return round(curr_err / prev_err, 4)


@torch.no_grad()
def quantize_pair_chunked_(pair: torch.Tensor, valid_mask_2d: torch.Tensor, fmt: str, row_chunk: int = 256) -> None:
    """Quantize valid entries of ``pair [N, N, C]`` in place along row chunks to bound VRAM."""
    n = pair.shape[0]
    gs = 16 if fmt == "nvfp4_1x16" else 32
    orig_dtype = pair.dtype
    for r0 in range(0, n, row_chunk):
        r1 = min(n, r0 + row_chunk)
        blk = pair[r0:r1].float()
        m_blk = valid_mask_2d[r0:r1, :, None]
        q = quant_mx_custom(blk, fmt, group_size=gs, valid=m_blk)
        pair[r0:r1].copy_(torch.where(m_blk, q, blk).to(orig_dtype))
        del blk, q


@torch.no_grad()
def compute_distogram_contact_metrics(
    got_dgram_logits: torch.Tensor,
    ctrl_dgram_logits: torch.Tensor,
    got_contacts: torch.Tensor,
    ctrl_contacts: torch.Tensor,
    seq_mask: torch.Tensor,
) -> dict:
    """Distogram KL(P_ctrl || P_got), contact MAE, Pearson r, and top-L/2 / top-L agreement on valid off-diagonal."""
    v = torch.nonzero(seq_mask.to(torch.bool), as_tuple=False).squeeze(-1)
    n_v = int(v.numel())
    if n_v < 2:
        return {}

    gc = got_dgram_logits[v][:, v].float()
    cc = ctrl_dgram_logits[v][:, v].float()
    log_p_c = F.log_softmax(cc, dim=-1)
    log_p_g = F.log_softmax(gc, dim=-1)
    p_c = log_p_c.exp()
    kl = float((p_c * (log_p_c - log_p_g)).sum(dim=-1).mean().item())

    g_con = got_contacts[v][:, v].float()
    c_con = ctrl_contacts[v][:, v].float()
    idx = torch.arange(n_v, device=g_con.device)
    triu_l = (idx[None, :] - idx[:, None]) >= 6
    gv = g_con[triu_l]
    cv = c_con[triu_l]
    if gv.numel() == 0:
        triu_l = idx[None, :] > idx[:, None]
        gv, cv = g_con[triu_l], c_con[triu_l]

    mae = float((gv - cv).abs().mean().item())
    max_diff = float((gv - cv).abs().max().item())
    g0 = gv - gv.mean()
    c0 = cv - cv.mean()
    corr = float((g0 * c0).sum().item() / max(float((g0.pow(2).sum() * c0.pow(2).sum()).sqrt().item()), 1e-12))

    agree = {}
    for label, k_pairs in (("top_L_2", max(1, n_v // 2)), ("top_L", max(1, n_v))):
        k_use = min(k_pairs, int(gv.numel()))
        ig = set(torch.topk(gv, k=k_use).indices.tolist())
        ic = set(torch.topk(cv, k=k_use).indices.tolist())
        agree[label] = round(len(ig & ic) / max(k_use, 1), 4)
        agree[f"{label}_jaccard"] = round(len(ig & ic) / max(len(ig | ic), 1), 4)

    return {
        "dgram_kl_mean": round(kl, 6),
        "contact_mae": round(mae, 6),
        "contact_max_diff": round(max_diff, 5),
        "contact_pearson_r": round(corr, 5),
        **agree,
    }


def _kurtosis(x: torch.Tensor) -> float:
    xf = x.float().reshape(-1)
    m = xf.mean()
    sd = xf.std().clamp_min(1e-12)
    return round(float(((xf - m) / sd).pow(4).mean().item()), 3)


def _summarize_block_trace(
    l_idx: int,
    pair: torch.Tensor,
    prev_sample: torch.Tensor | None,
    w_block,
    sample_idx: torch.Tensor,
    valid_idx: torch.Tensor,
) -> tuple[dict, torch.Tensor]:
    """Extract Pre-LN Z and Post-LN X_ln anatomy across blocks 0..47 without mutating ``pair``."""
    v_dev = valid_idx.to(device=pair.device)
    s_dev = sample_idx.to(device=pair.device)
    curr_s = pair[s_dev][:, v_dev].float()
    z_anat = axis_outlier_anatomy(curr_s.reshape(-1, curr_s.shape[-1]))
    # Post-LN X_ln at TriAttn starting & TriMul outgoing
    wa = w_block.pair.triangle_attention_starting
    wm = w_block.pair.triangle_multiplication_outgoing
    xln_ta = layer_norm(curr_s, wa.norm_scale.float(), wa.norm_offset.float(), eps=LAYER_NORM_EPS, fast_variance=True)
    xln_tm = layer_norm(curr_s, wm.ln_scale.float(), wm.ln_offset.float(), eps=LAYER_NORM_EPS, fast_variance=True)
    ta_anat = axis_outlier_anatomy(xln_ta.reshape(-1, xln_ta.shape[-1]))
    tm_anat = axis_outlier_anatomy(xln_tm.reshape(-1, xln_tm.shape[-1]))

    rel_upd = None
    if prev_sample is not None:
        rel_upd = round(float((curr_s - prev_sample).pow(2).sum().sqrt().item()
                              / prev_sample.pow(2).sum().sqrt().clamp_min(1e-12).item()), 5)

    z_sym_share = symmetry_stats_2d(pair, valid_idx, channels_last=True, chunk_ch=32)["sym_energy_share"]
    row = {
        "block": l_idx,
        "z_pre_ln": {
            "ch_max_med": z_anat.get("ch_amax_max_over_med"),
            "row_max_med": z_anat.get("row_amax_max_over_med"),
            "kurtosis": _kurtosis(curr_s),
        },
        "xln_triattn": {
            "ch_max_med": ta_anat.get("ch_amax_max_over_med"),
            "row_max_med": ta_anat.get("row_amax_max_over_med"),
            "kurtosis": _kurtosis(xln_ta),
        },
        "xln_trimul": {
            "ch_max_med": tm_anat.get("ch_amax_max_over_med"),
            "row_max_med": tm_anat.get("row_amax_max_over_med"),
            "kurtosis": _kurtosis(xln_tm),
        },
        "z_sym_share": z_sym_share,
        "block_rel_delta": rel_upd,
    }
    return row, curr_s


# ------------------------------------------------------------------ Diffusion Pair Logits L Symmetry (H4)


@torch.no_grad()
def analyze_diffusion_logits_symmetry(
    model: Model,
    batch: dict,
    embeddings: dict,
    *,
    sample_step: int = 150,
    seed: int = 1,
) -> dict:
    """Measure H4 2D symmetry across all 24 diffusion blocks (6x4) and L_anti perturbation error on real Q,K,V."""
    p = diffusion._head_scope(model.diffusion_scope)
    dev = embeddings["single"].device
    pair_cond = diffusion.pair_conditioning(model.diffusion_scope, batch, embeddings["pair"], band_rows=128)
    transformer = p.child("transformer")
    pair_act = diffusion.transformer_pair_act(transformer, pair_cond.to(torch.float32), band_rows=128)
    del pair_cond

    # Run 1 real denoiser step at mid-late denoising noise level to get genuine transformer input & single_cond
    static = diffusion.diffusion_static(
        model.diffusion_scope, batch, embeddings, cache_pair_logits=False, keep_pair_cond=False,
        band_rows=128, attention_backend="triton" if dev.type == "cuda" else "torch",
    )
    sigma = diffusion.noise_levels(200, device=dev)[min(sample_step, 199)]
    g = torch.Generator(device=dev).manual_seed(seed)
    noisy_pos = torch.randn(batch["pred_dense_atom_mask"].shape + (3,), generator=g, device=dev, dtype=torch.float32) * sigma
    trace: dict = {}
    diffusion.diffusion_head(
        model.diffusion_scope, noisy_pos, sigma, batch, embeddings, static=static, trace=trace,
        attention_backend="triton" if dev.type == "cuda" else "torch",
    )
    del static, noisy_pos

    act = trace["transformer_input"].clone()
    single_cond = trace["single_cond"]
    del trace
    seq_mask = batch["seq_mask"]
    valid_idx = torch.nonzero(seq_mask.to(torch.bool), as_tuple=False).squeeze(-1)
    n_v = int(valid_idx.numel())
    attn_mask = (1e9 * (seq_mask.to(torch.float32) - 1.0))[None, None, :]
    pair_valid = seq_mask.to(torch.bool)[:, None] & seq_mask.to(torch.bool)[None, :]
    idx_v = torch.arange(n_v, device=dev)
    diag32 = (idx_v[:, None] - idx_v[None, :]).abs() <= 32

    t_name = transformer.scope.rsplit("/", 1)[-1]
    sb_summaries = []
    anti_errors: dict[str, list[float]] = {
        "drop_0bit": [], "drop_far32": [], "int4_1x32": [], "int5_1x32": [], "int6_1x32": [],
    }

    for sb in range(diffusion.NUM_BLOCKS // diffusion.SUPER_BLOCK_SIZE):
        logits_sb = diffusion.super_block_logits(transformer, pair_act, sb)  # [4, 16, N, N]
        sym_s = symmetry_stats_2d(logits_sb.reshape(-1, logits_sb.shape[-2], logits_sb.shape[-1]),
                                  valid_idx, channels_last=False, chunk_ch=16, device=dev)
        sb_summaries.append({"super_block": sb, **sym_s})

        # Evaluate block 0 of each super-block against L_anti compression on real denoiser Q,K,V
        blk_logits = logits_sb[0].float()
        layer_p = transformer.child("__layer_stack_with_per_layer/__layer_stack_with_per_layer", layer=(sb, 0))
        xn = adaptive_layernorm(layer_p, act, single_cond, name=t_name)
        num_head = blk_logits.shape[0]
        kdim = xn.shape[-1] // num_head
        q = linear(xn, layer_p.get(f"{t_name}q_projection", "weights"),
                   layer_p.get(f"{t_name}q_projection", "bias")).float()
        k = linear(xn, layer_p.get(f"{t_name}k_projection", "weights")).float()
        v = linear(xn, layer_p.get(f"{t_name}v_projection", "weights")).float()
        qk_logits = torch.einsum("qhc,khc->hqk", q * (kdim ** -0.5), k) + attn_mask
        ref_attn = torch.einsum("hqk,khc->qhc", torch.softmax(qk_logits + blk_logits, dim=-1), v)
        ref_n = float(ref_attn[valid_idx].pow(2).sum().sqrt().clamp_min(1e-12).item())

        lv = blk_logits[:, valid_idx][:, :, valid_idx]
        l_sym_v = 0.5 * (lv + lv.transpose(-1, -2))
        l_anti_v = 0.5 * (lv - lv.transpose(-1, -2))
        l_sym = torch.zeros_like(blk_logits)
        l_sym[:, valid_idx[:, None], valid_idx[None, :]] = l_sym_v
        l_near = torch.zeros_like(blk_logits)
        l_near[:, valid_idx[:, None], valid_idx[None, :]] = torch.where(diag32[None], l_anti_v, torch.zeros_like(l_anti_v))
        l_anti = torch.zeros_like(blk_logits)
        l_anti[:, valid_idx[:, None], valid_idx[None, :]] = l_anti_v

        for akind, a_mod in (
            ("drop_0bit", torch.zeros_like(l_anti)),
            ("drop_far32", l_near),
            ("int4_1x32", quant_mx_custom(l_anti, "int4_1x32", 32, pair_valid)),
            ("int5_1x32", quant_mx_custom(l_anti, "int5_1x32", 32, pair_valid)),
            ("int6_1x32", quant_mx_custom(l_anti, "int6_1x32", 32, pair_valid)),
        ):
            got = torch.einsum("hqk,khc->qhc", torch.softmax(qk_logits + l_sym + a_mod, dim=-1), v)
            rel = float((got[valid_idx] - ref_attn[valid_idx]).pow(2).sum().sqrt().item()) / ref_n
            anti_errors[akind].append(round(rel, 6))

        attn_be = "triton" if dev.type == "cuda" else None
        for b_idx in range(diffusion.SUPER_BLOCK_SIZE):
            lp_b = transformer.child("__layer_stack_with_per_layer/__layer_stack_with_per_layer", layer=(sb, b_idx))
            act = act + self_attention(
                lp_b, act, seq_mask.to(torch.float32), logits_sb[b_idx],
                num_head=num_head, single_cond=single_cond, name=t_name, attention_backend=attn_be,
            )
            act = act + transition_block(lp_b, act, 2, single_cond, name=t_name)
        del logits_sb, blk_logits, qk_logits, ref_attn, l_sym, l_anti, l_near

    del pair_act, act, single_cond
    return {
        "super_blocks": sb_summaries,
        "mean_sym_share": round(sum(x["sym_energy_share"] for x in sb_summaries) / max(len(sb_summaries), 1), 5),
        "mean_far32_sym_share": round(sum(x["far32_sym_share"] for x in sb_summaries) / max(len(sb_summaries), 1), 5),
        "anti_attn_rel_err_by_sb": anti_errors,
        "anti_attn_rel_err_mean": {k: round(sum(v) / max(len(v), 1), 6) for k, v in anti_errors.items()},
    }


# ------------------------------------------------------------------ Core Target Runner (Controls + H5-A + H5-B)


@torch.no_grad()
def run_contraction_xray_target(
    name: str,
    batch_path: Path,
    params,
    device: torch.device,
    *,
    num_recycles: int = 10,
    seed: int = 1,
    sample_rows: int = 32,
    run_all_h5b: bool = True,
) -> dict:
    """Run clean BF16 control + H4 depth/diffusion X-Ray + H5-A boundary kicks + H5-B per-block polish."""
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    precision = torch.get_float32_matmul_precision()
    tf32, cudnn_tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    try:
        batch, info = load_complex(batch_path, device)
        n_res = int(batch["seq_mask"].shape[0])
        seq_mask = batch["seq_mask"].to(torch.bool)
        valid_idx = torch.nonzero(seq_mask, as_tuple=False).squeeze(-1)
        n_v = int(valid_idx.numel())
        step_s = max(1, n_v // sample_rows)
        sample_idx = valid_idx[::step_s][:sample_rows]
        pair_valid_2d = seq_mask[:, None] & seq_mask[None, :]

        cfg = OfficialAF3Config()
        fast_pol = FastPolicy()
        model = Model(params, cfg, PrecisionPolicy("official"), fast_policy=fast_pol)
        base_ops = model.trunk_ops
        target_feat = model.create_target_feat(batch)
        gen = torch.Generator(device=device).manual_seed(seed)
        permutations = msa_pass_permutations(batch["msa_mask"], num_recycles + 1, generator=gen)

        # 1. Clean Control + 48-Block Depth Profile (passes 0 & num_recycles)
        depth_traces: dict[int, list[dict]] = {}
        z_ctrl_cpu: list[torch.Tensor] = []
        s_ctrl_cpu: list[torch.Tensor] = []
        ctrl_pass_sym: list[dict] = []

        pass_state = {"idx": 0}

        def ctrl_pairformer_stack(p_params, pair, single, pair_mask, s_mask, *, scope=TRUNK_PAIRFORMER_SCOPE,
                                  num_layers=None):
            pidx = pass_state["idx"]
            blocks = [pairformer_block(ParamScope(p_params, scope, layer_idx), single=True)
                      for layer_idx in _layers(p_params, scope, num_layers)]
            pair_w = working_copy(pair, fast_pol.dtype, inplace=True)
            single_w = working_copy(single, fast_pol.single_track_dtype, inplace=False)
            prev_s = None
            collect_depth = pidx in (0, num_recycles)
            traces = []
            for l_idx, w_blk in enumerate(blocks):
                if collect_depth:
                    row, prev_s = _summarize_block_trace(l_idx, pair_w, prev_s, w_blk, sample_idx, valid_idx)
                    traces.append(row)
                pair_w, single_w = gpu._pairformer_iteration(
                    w_blk, pair_w, pair_mask, single_w, s_mask, fast_pol, AF3_TRUNK_CONVENTIONS
                )
            if collect_depth:
                depth_traces[pidx] = traces
            return pair_w, single_w

        ctrl_ops = dataclasses.replace(base_ops, pairformer_stack=ctrl_pairformer_stack)
        embeddings = {
            "pair": torch.zeros(n_res, n_res, cfg.pair_channel, dtype=target_feat.dtype, device=device),
            "single": torch.zeros(n_res, cfg.seq_channel, dtype=torch.float32, device=device),
            "target_feat": target_feat,
        }
        for pidx, perm in enumerate(permutations):
            pass_state["idx"] = pidx
            prev, embeddings = dict(embeddings), None
            embeddings = evoformer(
                model.evoformer_scope, batch, prev, target_feat, permutation=perm, num_msa=cfg.num_msa,
                max_relative_idx=cfg.max_relative_idx, max_relative_chain=cfg.max_relative_chain,
                ops=ctrl_ops, release_prev=True,
            )
            del prev
            embeddings["single"] = embeddings["single"].to(torch.float32)
            z_ctrl_cpu.append(embeddings["pair"].to(device="cpu", dtype=torch.bfloat16))
            s_ctrl_cpu.append(embeddings["single"].to(device="cpu", dtype=torch.float32))
            sym_p = symmetry_stats_2d(embeddings["pair"], valid_idx, channels_last=True, chunk_ch=32)
            ctrl_pass_sym.append({"pass": pidx, **sym_p})

        ctrl_dgram = model.distogram_head(batch, embeddings, return_distogram=True)
        ctrl_d_logits = ctrl_dgram["distogram"].detach()
        ctrl_contacts = ctrl_dgram["contact_probs"].detach()
        del ctrl_dgram

        diff_sym = analyze_diffusion_logits_symmetry(model, batch, embeddings)
        del embeddings

        # 2. H5-A: Exact Mid-Recycle Boundary Kick Contraction Rate (kick after pass k_kick)
        k_kick = min(5, max(0, num_recycles - 2))
        h5a_results: dict[str, dict] = {}
        kick_kinds = ("none", "mxfp8_1x32", "nvfp4_1x16", "gauss_20pct")
        for kname in kick_kinds:
            z_start = z_ctrl_cpu[k_kick].to(device=device, dtype=target_feat.dtype).clone()
            if kname in ("mxfp8_1x32", "nvfp4_1x16"):
                quantize_pair_chunked_(z_start, pair_valid_2d, kname)
            elif kname == "gauss_20pct":
                gk = torch.Generator(device=device).manual_seed(99)
                v_rms = float(z_start[valid_idx][:, valid_idx].float().pow(2).mean().sqrt().clamp_min(1e-6).item())
                noise = torch.randn(z_start.shape, generator=gk, device=device, dtype=torch.float32) * (0.20 * v_rms)
                z_start = torch.where(pair_valid_2d[:, :, None], z_start.float() + noise, z_start.float()).to(target_feat.dtype)
                del noise

            init_err = pair_error_vs_ref(z_start, z_ctrl_cpu[k_kick], valid_idx)
            traj = [{"pass": k_kick, "role": "kicked_boundary", **init_err, "rho": None}]
            emb_k = {
                "pair": z_start,
                "single": s_ctrl_cpu[k_kick].to(device=device, dtype=torch.float32),
                "target_feat": target_feat,
            }
            prev_e = init_err["rel_err"]
            for pidx in range(k_kick + 1, num_recycles + 1):
                prev, emb_k = dict(emb_k), None
                emb_k = evoformer(
                    model.evoformer_scope, batch, prev, target_feat, permutation=permutations[pidx],
                    num_msa=cfg.num_msa, max_relative_idx=cfg.max_relative_idx,
                    max_relative_chain=cfg.max_relative_chain, ops=base_ops, release_prev=True,
                )
                del prev
                emb_k["single"] = emb_k["single"].to(torch.float32)
                pe = pair_error_vs_ref(emb_k["pair"], z_ctrl_cpu[pidx], valid_idx)
                rho = contraction_ratio(pe["rel_err"], prev_e)
                traj.append({"pass": pidx, **pe, "rho": rho})
                prev_e = pe["rel_err"]

            dg = model.distogram_head(batch, emb_k, return_distogram=True)
            dmetrics = compute_distogram_contact_metrics(
                dg["distogram"], ctrl_d_logits, dg["contact_probs"], ctrl_contacts, seq_mask
            )
            del dg, emb_k
            h5a_results[f"kick_{kname}"] = {"k_kick": k_kick, "trajectory": traj, "distogram": dmetrics}
            print(f"[{name} H5-A kick_{kname}] p{k_kick}={init_err['rel_err']} -> p{num_recycles}={prev_e} "
                  f"kl={dmetrics.get('dgram_kl_mean')} r={dmetrics.get('contact_pearson_r')}", flush=True)

        # 3. H5-B: Per-Block Low-Precision Early Passes + Clean BF16 Polish
        polish_start = max(1, num_recycles - 1)  # default: passes 9, 10 in BF16 (2 polish passes out of 11)
        if run_all_h5b:
            h5b_arms = [
                ("mxfp8_polish2", "mxfp8_1x32", polish_start),
                ("mxfp6_e2m3_polish2", "mxfp6_e2m3_1x32", polish_start),
                ("nvfp4_polish2", "nvfp4_1x16", polish_start),
                ("mxint6_polish2", "mxint6_1x32", polish_start),
                ("int8_polish2", "int8_1x32", polish_start),
                ("mxfp8_nopolish", "mxfp8_1x32", num_recycles + 1),
                ("nvfp4_nopolish", "nvfp4_1x16", num_recycles + 1),
                ("mxint6_nopolish", "mxint6_1x32", num_recycles + 1),
            ]
        else:
            h5b_arms = [
                ("mxfp8_polish2", "mxfp8_1x32", polish_start),
                ("nvfp4_polish2", "nvfp4_1x16", polish_start),
                ("mxint6_polish2", "mxint6_1x32", polish_start),
                ("mxfp8_nopolish", "mxfp8_1x32", num_recycles + 1),
                ("nvfp4_nopolish", "nvfp4_1x16", num_recycles + 1),
            ]

        h5b_results: dict[str, dict] = {}
        for aname, fmt, p_start in h5b_arms:
            cur_pass = {"idx": 0}

            def q_pairformer_stack(p_params, pair, single, pair_mask, s_mask, *, scope=TRUNK_PAIRFORMER_SCOPE,
                                   num_layers=None, _fmt=fmt, _pstart=p_start):
                if cur_pass["idx"] >= _pstart:
                    return base_ops.pairformer_stack(p_params, pair, single, pair_mask, s_mask,
                                                     scope=scope, num_layers=num_layers)
                blocks = [pairformer_block(ParamScope(p_params, scope, layer_idx), single=True)
                          for layer_idx in _layers(p_params, scope, num_layers)]
                pair_w = working_copy(pair, fast_pol.dtype, inplace=True)
                single_w = working_copy(single, fast_pol.single_track_dtype, inplace=False)
                for w_blk in blocks:
                    quantize_pair_chunked_(pair_w, pair_valid_2d, _fmt)
                    pair_w, single_w = gpu._pairformer_iteration(
                        w_blk, pair_w, pair_mask, single_w, s_mask, fast_pol, AF3_TRUNK_CONVENTIONS
                    )
                return pair_w, single_w

            q_ops = dataclasses.replace(base_ops, pairformer_stack=q_pairformer_stack)
            emb_q = {
                "pair": torch.zeros(n_res, n_res, cfg.pair_channel, dtype=target_feat.dtype, device=device),
                "single": torch.zeros(n_res, cfg.seq_channel, dtype=torch.float32, device=device),
                "target_feat": target_feat,
            }
            traj = []
            prev_e = 0.0
            for pidx, perm in enumerate(permutations):
                cur_pass["idx"] = pidx
                prev, emb_q = dict(emb_q), None
                emb_q = evoformer(
                    model.evoformer_scope, batch, prev, target_feat, permutation=perm, num_msa=cfg.num_msa,
                    max_relative_idx=cfg.max_relative_idx, max_relative_chain=cfg.max_relative_chain,
                    ops=q_ops, release_prev=True,
                )
                del prev
                emb_q["single"] = emb_q["single"].to(torch.float32)
                pe = pair_error_vs_ref(emb_q["pair"], z_ctrl_cpu[pidx], valid_idx)
                rho = contraction_ratio(pe["rel_err"], prev_e) if pidx > 0 else None
                traj.append({"pass": pidx, "polished": pidx >= p_start, **pe, "rho": rho})
                prev_e = pe["rel_err"]

            dg = model.distogram_head(batch, emb_q, return_distogram=True)
            dmetrics = compute_distogram_contact_metrics(
                dg["distogram"], ctrl_d_logits, dg["contact_probs"], ctrl_contacts, seq_mask
            )
            del dg, emb_q
            pre_pol_err = traj[p_start - 1]["rel_err"] if p_start <= num_recycles else traj[-1]["rel_err"]
            end_err = traj[-1]["rel_err"]
            polish_gain = round(pre_pol_err / max(end_err, 1e-12), 2) if p_start <= num_recycles else 1.0
            h5b_results[aname] = {
                "fmt": fmt,
                "polish_start": p_start,
                "polish_err_reduction": polish_gain,
                "trajectory": traj,
                "distogram": dmetrics,
            }
            print(f"[{name} H5-B {aname}] pre_pol={pre_pol_err} -> end={end_err} (gain={polish_gain}x) | "
                  f"kl={dmetrics.get('dgram_kl_mean')} topL={dmetrics.get('top_L')}", flush=True)

        peak_alloc = round(torch.cuda.max_memory_allocated(device) / 2**30, 3) if device.type == "cuda" else None
        peak_res = round(torch.cuda.max_memory_reserved(device) / 2**30, 3) if device.type == "cuda" else None
        return {
            "target": name,
            "batch": str(batch_path),
            "tokens": n_v,
            "run_bucket": info["run_bucket"],
            "seed": seed,
            "num_recycles": num_recycles,
            "total_s": round(time.perf_counter() - t0, 2),
            "peak_allocated_gib": peak_alloc,
            "peak_reserved_gib": peak_res,
            "ctrl_pass_symmetry": ctrl_pass_sym,
            "depth_traces_blocks_0_47": depth_traces,
            "diffusion_logits_symmetry": diff_sym,
            "h5a_boundary_kicks": h5a_results,
            "h5b_block_polish": h5b_results,
        }
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
        torch.set_float32_matmul_precision(precision)


def run_dry_probe() -> dict:
    """Synthetic contracting fixed-point & distogram self-check on CPU (zero weights)."""
    g = torch.Generator().manual_seed(7)
    n_res, n_v, c, d_bins = 48, 40, 16, 64
    seq_mask = torch.arange(n_res) < n_v
    pair_valid = seq_mask[:, None] & seq_mask[None, :]
    idx = torch.arange(n_res)
    sym_base = torch.cos((idx[:, None] - idx[None, :]).float() * 0.25)[:, :, None].expand(n_res, n_res, c)
    z_star = sym_base + 0.05 * torch.randn((n_res, n_res, c), generator=g)

    # Contracting iteration F(z) = 0.65 z* + 0.35 z (contraction factor rho = 0.35)
    z_c = torch.zeros_like(z_star)
    z_q = torch.zeros_like(z_star)
    traj_c = []
    traj_q = []
    for p in range(6):
        z_c = 0.65 * z_star + 0.35 * z_c
        z_q = 0.65 * z_star + 0.35 * z_q
        if p < 4:
            quantize_pair_chunked_(z_q, pair_valid, "nvfp4_1x16", row_chunk=16)
        traj_c.append(z_c.clone())
        err = pair_error_vs_ref(z_q, z_c.cpu(), idx[:n_v])["rel_err"]
        rho = contraction_ratio(err, traj_q[-1]["rel_err"]) if traj_q else None
        traj_q.append({"pass": p, "polished": p >= 4, "rel_err": err, "rho": rho})

    w_head = torch.randn((c, d_bins), generator=g) * 0.2
    lg_c = (traj_c[-1] @ w_head) + (traj_c[-1] @ w_head).transpose(0, 1)
    lg_q = (z_q @ w_head) + (z_q @ w_head).transpose(0, 1)
    pc = torch.softmax(lg_c, dim=-1)[..., :19].sum(dim=-1)
    pq = torch.softmax(lg_q, dim=-1)[..., :19].sum(dim=-1)
    dm = compute_distogram_contact_metrics(lg_q, lg_c, pq, pc, seq_mask)
    return {"dry_contraction_trajectory": traj_q, "distogram_metrics": dm, "expected_rho": 0.35, "math_pi": round(math.pi, 4)}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--weights", type=Path,
                   default=Path(os.environ.get("STREAMFOLD_AF3_WEIGHTS",
                                               "/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst")))
    p.add_argument("--target", action="append", default=[],
                   help="NAME=PATH to featurized batch .pkl.zst (repeatable)")
    p.add_argument("--recycles", type=int, default=10)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--sample-rows", type=int, default=32)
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
        "gate": "gate44-probe2-contraction-symmetry",
        "level": "Level-2 discovery (48-block LightNobel check, H4 diffusion symmetry, H5 contraction)",
        "commit": sha,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "sf_card_bus": os.environ.get("SF_CARD_BUS", ""),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "targets": [],
    }
    if args.dry_run:
        t0 = time.perf_counter()
        report["dry_target"] = run_dry_probe()
        report["elapsed_s"] = round(time.perf_counter() - t0, 2)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[dry-run OK] elapsed={report['elapsed_s']}s -> {args.out}")
        return 0

    default_targets = [
        "7NU0=/mnt/fuse4_data/tae/run/accuracy_t3/features/7NU0/7nu0_seed-1_batch.pkl.zst",
        "L1=/mnt/fuse4_data/tae/run/accuracy_long_20260924/features/L1/7uxt-assembly1_seed-1_batch.pkl.zst",
    ]
    specs = args.target or default_targets
    if not args.weights.exists():
        print(f"FAIL: missing AF3 weights at {args.weights}", file=sys.stderr)
        return 2
    t_w = time.perf_counter()
    params = load_official_params(args.weights).to(device=device)
    print(f"loaded official AF3 weights in {time.perf_counter() - t_w:.2f}s", flush=True)

    for spec in specs:
        name, _, p_str = spec.partition("=")
        bpath = Path(p_str)
        if not name or not bpath.is_file():
            raise FileNotFoundError(f"invalid or missing target batch {spec!r}")
        res = run_contraction_xray_target(
            name, bpath, params, device,
            num_recycles=args.recycles, seed=args.seed, sample_rows=args.sample_rows,
            run_all_h5b=(name == "7NU0" or len(specs) == 1),
        )
        report["targets"].append(res)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
