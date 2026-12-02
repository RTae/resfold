"""Gate 58-C: AF3-Family Generality Probe on Released Boltz-2 (64-Block Pairformer + 24-Block Diffusion).

Verifies on ``fuse2`` RTX 5090 (``--cpus-per-task=16``) with zero edits to ``src/`` that the three empirical
workload laws generalize from AlphaFold 3 to released Boltz-2 (``protein.npz [N=40]``, ``complex.npz [N=253]``,
``smoke_n1024.npz [N=1,024]``):

  1. **256-block Pairformer drift (4 passes x 64 blocks):** Clean BF16 ``||dZ^(r)||/||Z^(r)||``, plus per-block
     drift ``||Z_q - Z_bf16|| / ||Z_bf16||`` under ``INT4 sub_no_ef``, ``MXFP8 sub_no_ef``, and
     ``MXFP8+INT4 sub_ef``, plus final distogram ``contact_mass`` Pearson r & MAE vs BF16.
  2. **24-block Diffusion ``token_bias`` sensitivity:** Real captured low-noise (``t_hat <= 2 A``) Boltz-2
     ``attention_pair_bias`` output MSE & peak logit MAE across ``MXFP4``, ``INT4``, ``u2_max``,
     ``u2_max+INT4 (3D r_cut=12 A)``, ``u2_max+INT4 (3D ∧ top-50% res)``, and matched-budget ``Random``,
     ``|L|``, and ``1D seq-diag`` baselines.
  3. **``O(1/N)`` 3D contact concentration:** 1-sample 200-step ``boltz2.diffusion.sample`` trajectory measuring
     active ``16x16`` 3D-contact tile fraction (``r_cut=12 A`` and ``16 A``, ``t_hat <= 16 A``) and power-law fit.
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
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

from benchmarks.accuracy import gate51_mx_decdec_diff_probe as g51  # noqa: E402
from benchmarks.accuracy import gate58_common as g58  # noqa: E402
from benchmarks.accuracy import gate58_trunk_probe as g58t  # noqa: E402
from benchmarks.accuracy.pair_outlier_precision_probe import _repo_clean_state  # noqa: E402
from benchmarks.accuracy.recycle_delta_probe import compute_pair_delta_metrics  # noqa: E402
from src.models.boltz2 import atom_attention as b2_atom  # noqa: E402
from src.models.boltz2 import diffusion as b2_diff  # noqa: E402
from src.models.boltz2 import embedders as b2_embedders  # noqa: E402
from src.models.boltz2 import model as b2_model  # noqa: E402
from src.models.boltz2 import trunk as b2_trunk  # noqa: E402
from src.models.boltz2.config import Boltz2Config  # noqa: E402
from src.models.boltz2.weights import load_params as load_boltz2_params  # noqa: E402
from src.runtime.memory import working_copy  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu  # noqa: E402

GIB = 1024**3
DRIFT_SAMPLE_ROWS = 32
DEFAULT_B2_TARGETS = "protein,complex,smoke_n1024"


def boltz2_token_centroids_3d(
    atom_coords: torch.Tensor,
    feats: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute masked per-token heavy-atom 3D centroids ``([N, 3], [N] bool)`` from Boltz-2 ``[M, A, 3]`` coords."""
    if atom_coords.ndim != 3:
        raise ValueError(f"expected [M, A, 3] atom_coords, got {tuple(atom_coords.shape)}")
    coords = atom_coords[0].float()  # [A, 3] (single sample M=1)
    a2t = feats["atom_to_token"][0].float().to(coords.device)  # [A, N]
    am = feats["atom_pad_mask"][0].float().to(coords.device)[:, None]  # [A, 1]
    masked_a2t = a2t * am
    counts = masked_a2t.sum(dim=0)  # [N]
    tok_pad = feats["token_pad_mask"][0].to(device=coords.device) > 0.5
    tok_valid = tok_pad & (counts > 0.0)
    centroids = (masked_a2t.transpose(0, 1) @ coords) / counts.clamp_min(1.0)[:, None]
    return centroids, tok_valid


def pick_boltz2_le2_step(num_steps: int = 200, cfg: Boltz2Config = Boltz2Config()) -> tuple[int, float]:
    """Return midpoint ``(step_idx, t_hat)`` inside Boltz-2's ``t_hat <= 2 A`` window."""
    sigmas = b2_diff.sample_schedule(num_steps, cfg)
    gammas = torch.where(sigmas > cfg.gamma_min, cfg.gamma_0, 0.0)
    le2_steps: list[tuple[int, float]] = []
    for step in range(num_steps):
        t_hat = float(sigmas[step].item()) * (1.0 + float(gammas[step + 1].item()))
        if t_hat <= 2.0:
            le2_steps.append((step, t_hat))
    if not le2_steps:
        last_step = num_steps - 1
        last_t = float(sigmas[last_step].item()) * (1.0 + float(gammas[last_step + 1].item()))
        return last_step, last_t
    return le2_steps[len(le2_steps) // 2]


@torch.no_grad()
def _run_boltz2_trunk_drift_arm(
    params,
    feats: dict[str, torch.Tensor],
    s_inputs: torch.Tensor,
    s_init: torch.Tensor,
    z_init: torch.Tensor,
    msa_list: list[torch.Tensor],
    cfg: Boltz2Config,
    pol: FastPolicy,
    *,
    arm_name: str,
    hi_fmt: str | None,
    lo_fmt: str | None,
    sample_row_idx: torch.Tensor,
    ref_block_rows: dict[tuple[int, int], torch.Tensor] | None,
    ref_pass_pairs: dict[int, torch.Tensor] | None,
    ref_contact: torch.Tensor | None,
) -> dict:
    """Run Boltz-2 4-pass x 64-block trunk under clean BF16 or split-mantissa quantization."""
    device = s_inputs.device
    mask = feats["token_pad_mask"].float()  # [1, N]
    pair_mask = mask[:, :, None] * mask[:, None, :]  # [1, N, N]
    valid_2d = pair_mask[0] > 0.5
    n_v = int((mask[0] > 0.5).sum().item())
    has_tpl = b2_embedders.has_template(feats)
    blocks = b2_trunk._blocks(params, b2_trunk.PAIRFORMER, cfg.pairformer_blocks, single=True)
    is_ref = hi_fmt is None
    s_idx_dev = sample_row_idx.to(device=device)

    s = torch.zeros_like(s_init)
    z = torch.zeros_like(z_init)
    prev_pair_cpu: torch.Tensor | None = None
    delta1: float | None = None

    block_rows_out: dict[tuple[int, int], torch.Tensor] = {}
    pass_pairs_out: dict[int, torch.Tensor] = {}
    block_drift_trace: list[dict] = []
    pass_trace: list[dict] = []
    block_rel_updates: dict[int, list[float]] = {}
    subop_quant_rels: dict[str, list[float]] = {s: [] for s in g58t.PAIR_SUBOP_NAMES}

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    for pidx, msa_idx in enumerate(msa_list):
        s, z = b2_embedders.recycle(params, s_init, z_init, s, z, band_rows=pol.band_rows)
        if has_tpl:
            z = z + b2_trunk.template_module(
                params, z, feats, pair_mask, num_blocks=cfg.template_blocks, policy=pol
            )
        z = z + b2_trunk.msa_module(
            params, z, s_inputs, feats, msa_idx, num_blocks=cfg.msa_blocks, policy=pol
        ).to(z)

        pair_w = working_copy(z[0].to(pol.dtype).contiguous(), pol.dtype, inplace=True)
        single_w = working_copy(s[0], pol.single_track_dtype, inplace=False)
        pm2 = pair_mask[0].float()
        sm1 = mask[0].float()
        del z, s

        z_lo: torch.Tensor | None = None
        if is_ref:
            z_cur = pair_w
        elif lo_fmt is not None:
            z_cur, z_lo, _, _ = g58t.split_mantissa_sub_ef_fixed_mask_z(
                pair_w, None, hi_fmt=hi_fmt, lo_fmt=lo_fmt, valid_2d=valid_2d, active_2d=None
            )
            del pair_w
        else:
            z_cur, _ = g58t.quant_sub_no_ef_z(pair_w, hi_fmt=hi_fmt, valid_2d=valid_2d)
            del pair_w

        def _after_subop(z_in: torch.Tensor, sname: str) -> torch.Tensor:
            nonlocal z_lo
            if is_ref:
                return z_in
            if lo_fmt is not None:
                z_n, z_l, hr, _ = g58t.split_mantissa_sub_ef_fixed_mask_z(
                    z_in, z_lo, hi_fmt=hi_fmt, lo_fmt=lo_fmt, valid_2d=valid_2d, active_2d=None
                )
                z_lo = z_l
                subop_quant_rels[sname].append(hr)
                return z_n
            z_n, hr = g58t.quant_sub_no_ef_z(z_in, hi_fmt=hi_fmt, valid_2d=valid_2d)
            subop_quant_rels[sname].append(hr)
            return z_n

        for blk_idx, w_blk in enumerate(blocks):
            pw = w_blk.pair
            z_in_sample = z_cur[s_idx_dev, :n_v].float() if is_ref else None
            sub_ops = (
                (
                    "trimul_out",
                    lambda x, _pw=pw: gpu.triangle_multiplication(
                        _pw.triangle_multiplication_outgoing,
                        x,
                        pm2,
                        outgoing=True,
                        policy=pol,
                        conventions=b2_trunk.BOLTZ2_TRUNK_CONVENTIONS,
                    ),
                ),
                (
                    "trimul_in",
                    lambda x, _pw=pw: gpu.triangle_multiplication(
                        _pw.triangle_multiplication_incoming,
                        x,
                        pm2,
                        outgoing=False,
                        policy=pol,
                        conventions=b2_trunk.BOLTZ2_TRUNK_CONVENTIONS,
                    ),
                ),
                (
                    "triattn_start",
                    lambda x, _pw=pw: gpu.triangle_attention(
                        _pw.triangle_attention_starting,
                        x,
                        pm2,
                        transpose=False,
                        policy=pol,
                        conventions=b2_trunk.BOLTZ2_TRUNK_CONVENTIONS,
                    ),
                ),
                (
                    "triattn_end",
                    lambda x, _pw=pw: gpu.triangle_attention(
                        _pw.triangle_attention_ending,
                        x,
                        pm2,
                        transpose=True,
                        policy=pol,
                        conventions=b2_trunk.BOLTZ2_TRUNK_CONVENTIONS,
                    ),
                ),
                (
                    "pair_transition",
                    lambda x, _pw=pw: gpu.transition(_pw.pair_transition, x, pol, b2_trunk.BOLTZ2_TRUNK_CONVENTIONS),
                ),
            )
            for sname, fn in sub_ops:
                fn(z_cur)
                z_cur = _after_subop(z_cur, sname)
            if z_in_sample is not None:
                z_out_sample = z_cur[s_idx_dev, :n_v].float()
                upd_rel = float(
                    (z_out_sample - z_in_sample).pow(2).sum().sqrt().item()
                    / z_out_sample.pow(2).sum().sqrt().clamp_min(1e-12).item()
                )
                block_rel_updates.setdefault(blk_idx, []).append(upd_rel)
                del z_in_sample, z_out_sample

            pair_logits = gpu._single_pair_logits(w_blk, z_cur, pol, b2_trunk.BOLTZ2_TRUNK_CONVENTIONS)
            gpu.single_attention(
                w_blk.single_attention, single_w, sm1, pair_logits, pol, b2_trunk.BOLTZ2_TRUNK_CONVENTIONS
            )
            del pair_logits
            gpu.transition(w_blk.single_transition, single_w, pol, b2_trunk.BOLTZ2_TRUNK_CONVENTIONS)

            if is_ref:
                if ref_block_rows is not None:
                    block_rows_out[(pidx, blk_idx)] = (
                        z_cur[s_idx_dev, :n_v].detach().to(device="cpu", dtype=torch.bfloat16)
                    )
            elif ref_block_rows is not None and (pidx, blk_idx) in ref_block_rows:
                ref_r = ref_block_rows[(pidx, blk_idx)].to(device=device, dtype=torch.float32)
                cur_r = (
                    z_cur[s_idx_dev, :n_v].float() + z_lo[s_idx_dev, :n_v].float()
                    if z_lo is not None
                    else z_cur[s_idx_dev, :n_v].float()
                )
                rel = float((cur_r - ref_r).pow(2).sum().sqrt().item() / ref_r.pow(2).sum().sqrt().clamp_min(1e-12).item())
                block_drift_trace.append(
                    {
                        "global_block": pidx * len(blocks) + blk_idx,
                        "pass": pidx,
                        "block": blk_idx,
                        "rel_l2_sampled": round(rel, 5),
                    }
                )
                del ref_r, cur_r

        if lo_fmt is not None and z_lo is not None:
            pair_out = (z_cur.float() + z_lo.float()).to(torch.float32)
            del z_cur, z_lo
        else:
            pair_out = z_cur.float()
            del z_cur, z_lo
        z = pair_out[None]
        s = single_w.float()[None]
        del single_w

        pair_v = pair_out[:n_v, :n_v]
        prow: dict[str, object] = {"pass": pidx}
        if prev_pair_cpu is not None:
            dm, _ = compute_pair_delta_metrics(prev_pair_cpu, pair_v, chunk_rows=256)
            dz = float(dm["global_pair_rel_delta"])
            if pidx == 1:
                delta1 = dz
            prow["global_pair_rel_delta"] = round(dz, 5)
            prow["rho"] = round(dz / max(delta1 or dz, 1e-8), 4) if delta1 else None
        prev_pair_cpu = pair_v.detach().to(device="cpu", dtype=torch.bfloat16)

        if is_ref:
            if ref_pass_pairs is not None:
                pass_pairs_out[pidx] = prev_pair_cpu
        elif ref_pass_pairs is not None and pidx in ref_pass_pairs:
            ref_cpu = ref_pass_pairs[pidx].to(device=device, dtype=torch.float32)
            rel_full = float((pair_v.float() - ref_cpu).pow(2).sum().sqrt().item() / ref_cpu.pow(2).sum().sqrt().clamp_min(1e-12).item())
            prow["exact_pass_drift_rel_l2"] = round(rel_full, 5)
            del ref_cpu
        pass_trace.append(prow)

    # Final Boltz-2 distogram contact_mass correlation vs clean BF16
    _, contact = b2_model._distogram(params, z[0], pol.band_rows, device, host=False)
    contact_v = contact[0, :n_v, :n_v].detach().cpu()
    if not is_ref and ref_contact is not None:
        pass_trace[-1]["final_distogram_contact_pearson_r"] = round(g58.pearson_corr(contact_v, ref_contact), 5)
        pass_trace[-1]["final_distogram_contact_mae"] = round(float((contact_v - ref_contact).abs().mean().item()), 5)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = round(time.perf_counter() - t0, 2)
    peak_alloc = round(torch.cuda.max_memory_allocated(device) / GIB, 3) if device.type == "cuda" else 0.0
    peak_res = round(torch.cuda.max_memory_reserved(device) / GIB, 3) if device.type == "cuda" else 0.0

    out: dict[str, object] = {
        "arm": arm_name,
        "wall_s": wall_s,
        "peak_allocated_gib": peak_alloc,
        "peak_reserved_gib": peak_res,
        "pass_trace": pass_trace,
        "block_drift_trace": block_drift_trace,
        "block_rel_update_mean": (
            [round(statistics.mean(block_rel_updates[b]), 5) for b in sorted(block_rel_updates)]
            if block_rel_updates
            else None
        ),
        "subop_quant_rel_l2_mean": (
            {s: round(statistics.mean(vals), 5) for s, vals in subop_quant_rels.items() if vals}
            if not is_ref
            else None
        ),
    }
    if is_ref:
        out["_s"] = s
        out["_z"] = z[0]
        out["_block_rows"] = block_rows_out
        out["_pass_pairs"] = pass_pairs_out
        out["_contact"] = contact_v
    else:
        del s, z, contact
    return out


@torch.no_grad()
def _eval_boltz2_diffusion_and_contacts(
    params,
    feats: dict[str, torch.Tensor],
    s_inputs: torch.Tensor,
    s_clean: torch.Tensor,
    z_clean: torch.Tensor,
    rel_pos,
    cfg: Boltz2Config,
    pol: FastPolicy,
    *,
    num_steps: int = 200,
    seed: int = 1,
) -> dict:
    """Run 1-sample 200-step Boltz-2 Diffusion for O(1/N) contacts + 24-block token_bias Level-2 MSE."""
    device = s_clean.device
    cond = b2_diff.diffusion_conditioning(
        params, s_clean, z_clean, rel_pos, feats, mode="store", backend=pol.backend, config=cfg, band_rows=pol.band_rows
    )
    tok_mask = feats["token_pad_mask"][0] > 0.5
    n = int(tok_mask.shape[0])
    valid_2d = tok_mask[:, None] & tok_mask[None, :]
    vt_grid = g51.valid_tile_grid(valid_2d, g58.DEFAULT_TILE_SIZE)
    n_valid_tiles = int(vt_grid.sum().item())

    cap_step, cap_t_hat_expected = pick_boltz2_le2_step(num_steps, cfg)
    orig_layer = b2_diff.diffusion_transformer_layer

    state: dict[str, object] = {
        "step_idx": 0,
        "capturing": False,
        "layer_idx": 0,
        "prev_centroids": None,
        "tok_valid": None,
        "cap_centroids": None,
        "cap_t_hat": None,
    }
    captured_layers: dict[int, dict] = {}
    r12_low_sigma: list[float] = []
    r16_low_sigma: list[float] = []
    by_window_r12: dict[str, list[float]] = {w[0]: [] for w in g58.T_HAT_WINDOWS}

    def _wrapped_layer(p, a, s, bias, mask, *, num_heads: int, to_keys=None, multiplicity: int = 1):
        if bool(state["capturing"]):
            lidx = int(state["layer_idx"])
            state["layer_idx"] = lidx + 1
            b_in = b2_atom.adaln(p.child("adaln"), a, s)
            captured_layers[lidx] = {
                "scope": p.child("pair_bias_attn"),
                "b_cpu": b_in.detach().cpu(),
                "mask_cpu": mask.detach().cpu(),
                "num_heads": int(num_heads),
            }
        return orig_layer(p, a, s, bias, mask, num_heads=num_heads, to_keys=to_keys, multiplicity=multiplicity)

    def _denoiser(noised, t_hat: float):
        sidx = int(state["step_idx"])
        state["step_idx"] = sidx + 1
        if state["prev_centroids"] is not None and state["tok_valid"] is not None:
            c = state["prev_centroids"]
            tv = state["tok_valid"]
        else:
            c, tv = boltz2_token_centroids_3d(noised, feats)
            state["tok_valid"] = tv
        t12 = g51.compute_3d_contact_tile_mask(c, tv, r_cut=12.0, tile_size=g58.DEFAULT_TILE_SIZE) & vt_grid
        f12 = float(t12.sum().item()) / max(1, n_valid_tiles)
        by_window_r12[g58.t_hat_window_name(t_hat)].append(f12)
        if t_hat <= 16.0:
            r12_low_sigma.append(f12)
            t16 = g51.compute_3d_contact_tile_mask(c, tv, r_cut=16.0, tile_size=g58.DEFAULT_TILE_SIZE) & vt_grid
            r16_low_sigma.append(float(t16.sum().item()) / max(1, n_valid_tiles))

        is_cap = sidx == cap_step
        state["capturing"] = is_cap
        state["layer_idx"] = 0
        if is_cap:
            state["cap_centroids"] = c.detach().clone()
            state["cap_t_hat"] = float(t_hat)
        denoised = b2_diff.denoise(params, noised, t_hat, s_inputs, s_clean, feats, cond, config=cfg)
        state["capturing"] = False
        c_den, tv_den = boltz2_token_centroids_3d(denoised, feats)
        state["prev_centroids"] = c_den.detach()
        state["tok_valid"] = tv_den
        return denoised

    t0 = time.perf_counter()
    g_diff = torch.Generator(device=device).manual_seed(seed + 5800)
    draws = b2_diff.SamplerDraws(generator=g_diff)
    b2_diff.diffusion_transformer_layer = _wrapped_layer
    try:
        b2_diff.sample(
            _denoiser,
            feats["atom_pad_mask"].float(),
            num_steps=num_steps,
            multiplicity=1,
            draws=draws,
            config=cfg,
        )
    finally:
        b2_diff.diffusion_transformer_layer = orig_layer
    sample_s = round(time.perf_counter() - t0, 2)

    if len(captured_layers) != cond.fold.num_layers:
        raise RuntimeError(
            f"Boltz-2 Diffusion capture mismatch: got {len(captured_layers)} layers, expected {cond.fold.num_layers}"
        )

    # Level-2 24-block token_bias sensitivity at captured low-noise step
    cap_c = state["cap_centroids"]
    cap_tv = state["tok_valid"]
    assert isinstance(cap_c, torch.Tensor) and isinstance(cap_tv, torch.Tensor)
    c3d_r12 = g51.compute_3d_contact_tile_mask(cap_c, cap_tv, r_cut=12.0, tile_size=g58.DEFAULT_TILE_SIZE) & vt_grid
    c3d_frac = float(c3d_r12.sum().item()) / max(1, n_valid_tiles)
    m2d_r12 = g51.expand_tile_mask(c3d_r12, n, valid_2d, g58.DEFAULT_TILE_SIZE)
    t_seq = g51.select_seq_diag_tiles(vt_grid, c3d_frac)
    m2d_seq = g51.expand_tile_mask(t_seq, n, valid_2d, g58.DEFAULT_TILE_SIZE)
    t_rand = g51.select_random_tiles(vt_grid, c3d_frac, seed=5800 + seed)
    m2d_rand = g51.expand_tile_mask(t_rand, n, valid_2d, g58.DEFAULT_TILE_SIZE)

    arm_names = (
        "int2_1x32",
        "mxfp4_1x32",
        "int4_1x32",
        "u2_max_1x32",
        "u2_max_int4_3d_r12",
        "u2_max_int4_3d_res50",
        "u2_max_int4_rand_matched",
        "u2_max_int4_mag_matched",
        "u2_max_int4_seq_matched",
    )
    arm_mse: dict[str, list[float]] = {k: [] for k in arm_names}
    arm_rel_mse: dict[str, list[float]] = {k: [] for k in arm_names}
    arm_peak_mae: dict[str, list[float]] = {k: [] for k in arm_names}
    arm_tile_frac: dict[str, list[float]] = {k: [] for k in arm_names}

    neg_inf = torch.tensor(-1e30, device=device, dtype=torch.float32)

    for layer_idx in range(cond.fold.num_layers):
        snap = captured_layers[layer_idx]
        b_in = snap["b_cpu"].to(device=device)
        m_in = snap["mask_cpu"].to(device=device)
        num_heads = int(snap["num_heads"])
        p_attn = snap["scope"]

        bias_raw = cond.layer_bias(layer_idx)  # [1, N, N, H]
        ref_hnn = bias_raw[0].permute(2, 0, 1).contiguous().to(torch.bfloat16)  # [H, N, N]
        ref_1nnh = ref_hnn.permute(1, 2, 0).unsqueeze(0).contiguous()
        out_ref = b2_atom.attention_pair_bias(p_attn, b_in, ref_1nnh, m_in, b_in, num_heads=num_heads, multiplicity=1)
        ref_sq = float(out_ref[0, tok_mask].float().pow(2).sum().item())
        ref_peak = torch.where(valid_2d[None], ref_hnn.float(), neg_inf).amax(dim=-1)[:, tok_mask]

        q_i2, _, _, _ = g58.quant_block_split_with_res_scales(ref_hnn, valid_2d, base_fmt="int2_1x32", res_fmt="none")
        q_mx4, _, _, _ = g58.quant_block_split_with_res_scales(ref_hnn, valid_2d, base_fmt="mxfp4_1x32", res_fmt="none")
        q_i4, _, _, _ = g58.quant_block_split_with_res_scales(ref_hnn, valid_2d, base_fmt="int4_1x32", res_fmt="none")
        q_u2, q_u2_rest, res_t, mag_t = g58.quant_block_split_with_res_scales(
            ref_hnn, valid_2d, base_fmt="u2_max_1x32", res_fmt="int4_1x32"
        )
        assert q_u2_rest is not None

        t_res50 = g58.select_3d_and_res_tiles(c3d_r12, res_t, keep_frac=0.50)
        m2d_res50 = g51.expand_tile_mask(t_res50, n, valid_2d, g58.DEFAULT_TILE_SIZE)
        t_mag = g51.select_topk_tiles(mag_t, vt_grid, c3d_frac)
        m2d_mag = g51.expand_tile_mask(t_mag, n, valid_2d, g58.DEFAULT_TILE_SIZE)

        cands: dict[str, tuple[torch.Tensor, float]] = {
            "int2_1x32": (q_i2, 0.0),
            "mxfp4_1x32": (q_mx4, 0.0),
            "int4_1x32": (q_i4, 0.0),
            "u2_max_1x32": (q_u2, 0.0),
            "u2_max_int4_3d_r12": (torch.where(m2d_r12[None], q_u2_rest, q_u2), c3d_frac),
            "u2_max_int4_3d_res50": (
                torch.where(m2d_res50[None], q_u2_rest, q_u2),
                float(t_res50.sum().item()) / max(1, n_valid_tiles),
            ),
            "u2_max_int4_rand_matched": (torch.where(m2d_rand[None], q_u2_rest, q_u2), c3d_frac),
            "u2_max_int4_mag_matched": (torch.where(m2d_mag[None], q_u2_rest, q_u2), c3d_frac),
            "u2_max_int4_seq_matched": (torch.where(m2d_seq[None], q_u2_rest, q_u2), c3d_frac),
        }

        for aname, (cand_hnn, tfrac) in cands.items():
            cand_1nnh = cand_hnn.permute(1, 2, 0).unsqueeze(0).contiguous()
            out_c = b2_atom.attention_pair_bias(p_attn, b_in, cand_1nnh, m_in, b_in, num_heads=num_heads, multiplicity=1)
            diff = out_c[0, tok_mask].float() - out_ref[0, tok_mask].float()
            mse = float(diff.pow(2).mean().item())
            rel_m = float(diff.pow(2).sum().item()) / max(ref_sq, 1e-30)
            cand_peak = torch.where(valid_2d[None], cand_hnn.float(), neg_inf).amax(dim=-1)[:, tok_mask]
            pk_mae = float((ref_peak - cand_peak).abs().mean().item())
            arm_mse[aname].append(mse)
            arm_rel_mse[aname].append(rel_m)
            arm_peak_mae[aname].append(pk_mae)
            arm_tile_frac[aname].append(tfrac)

    cond = None
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "sample_wall_s": sample_s,
        "capture_step": cap_step,
        "capture_t_hat": round(float(state["cap_t_hat"] or cap_t_hat_expected), 4),
        "n_valid_tiles": n_valid_tiles,
        "low_sigma_steps": len(r12_low_sigma),
        "r12_low_sigma_tile_frac_mean": round(statistics.mean(r12_low_sigma), 5) if r12_low_sigma else 0.0,
        "r16_low_sigma_tile_frac_mean": round(statistics.mean(r16_low_sigma), 5) if r16_low_sigma else 0.0,
        "r12_by_t_hat_window_mean": {
            k: round(statistics.mean(v), 5) if v else None for k, v in by_window_r12.items()
        },
        "capture_step_r12_tile_frac": round(c3d_frac, 5),
        "diffusion_token_bias_level2": {
            aname: {
                "mean_tile_frac": round(statistics.mean(arm_tile_frac[aname]), 5),
                "mean_attn_mse": round(statistics.mean(arm_mse[aname]), 8),
                "mean_attn_rel_mse": round(statistics.mean(arm_rel_mse[aname]), 8),
                "mean_peak_logit_mae": round(statistics.mean(arm_peak_mae[aname]), 5),
            }
            for aname in arm_names
        },
    }


def run_dry(args, commit: str) -> int:
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    cap_step, cap_t = pick_boltz2_le2_step(args.num_steps, Boltz2Config())
    g = torch.Generator().manual_seed(5803)
    # Synthetic Boltz-2 centroid test (N=32 tokens, A=64 atoms)
    a2t = torch.zeros((1, 64, 32))
    for i in range(64):
        a2t[0, i, i // 2] = 1.0
    feats = {
        "atom_to_token": a2t,
        "atom_pad_mask": torch.ones((1, 64)),
        "token_pad_mask": torch.ones((1, 32)),
    }
    coords = torch.randn((1, 64, 3), generator=g) * 10.0
    centroids, tv = boltz2_token_centroids_3d(coords, feats)
    fit = g58.fit_power_law([40, 253, 1024], [1.0, 0.55, 0.24])
    payload = {
        "gate": "gate58_c_boltz2",
        "mode": "dry-run",
        "commit": commit,
        "thread_audit": g58.thread_audit(),
        "dry": {
            "le2_capture_step": cap_step,
            "le2_capture_t_hat": round(cap_t, 4),
            "centroids_shape": list(centroids.shape),
            "valid_tokens": int(tv.sum().item()),
            "sample_power_law": fit,
        },
    }
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[Gate 58-C Boltz-2 dry-run] ok -> {args.out_json}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("run", "dry-run"), default="run")
    ap.add_argument("--data", type=Path, default=Path("/mnt/fuse4_data/tae"))
    ap.add_argument(
        "--boltz2-weights",
        type=Path,
        default=Path("/mnt/fuse4_data/tae/weights/bench_v2/boltz2/boltz2_conf.state_dict.pt"),
    )
    ap.add_argument("--targets", type=str, default=DEFAULT_B2_TARGETS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--num-steps", type=int, default=200)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--unclean", action="store_true")
    args = ap.parse_args(argv)

    commit, dirty = _repo_clean_state()
    if args.mode == "dry-run":
        return run_dry(args, commit)
    if dirty and not args.unclean:
        raise SystemExit(f"refusing dirty repo at {commit}; commit cleanly or pass --unclean")

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    target_list = [x.strip() for x in args.targets.replace(":", ",").split(",") if x.strip()]
    b2_dir = args.data / "streamfold-reference-boltz2/batch"

    payload: dict = {
        "gate": "gate58_c_boltz2",
        "mode": "run",
        "commit": commit,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "sf_card_bus": os.environ.get("SF_CARD_BUS"),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "allocator": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "thread_audit": g58.thread_audit(),
        "seed": args.seed,
        "num_steps": args.num_steps,
        "targets_requested": target_list,
        "targets": {},
    }

    t_load = time.perf_counter()
    params = load_boltz2_params(args.boltz2_weights).to(device)
    print(f"[Gate 58-C] loaded Boltz-2 weights in {time.perf_counter() - t_load:.2f}s", flush=True)
    cfg = Boltz2Config()
    pol = b2_model.Boltz2Precision("native", backend="triton" if device.type == "cuda" else "torch").policy()

    scaling_ns: list[int] = []
    scaling_r12: list[float] = []
    scaling_r16: list[float] = []

    for tname in target_list:
        bpath = b2_dir / f"{tname}.npz"
        if not bpath.is_file():
            raise FileNotFoundError(f"missing Boltz-2 batch: {bpath}")
        feats = load_boltz2_batch(bpath, device)
        s_inputs = b2_embedders.input_embedding(params, feats, cfg)
        init = b2_embedders.PairInit(params, s_inputs, feats)
        s_init = init.s_init
        z_init = init.whole(pol.band_rows)

        n_v = int((feats["token_pad_mask"][0] > 0.5).sum().item())
        step_s = max(1, n_v // DRIFT_SAMPLE_ROWS)
        s_idx = torch.arange(0, n_v, step_s, dtype=torch.long)[:DRIFT_SAMPLE_ROWS]
        g_msa = torch.Generator().manual_seed(args.seed)
        passes = cfg.recycling_steps + 1  # 4 passes
        msa_list = [b2_trunk.msa_subsample(feats["msa"].shape[1], g_msa, keep=1024) for _ in range(passes)]

        print(f"[Gate 58-C {tname} N={n_v}] running clean BF16 256-block Pairformer...", flush=True)
        clean_res = _run_boltz2_trunk_drift_arm(
            params,
            feats,
            s_inputs,
            s_init,
            z_init,
            msa_list,
            cfg,
            pol,
            arm_name="clean_bf16",
            hi_fmt=None,
            lo_fmt=None,
            sample_row_idx=s_idx,
            ref_block_rows={},
            ref_pass_pairs={},
            ref_contact=None,
        )
        s_clean = clean_res.pop("_s")
        z_clean = clean_res.pop("_z")
        ref_block_rows = clean_res.pop("_block_rows")
        ref_pass_pairs = clean_res.pop("_pass_pairs")
        ref_contact = clean_res.pop("_contact")

        drift_arms: dict[str, dict] = {}
        for dname, hfmt, lfmt in (
            ("int4_sub_no_ef", "int4_1x32", None),
            ("mxfp8_sub_no_ef", "mxfp8_e4m3_1x32", None),
            ("mxfp8_i4lo_sub_ef", "mxfp8_e4m3_1x32", "int4_1x32"),
        ):
            print(f"[Gate 58-C {tname}] tracing 256-block Pairformer drift: {dname}...", flush=True)
            dres = _run_boltz2_trunk_drift_arm(
                params,
                feats,
                s_inputs,
                s_init,
                z_init,
                msa_list,
                cfg,
                pol,
                arm_name=dname,
                hi_fmt=hfmt,
                lo_fmt=lfmt,
                sample_row_idx=s_idx,
                ref_block_rows=ref_block_rows,
                ref_pass_pairs=ref_pass_pairs,
                ref_contact=ref_contact,
            )
            drift_arms[dname] = dres
            last_p = dres["pass_trace"][-1]
            print(
                f"[Gate 58-C {tname} {dname:18s}] wall={dres['wall_s']}s "
                f"drift={last_p.get('exact_pass_drift_rel_l2')} "
                f"contact_r={last_p.get('final_distogram_contact_pearson_r')}",
                flush=True,
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()

        del ref_block_rows, ref_pass_pairs, ref_contact, s_init, z_init
        if device.type == "cuda":
            torch.cuda.empty_cache()

        print(f"[Gate 58-C {tname}] running 1-sample 200-step Diffusion + 24-block token_bias MSE...", flush=True)
        diff_res = _eval_boltz2_diffusion_and_contacts(
            params, feats, s_inputs, s_clean, z_clean, init.rel, cfg, pol, num_steps=args.num_steps, seed=args.seed
        )
        scaling_ns.append(n_v)
        scaling_r12.append(float(diff_res["r12_low_sigma_tile_frac_mean"]))
        scaling_r16.append(float(diff_res["r16_low_sigma_tile_frac_mean"]))

        payload["targets"][tname] = {
            "target": tname,
            "batch": str(bpath),
            "valid_tokens": n_v,
            "bucket": int(feats["token_pad_mask"].shape[1]),
            "clean_bf16_trunk": clean_res,
            "trunk_drift_arms": drift_arms,
            "diffusion": diff_res,
        }
        payload["scaling_o_inv_n"] = {
            "targets": list(payload["targets"].keys()),
            "valid_tokens": scaling_ns,
            "r12_tile_fracs": scaling_r12,
            "r16_tile_fracs": scaling_r16,
            "fit_r12": g58.fit_power_law(scaling_ns, scaling_r12),
            "fit_r16": g58.fit_power_law(scaling_ns, scaling_r16),
        }
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        tb = diff_res["diffusion_token_bias_level2"]
        print(
            f"[Gate 58-C {tname} Diff] r12_frac={diff_res['r12_low_sigma_tile_frac_mean']:.4f} | "
            f"MSE mx4={tb['mxfp4_1x32']['mean_attn_mse']:.6f} u2={tb['u2_max_1x32']['mean_attn_mse']:.6f} "
            f"u2+3d={tb['u2_max_int4_3d_r12']['mean_attn_mse']:.6f} rand={tb['u2_max_int4_rand_matched']['mean_attn_mse']:.6f}",
            flush=True,
        )
        del feats, s_inputs, init, s_clean, z_clean
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\n=== Gate 58-C Boltz-2 DONE: wrote {args.out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
