"""Gate 58 Diffusion Probe: Empirical Motivation Curves (58-A2) + Input-Adaptive 3D∧Residual Streaming (58-B3).

Runs on ``fuse2`` RTX 5090 (32 GB VRAM, mandatory ``--cpus-per-task=16``) with zero edits to ``src/``:
  - ``a2`` (Paper Sec. 2 Figs. 3a-c):
      1. 5-selector Level-2 attention output MSE & logit peak error sweep across all 24 blocks at refined
         16x16 tile fractions ``{0, 2, 5, 10, 15, 25, 50, 100}%`` (``random``, ``mag_abs_L``, ``seq_diag``,
         ``geom_3d``, ``geom_3d_x_res``) on real captured denoiser ``(Q, K, V, L, centroids_3d)`` snapshots.
      2. 5-window ``t_hat`` noise-SNR curve (``>32, 16-32, 8-16, 2-8, <=2 A``): Level-2 per-window x per-block
         attention MSE + 5 single-window Level-3 folds on ``L1`` (``u2_max``-only inside one window, BF16 outside).
      3. Matched-bit representation Pareto (``u2_max+INT4``, ``MXFP4+INT4``, ``INT4``, ``u2_max+BF16``).
  - ``b3`` (Paper Sec. 3 — Diffusion Adaptive ``3D ∧ res_scale`` + Per-Block Allocation):
      Paired Level-3 folds from cached clean BF16 trunk on ``7NU0`` + ``L1``:
      ``control_bf16``, ``l_u2max_all200_nores`` (positive-failure negative control),
      ``u2max_3d_r12_t16_base``, ``u2max_3d_res_keep50``, ``u2max_3d_res_keep35``,
      ``u2max_3d_res_keep25``, and ``u2max_3d_perblock_keep35``.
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
from benchmarks.accuracy import gate58_common as g58  # noqa: E402
from benchmarks.accuracy.gate45_level3_folds import (  # noqa: E402
    _read_accuracy_csv,
    _run_cmd,
    _score_geometry_rows,
)
from benchmarks.accuracy.pair_outlier_precision_probe import _repo_clean_state  # noqa: E402
from src.kernels.primitives import linear  # noqa: E402
from src.models.af3 import OfficialAF3Config, PrecisionPolicy, load_official_params  # noqa: E402
from src.models.af3 import diffusion as af3_diffusion  # noqa: E402
from src.models.af3.blocks import adaptive_layernorm  # noqa: E402
from src.models.af3.features import batch_from_arrays  # noqa: E402
from src.models.af3.model import Model  # noqa: E402
from src.ops import attention as attention_ops  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402

GIB = 1024**3
CURVE_FRACS: tuple[float, ...] = (0.0, 0.02, 0.05, 0.10, 0.15, 0.25, 0.50, 1.0)
PARETO_FRACS: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.25, 0.50, 1.0)
CURVE_SELECTORS: tuple[str, ...] = ("random", "mag_abs_L", "seq_diag", "geom_3d", "geom_3d_x_res")
DEFAULT_A2_TARGETS = "7NU0,R2,L1"
DEFAULT_B3_TARGETS = "7NU0,L1"


@dataclass(frozen=True)
class Gate58DiffArm:
    name: str
    kind: str  # "control" | "nores_all" | "single_window_nores" | "geom_3d" | "geom_3d_res" | "geom_3d_perblock"
    base_fmt: str = "u2_max_1x32"
    res_fmt: str = "int4_1x32"
    sigma_cut: float = 16.0
    r_cut: float = 12.0
    keep_frac: float = 1.0
    window_name: str | None = None
    tile_size: int = g58.DEFAULT_TILE_SIZE


WINDOW_ARMS: dict[str, Gate58DiffArm] = {
    f"win_{wname}_u2max": Gate58DiffArm(
        name=f"win_{wname}_u2max",
        kind="single_window_nores",
        base_fmt="u2_max_1x32",
        res_fmt="none",
        window_name=wname,
    )
    for wname, _, _ in g58.T_HAT_WINDOWS
}

B3_ARMS: dict[str, Gate58DiffArm] = {
    "control_bf16": Gate58DiffArm(name="control_bf16", kind="control", base_fmt="exact", res_fmt="none"),
    "l_u2max_all200_nores": Gate58DiffArm(
        name="l_u2max_all200_nores", kind="nores_all", base_fmt="u2_max_1x32", res_fmt="none"
    ),
    "u2max_3d_r12_t16_base": Gate58DiffArm(
        name="u2max_3d_r12_t16_base", kind="geom_3d", r_cut=12.0, keep_frac=1.0
    ),
    "u2max_3d_res_keep50": Gate58DiffArm(
        name="u2max_3d_res_keep50", kind="geom_3d_res", r_cut=12.0, keep_frac=0.50
    ),
    "u2max_3d_res_keep35": Gate58DiffArm(
        name="u2max_3d_res_keep35", kind="geom_3d_res", r_cut=12.0, keep_frac=0.35
    ),
    "u2max_3d_res_keep25": Gate58DiffArm(
        name="u2max_3d_res_keep25", kind="geom_3d_res", r_cut=12.0, keep_frac=0.25
    ),
    "u2max_3d_perblock_keep35": Gate58DiffArm(
        name="u2max_3d_perblock_keep35", kind="geom_3d_perblock", r_cut=12.0, keep_frac=0.35
    ),
}


def pick_representative_window_steps(num_steps: int = 200) -> dict[str, dict[str, float | int]]:
    """Pick the midpoint step index inside each of the 5 ``t_hat`` windows from AF3's exact noise schedule."""
    levels = af3_diffusion.noise_levels(num_steps)
    gamma_0 = 0.8
    gamma_min = 1.0
    by_win: dict[str, list[tuple[int, float]]] = {w[0]: [] for w in g58.T_HAT_WINDOWS}
    prev = float(levels[0].item())
    for step in range(num_steps):
        nxt = float(levels[step + 1].item())
        gamma = gamma_0 if nxt > gamma_min else 0.0
        t_hat = prev * (1.0 + gamma)
        by_win[g58.t_hat_window_name(t_hat)].append((step, t_hat))
        prev = nxt
    reps: dict[str, dict[str, float | int]] = {}
    for wname, pairs in by_win.items():
        if not pairs:
            continue
        mid = pairs[len(pairs) // 2]
        reps[wname] = {
            "step": int(mid[0]),
            "t_hat": round(float(mid[1]), 4),
            "n_steps_in_window": len(pairs),
            "step_start": int(pairs[0][0]),
            "step_end": int(pairs[-1][0]),
        }
    return reps


def _flatten_24_blocks(token_pair_logits: list[torch.Tensor]) -> list[torch.Tensor]:
    blocks: list[torch.Tensor] = []
    for sb in token_pair_logits:
        for i in range(sb.shape[0]):
            blocks.append(sb[i])
    return blocks


@torch.no_grad()
def build_quant_pack_cache(
    token_pair_logits: list[torch.Tensor],
    valid_2d: torch.Tensor,
    *,
    base_fmt: str,
    res_fmt: str,
    tile_size: int = g58.DEFAULT_TILE_SIZE,
) -> dict:
    """Pre-quantize all 24 Diffusion blocks and extract per-block ``res_tile_max`` & ``mag_tile_mean``."""
    v2 = valid_2d.to(device=token_pair_logits[0].device, dtype=torch.bool)
    raw_blocks = _flatten_24_blocks(token_pair_logits)
    base_blocks: list[torch.Tensor] = []
    restored_blocks: list[torch.Tensor] | None = [] if res_fmt != "none" else None
    res_tiles: list[torch.Tensor] = []
    mag_tiles: list[torch.Tensor] = []
    block_res_energy: list[float] = []

    ref_sq_sum = 0.0
    base_err_sq_sum = 0.0
    rest_err_sq_sum = 0.0

    for blk in raw_blocks:
        ref_bf16 = blk.to(torch.bfloat16)
        b_q, r_q, res_t, mag_t = g58.quant_block_split_with_res_scales(
            ref_bf16, v2, base_fmt=base_fmt, res_fmt=res_fmt, tile_size=tile_size
        )
        base_blocks.append(b_q)
        if restored_blocks is not None:
            assert r_q is not None
            restored_blocks.append(r_q)
        res_tiles.append(res_t)
        mag_tiles.append(mag_t)
        block_res_energy.append(float((res_t * res_t).mean().item()))

        ref_v = ref_bf16.float()[:, v2]
        diff_b = (b_q.float() - ref_bf16.float())[:, v2]
        ref_sq_sum += float((ref_v * ref_v).sum().item())
        base_err_sq_sum += float((diff_b * diff_b).sum().item())
        if r_q is not None:
            diff_r = (r_q.float() - ref_bf16.float())[:, v2]
            rest_err_sq_sum += float((diff_r * diff_r).sum().item())

    denom = math.sqrt(max(ref_sq_sum, 1e-30))
    return {
        "base_fmt": base_fmt,
        "res_fmt": res_fmt,
        "base_blocks": base_blocks,
        "restored_blocks": restored_blocks,
        "res_tiles": res_tiles,  # 24 x [NT, NT]
        "mag_tiles": mag_tiles,  # 24 x [NT, NT]
        "block_res_energy": block_res_energy,  # 24 floats (zero-cost online proxy!)
        "level2_base_rel_l2": round(math.sqrt(base_err_sq_sum) / denom, 5),
        "level2_restored_rel_l2": None if restored_blocks is None else round(math.sqrt(rest_err_sq_sum) / denom, 5),
    }


@torch.no_grad()
def capture_window_snapshots(
    model: Model,
    batch: dict,
    trunk_cache: dict,
    seq_mask: torch.Tensor,
    *,
    num_steps: int = 200,
) -> tuple[dict[str, dict], dict[str, dict[str, float | int]]]:
    """Run 1-sample clean BF16 Diffusion trajectory capturing real ``(act, single_cond, centroids)`` per window."""
    rep_steps = pick_representative_window_steps(num_steps)
    step_to_win = {int(v["step"]): k for k, v in rep_steps.items()}
    device = seq_mask.device

    orig_static = af3_diffusion.diffusion_static
    orig_head = af3_diffusion.diffusion_head
    orig_sa = af3_diffusion.self_attention

    state: dict[str, object] = {
        "step_idx": 0,
        "capture_win": None,
        "blk_idx": 0,
        "prev_centroids": None,
        "tok_valid": None,
    }
    snapshots: dict[str, dict] = {}

    def _wrapped_static(*args, **kwargs):
        return trunk_cache["static"]

    def _wrapped_head(p, positions_noisy, noise_level, b, emb, *args, **kwargs):
        sidx = int(state["step_idx"])
        state["step_idx"] = sidx + 1
        win = step_to_win.get(sidx)
        state["capture_win"] = win
        state["blk_idx"] = 0
        if win is not None:
            if state["prev_centroids"] is not None and state["tok_valid"] is not None:
                c = state["prev_centroids"]
                tv = state["tok_valid"]
            else:
                c, tv = g51.token_centroids_3d(positions_noisy, b["pred_dense_atom_mask"], seq_mask)
            snapshots[win] = {
                "step": sidx,
                "t_hat": float(noise_level.item()) if isinstance(noise_level, torch.Tensor) else float(noise_level),
                "centroids_cpu": c.detach().cpu(),
                "tok_valid_cpu": tv.detach().cpu(),
                "blocks": {},
            }
        denoised = orig_head(p, positions_noisy, noise_level, b, emb, *args, **kwargs)
        c_den, tv_den = g51.token_centroids_3d(denoised, b["pred_dense_atom_mask"], seq_mask)
        state["prev_centroids"] = c_den.detach()
        state["tok_valid"] = tv_den
        state["capture_win"] = None
        return denoised

    def _wrapped_sa(p, x, mask, pair_logits=None, *, num_head=16, key_dim=None, single_cond=None, name="", **kwargs):
        win = state["capture_win"]
        if win is not None and name == "transformer" and single_cond is not None:
            bidx = int(state["blk_idx"])
            state["blk_idx"] = bidx + 1
            snapshots[win]["blocks"][bidx] = {
                "scope": p,
                "act_cpu": x.detach().cpu(),
                "single_cond_cpu": single_cond.detach().cpu(),
                "num_head": int(num_head),
                "name": name,
            }
        return orig_sa(
            p, x, mask, pair_logits, num_head=num_head, key_dim=key_dim, single_cond=single_cond, name=name, **kwargs
        )

    g_cap = torch.Generator(device=device)
    g_cap.set_state(trunk_cache["rng_after_trunk"])
    af3_diffusion.diffusion_static = _wrapped_static
    af3_diffusion.diffusion_head = _wrapped_head
    af3_diffusion.self_attention = _wrapped_sa
    try:
        model.sample_diffusion(
            batch,
            dict(trunk_cache["embeddings"]),
            num_steps=num_steps,
            num_samples=1,
            generator=g_cap,
            gathers=trunk_cache["gathers"],
            cache_pair_logits=True,
            cache_pair_cond=True,
            cache_static=True,
        )
    finally:
        af3_diffusion.diffusion_static = orig_static
        af3_diffusion.diffusion_head = orig_head
        af3_diffusion.self_attention = orig_sa

    if len(snapshots) != len(rep_steps):
        raise RuntimeError(f"captured {len(snapshots)}/{len(rep_steps)} t_hat window snapshots")
    for wname, snap in snapshots.items():
        if len(snap["blocks"]) != 24:
            raise RuntimeError(f"window {wname!r} captured {len(snap['blocks'])}/24 Diffusion blocks")
    return snapshots, rep_steps


@torch.no_grad()
def _project_qkv_for_block(
    blk_snap: dict,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Recompute exact ``(q_scaled, k, v)`` of AF3 Diffusion ``self_attention`` (``src/models/af3/blocks.py:153-162``)."""
    p = blk_snap["scope"]
    name = blk_snap["name"]
    num_head = int(blk_snap["num_head"])
    act = blk_snap["act_cpu"].to(device=device)
    single_cond = blk_snap["single_cond_cpu"].to(device=device)
    x = adaptive_layernorm(p, act, single_cond, name=name)
    key_dim = x.shape[-1] // num_head
    q = linear(x, p.get(f"{name}q_projection", "weights"), p.get(f"{name}q_projection", "bias")).float()
    k = linear(x, p.get(f"{name}k_projection", "weights")).float()
    v = linear(x, p.get(f"{name}v_projection", "weights"))
    return q * (key_dim ** -0.5), k, v


@torch.no_grad()
def _eval_attn_and_peak_err(
    q_scaled: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_mask_f: torch.Tensor,
    ref_out: torch.Tensor,
    ref_out_sq: float,
    ref_bias_bf16: torch.Tensor,
    cand_bias_bf16: torch.Tensor,
    valid_seq: torch.Tensor,
    valid_2d: torch.Tensor,
    backend: str,
    *,
    return_per_head: bool = False,
) -> tuple[float, float, float] | tuple[float, float, float, list[float]]:
    """Return ``(attn_mse, attn_rel_mse, peak_logit_mae[, per_head_mse])`` over valid tokens/rows."""
    out_c = attention_ops.flash_self_attention(
        q_scaled, k, v, seq_mask_f, cand_bias_bf16, backend, mask_mode="additive"
    )
    diff = out_c[valid_seq].float() - ref_out[valid_seq].float()
    mse = float(diff.pow(2).mean().item())
    rel_mse = float(diff.pow(2).sum().item()) / max(ref_out_sq, 1e-30)

    # Rowwise peak logit error on valid key columns: max_k L_{h,i,k}
    neg_inf = torch.tensor(-1e30, device=ref_bias_bf16.device, dtype=torch.float32)
    ref_masked = torch.where(valid_2d[None], ref_bias_bf16.float(), neg_inf)
    cand_masked = torch.where(valid_2d[None], cand_bias_bf16.float(), neg_inf)
    peak_err = (ref_masked.amax(dim=-1)[:, valid_seq] - cand_masked.amax(dim=-1)[:, valid_seq]).abs().mean()
    if return_per_head:
        num_heads = int(ref_bias_bf16.shape[0])
        per_head = diff.view(diff.shape[0], num_heads, -1).pow(2).mean(dim=(0, 2)).tolist()
        return mse, rel_mse, float(peak_err.item()), [float(x) for x in per_head]
    return mse, rel_mse, float(peak_err.item())


@torch.no_grad()
def evaluate_a2_level2_curves(
    *,
    raw_blocks: list[torch.Tensor],
    snapshots: dict[str, dict],
    seq_mask: torch.Tensor,
    valid_2d: torch.Tensor,
    u2_int4_cache: dict,
    backend: str,
    seed: int = 5800,
) -> dict:
    """Compute all three Gate 58-A2 Level-2 curves streaming ONE block at a time to stay <17 GiB on RTX 5090.

    By looping outer over ``bidx in range(num_blocks)``, ``ref_bf16``, ``mxfp4+int4``, ``int4``, and
    ``(q_s, k, v, ref_out)`` only exist for a single ``[16, N, N]`` block at once (~0.6 GiB transient vs
    13.7 GiB if materialized across all 24 blocks simultaneously).
    """
    device = seq_mask.device
    n = seq_mask.shape[0]
    v2 = valid_2d.to(device=device, dtype=torch.bool)
    seq_mask_f = seq_mask.to(device=device, dtype=torch.float32)
    vt_grid = g51.valid_tile_grid(v2, g58.DEFAULT_TILE_SIZE)
    n_valid_tiles = int(vt_grid.sum().item())
    num_blocks = len(raw_blocks)

    active_windows = [w[0] for w in g58.T_HAT_WINDOWS if w[0] in snapshots]
    curve_windows = [w for w in ("le2", "2_8") if w in snapshots]

    # Precompute 3D distance grids once per curve window (tiny [NT, NT] tensors)
    win_geom: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
    for wname in curve_windows:
        snap = snapshots[wname]
        c = snap["centroids_cpu"].to(device=device)
        tv = snap["tok_valid_cpu"].to(device=device)
        d_min = g58.tile_min_3d_dist_grid(c, tv, tile_size=g58.DEFAULT_TILE_SIZE)
        c3d = (d_min < 12.0) & vt_grid
        win_geom[wname] = (d_min, c3d, float(c3d.sum().item()) / max(1, n_valid_tiles))

    # Accumulators indexed cleanly across all 24 blocks
    noise_fmts = ("int2_1x32", "u2_max_1x32", "mxfp4_1x32", "int4_1x32")
    noise_acc: dict[str, dict[str, dict[str, list[float]]]] = {
        w: {f: {"mse": [], "rel": [], "pk": []} for f in noise_fmts}
        for w in active_windows
    }
    sel_acc: dict[str, dict[str, dict[float, dict[str, list[float]]]]] = {
        w: {
            s: {fr: {"mse": [], "rel": [], "pk": [], "af": []} for fr in CURVE_FRACS}
            for s in CURVE_SELECTORS
        }
        for w in curve_windows
    }
    hard_acc: dict[str, dict[float, dict[str, list[float]]]] = {
        w: {kf: {"mse": [], "rel": [], "pk": [], "af": []} for kf in (1.0, 0.50, 0.35, 0.25)}
        for w in curve_windows
    }
    pareto_specs_meta = (
        ("int2_alone", "int2_1x32", "none", (0.0,)),
        ("u2_max_plus_int4", "u2_max_1x32", "int4_1x32", PARETO_FRACS),
        ("u2_max_plus_bf16", "u2_max_1x32", "bf16", PARETO_FRACS),
        ("mxfp4_plus_int4", "mxfp4_1x32", "int4_1x32", PARETO_FRACS),
        ("int4_alone", "int4_1x32", "none", (0.0,)),
    )
    pareto_acc: dict[str, dict[float, dict[str, list[float]]]] = {
        pname: {fr: {"mse": [], "rel": [], "pk": [], "af": []} for fr in fseq}
        for pname, _, _, fseq in pareto_specs_meta
    }
    le2_block_u2_mse: list[float] = [0.0] * num_blocks
    le2_head_u2_mse: list[list[float]] = [[] for _ in range(num_blocks)]
    head_u2_res_energy: list[list[float]] = [[] for _ in range(num_blocks)]

    # Stream one block at a time (keeps GPU transient <0.8 GiB!)
    for bidx in range(num_blocks):
        ref_b = raw_blocks[bidx].to(torch.bfloat16)
        u2_b = u2_int4_cache["base_blocks"][bidx]
        u2_rest = u2_int4_cache["restored_blocks"][bidx]
        u2_res_t = u2_int4_cache["res_tiles"][bidx]
        u2_mag_t = u2_int4_cache["mag_tiles"][bidx]
        # Per-head zero-cost residual energy proxy [H] on valid token pairs
        head_u2_res_energy[bidx] = [
            float(x) for x in (ref_b.float() - u2_b.float())[:, v2].pow(2).mean(dim=-1).tolist()
        ]

        i2_b, _, i2_res_t, _ = g58.quant_block_split_with_res_scales(
            ref_b, v2, base_fmt="int2_1x32", res_fmt="none"
        )
        mx4_b, mx4_rest, mx4_res_t, _ = g58.quant_block_split_with_res_scales(
            ref_b, v2, base_fmt="mxfp4_1x32", res_fmt="int4_1x32"
        )
        i4_b, _, i4_res_t, _ = g58.quant_block_split_with_res_scales(
            ref_b, v2, base_fmt="int4_1x32", res_fmt="none"
        )
        assert mx4_rest is not None

        for wname in active_windows:
            snap = snapshots[wname]
            q_s, k, v = _project_qkv_for_block(snap["blocks"][bidx], device)
            ref_out = attention_ops.flash_self_attention(q_s, k, v, seq_mask_f, ref_b, backend, mask_mode="additive")
            ref_sq = float(ref_out[seq_mask].float().pow(2).sum().item())

            # 1. Per-window noise-SNR for int2, u2_max, mxfp4, int4 (+ per-head MSE on le2 u2_max)
            for fname, b_cand in (
                ("int2_1x32", i2_b),
                ("u2_max_1x32", u2_b),
                ("mxfp4_1x32", mx4_b),
                ("int4_1x32", i4_b),
            ):
                want_heads = (wname == "le2") and (fname == "u2_max_1x32")
                res_eval = _eval_attn_and_peak_err(
                    q_s, k, v, seq_mask_f, ref_out, ref_sq, ref_b, b_cand, seq_mask, v2, backend,
                    return_per_head=want_heads,
                )
                if want_heads:
                    mse, rm, pk, ph_list = res_eval  # type: ignore[misc]
                    le2_head_u2_mse[bidx] = ph_list
                else:
                    mse, rm, pk = res_eval  # type: ignore[misc]
                noise_acc[wname][fname]["mse"].append(mse)
                noise_acc[wname][fname]["rel"].append(rm)
                noise_acc[wname][fname]["pk"].append(pk)
            if wname == "le2":
                le2_block_u2_mse[bidx] = noise_acc["le2"]["u2_max_1x32"]["mse"][-1]

            # 2. 5-selector curves + hard 3D(12 A) ∧ res operating points on le2 and 2_8
            if wname in win_geom:
                d_min, c3d_r12, _ = win_geom[wname]
                for sel in CURVE_SELECTORS:
                    for frac in CURVE_FRACS:
                        tmask = g58.select_diffusion_tiles_for_curve(
                            sel,
                            valid_tiles=vt_grid,
                            dist_tile_min=d_min,
                            res_tile_score=u2_res_t,
                            mag_tile_score=u2_mag_t,
                            target_frac=frac,
                            seed=seed + bidx * 17,
                        )
                        af = float((tmask & vt_grid).sum().item()) / max(1, n_valid_tiles)
                        m2d = g51.expand_tile_mask(tmask, n, v2, g58.DEFAULT_TILE_SIZE)
                        cand = torch.where(m2d[None], u2_rest, u2_b)
                        mse, rm, pk = _eval_attn_and_peak_err(
                            q_s, k, v, seq_mask_f, ref_out, ref_sq, ref_b, cand, seq_mask, v2, backend
                        )
                        rec_s = sel_acc[wname][sel][frac]
                        rec_s["af"].append(af)
                        rec_s["mse"].append(mse)
                        rec_s["rel"].append(rm)
                        rec_s["pk"].append(pk)

                for kf in (1.0, 0.50, 0.35, 0.25):
                    tmask = g58.select_3d_and_res_tiles(c3d_r12, u2_res_t, keep_frac=kf)
                    af = float((tmask & vt_grid).sum().item()) / max(1, n_valid_tiles)
                    m2d = g51.expand_tile_mask(tmask, n, v2, g58.DEFAULT_TILE_SIZE)
                    cand = torch.where(m2d[None], u2_rest, u2_b)
                    mse, rm, pk = _eval_attn_and_peak_err(
                        q_s, k, v, seq_mask_f, ref_out, ref_sq, ref_b, cand, seq_mask, v2, backend
                    )
                    rec_h = hard_acc[wname][kf]
                    rec_h["af"].append(af)
                    rec_h["mse"].append(mse)
                    rec_h["rel"].append(rm)
                    rec_h["pk"].append(pk)

            # 3. Matched-bit representation Pareto at le2 (geom_3d_x_res ordering)
            if wname == "le2":
                d_min, _, _ = win_geom["le2"]
                block_pareto_sources = (
                    ("int2_alone", i2_b, None, i2_res_t, (0.0,)),
                    ("u2_max_plus_int4", u2_b, u2_rest, u2_res_t, PARETO_FRACS),
                    ("u2_max_plus_bf16", u2_b, ref_b, u2_res_t, PARETO_FRACS),
                    ("mxfp4_plus_int4", mx4_b, mx4_rest, mx4_res_t, PARETO_FRACS),
                    ("int4_alone", i4_b, None, i4_res_t, (0.0,)),
                )
                for pname, b_t, r_t, rt_t, fseq in block_pareto_sources:
                    for frac in fseq:
                        if r_t is None or frac <= 0.0:
                            cand = b_t
                            af = 0.0
                        else:
                            tmask = g58.select_diffusion_tiles_for_curve(
                                "geom_3d_x_res",
                                valid_tiles=vt_grid,
                                dist_tile_min=d_min,
                                res_tile_score=rt_t,
                                mag_tile_score=u2_mag_t,
                                target_frac=frac,
                                seed=seed + bidx * 17,
                            )
                            af = float((tmask & vt_grid).sum().item()) / max(1, n_valid_tiles)
                            m2d = g51.expand_tile_mask(tmask, n, v2, g58.DEFAULT_TILE_SIZE)
                            cand = torch.where(m2d[None], r_t, b_t)
                        mse, rm, pk = _eval_attn_and_peak_err(
                            q_s, k, v, seq_mask_f, ref_out, ref_sq, ref_b, cand, seq_mask, v2, backend
                        )
                        rec_p = pareto_acc[pname][frac]
                        rec_p["af"].append(af)
                        rec_p["mse"].append(mse)
                        rec_p["rel"].append(rm)
                        rec_p["pk"].append(pk)

            del q_s, k, v, ref_out
        del ref_b, i2_b, i2_res_t, mx4_b, mx4_rest, mx4_res_t, i4_b, i4_res_t

    noise_snr: dict[str, dict] = {}
    for wname in active_windows:
        snap = snapshots[wname]
        noise_snr[wname] = {
            "step": snap["step"],
            "t_hat": round(float(snap["t_hat"]), 4),
            "formats": {
                fname: {
                    "mean_attn_mse": round(statistics.mean(noise_acc[wname][fname]["mse"]), 8),
                    "mean_attn_rel_mse": round(statistics.mean(noise_acc[wname][fname]["rel"]), 8),
                    "mean_peak_logit_mae": round(statistics.mean(noise_acc[wname][fname]["pk"]), 5),
                    "per_block_attn_mse": [round(x, 8) for x in noise_acc[wname][fname]["mse"]],
                }
                for fname in noise_fmts
            },
        }

    selector_curves: dict[str, dict] = {}
    for wname in curve_windows:
        snap = snapshots[wname]
        _, _, r12_frac = win_geom[wname]
        selector_curves[wname] = {
            "step": snap["step"],
            "t_hat": round(float(snap["t_hat"]), 4),
            "r12_3d_tile_frac": round(r12_frac, 5),
            "selectors": {
                sel: [
                    {
                        "target_frac": frac,
                        "actual_tile_frac": round(statistics.mean(sel_acc[wname][sel][frac]["af"]), 5),
                        "mean_attn_mse": round(statistics.mean(sel_acc[wname][sel][frac]["mse"]), 8),
                        "mean_attn_rel_mse": round(statistics.mean(sel_acc[wname][sel][frac]["rel"]), 8),
                        "mean_peak_logit_mae": round(statistics.mean(sel_acc[wname][sel][frac]["pk"]), 5),
                    }
                    for frac in CURVE_FRACS
                ]
                for sel in CURVE_SELECTORS
            },
            "hard_3d_r12_and_res": [
                {
                    "keep_frac_of_3d": kf,
                    "actual_tile_frac": round(statistics.mean(hard_acc[wname][kf]["af"]), 5),
                    "mean_attn_mse": round(statistics.mean(hard_acc[wname][kf]["mse"]), 8),
                    "mean_attn_rel_mse": round(statistics.mean(hard_acc[wname][kf]["rel"]), 8),
                    "mean_peak_logit_mae": round(statistics.mean(hard_acc[wname][kf]["pk"]), 5),
                }
                for kf in (1.0, 0.50, 0.35, 0.25)
            ],
        }

    pareto_out: dict[str, list[dict]] = {}
    if "le2" in win_geom:
        for pname, bfmt, rfmt, fseq in pareto_specs_meta:
            g_bits = g58.DIFF_BASE_BITS[bfmt]
            r_bits = g58.DIFF_RES_BITS[rfmt]
            pts: list[dict] = []
            for frac in fseq:
                rec_p = pareto_acc[pname][frac]
                af_m = statistics.mean(rec_p["af"])
                pcie_low = af_m * r_bits
                pcie_200 = pcie_low * (68.0 / 200.0)
                pts.append(
                    {
                        "target_frac": frac,
                        "actual_tile_frac": round(af_m, 5),
                        "gpu_bits_per_entry": g_bits,
                        "pcie_bits_low_sigma_step": round(pcie_low, 4),
                        "pcie_bits_avg_200steps": round(pcie_200, 4),
                        "eff_total_bits_low_sigma": round(g_bits + pcie_low, 4),
                        "mean_attn_mse": round(statistics.mean(rec_p["mse"]), 8),
                        "mean_attn_rel_mse": round(statistics.mean(rec_p["rel"]), 8),
                        "mean_peak_logit_mae": round(statistics.mean(rec_p["pk"]), 5),
                    }
                )
            pareto_out[pname] = pts

    # Correlation between true 24-block & 384-head attention MSE and zero-cost online residual-energy proxies
    t_mse = torch.tensor(le2_block_u2_mse, dtype=torch.float32)
    t_proxy = torch.tensor(u2_int4_cache["block_res_energy"], dtype=torch.float32)
    r_pearson = g58.pearson_corr(t_mse, t_proxy)
    rank_mse = t_mse.argsort().argsort().float()
    rank_proxy = t_proxy.argsort().argsort().float()
    r_spearman = g58.pearson_corr(rank_mse, rank_proxy)

    flat_head_mse = [x for row in le2_head_u2_mse for x in row]
    flat_head_res = [x for row in head_u2_res_energy for x in row]
    head_summary: dict[str, object] = {}
    if flat_head_mse and len(flat_head_mse) == len(flat_head_res):
        th_m = torch.tensor(flat_head_mse, dtype=torch.float32)
        th_r = torch.tensor(flat_head_res, dtype=torch.float32)
        h_pear = g58.pearson_corr(th_m, th_r)
        h_spear = g58.pearson_corr(th_m.argsort().argsort().float(), th_r.argsort().argsort().float())
        sorted_m = sorted(flat_head_mse, reverse=True)
        tot_m = max(sum(sorted_m), 1e-30)
        n_h = len(sorted_m)
        head_summary = {
            "num_slices": n_h,
            "top20pct_mse_share": round(sum(sorted_m[: max(1, int(round(0.20 * n_h)))]) / tot_m, 4),
            "top30pct_mse_share": round(sum(sorted_m[: max(1, int(round(0.30 * n_h)))]) / tot_m, 4),
            "max_over_median_mse": round(sorted_m[0] / max(statistics.median(sorted_m), 1e-12), 2),
            "pearson_r_proxy_vs_head_mse": round(h_pear, 4),
            "spearman_r_proxy_vs_head_mse": round(h_spear, 4),
            "le2_u2max_per_block_head_mse": [[round(x, 8) for x in row] for row in le2_head_u2_mse],
            "online_per_block_head_res_energy": [[round(x, 5) for x in row] for row in head_u2_res_energy],
        }

    return {
        "noise_snr_level2": noise_snr,
        "selector_curves": selector_curves,
        "representation_pareto_le2": pareto_out,
        "block_sensitivity_24": {
            "le2_u2max_attn_mse": [round(x, 8) for x in le2_block_u2_mse],
            "online_res_energy_proxy": [round(x, 5) for x in u2_int4_cache["block_res_energy"]],
            "pearson_r_proxy_vs_attn_mse": round(r_pearson, 4),
            "spearman_r_proxy_vs_attn_mse": round(r_spearman, 4),
        },
        "head_sensitivity_384": head_summary,
    }


# ------------------------------------------------------------------ Level-3 Cached-Trunk Diffusion Arm Runner


@contextlib.contextmanager
def patch_gate58_diffusion_arm(
    *,
    arm: Gate58DiffArm,
    cached_static: af3_diffusion.DiffusionStatic,
    u2_int4_cache: dict | None,
    valid_2d: torch.Tensor,
    seq_mask: torch.Tensor,
    num_samples: int,
    perblock_keep_fracs: list[float] | None,
    telemetry: dict,
):
    """Patch AF3 Diffusion for Gate 58-A2 single-window folds and Gate 58-B3 adaptive ``3D ∧ res_scale`` arms."""
    orig_static = af3_diffusion.diffusion_static
    orig_head = af3_diffusion.diffusion_head
    orig_dtrans = af3_diffusion.diffusion_transformer

    v2 = valid_2d.to(dtype=torch.bool)
    n = v2.shape[0]
    vt_grid = g51.valid_tile_grid(v2, arm.tile_size)
    n_valid_tiles = int(vt_grid.sum().item())

    state: dict[str, object] = {
        "call_idx": 0,
        "prev_centroids": {},
        "tok_valid": None,
        "step_mode": "exact",  # "exact" | "base_only" | "masked_3d"
        "contact_3d_tiles": None,
    }
    step_tile_fracs: list[float] = []
    low_sigma_tile_fracs: list[float] = []
    window_hits = 0
    low_sigma_calls = 0

    def _wrapped_static(*args, **kwargs):
        return cached_static

    def _wrapped_head(p, positions_noisy, noise_level, batch, embeddings, *args, **kwargs):
        nonlocal window_hits, low_sigma_calls
        sigma = float(noise_level.item()) if isinstance(noise_level, torch.Tensor) else float(noise_level)
        cidx = int(state["call_idx"])
        state["call_idx"] = cidx + 1
        slot = 0 if positions_noisy.ndim == 4 else (cidx % max(1, num_samples))
        prev_map: dict[int, torch.Tensor] = state["prev_centroids"]  # type: ignore[assignment]

        if arm.kind == "control":
            state["step_mode"] = "exact"
            step_tile_fracs.append(1.0)
        elif arm.kind == "nores_all":
            state["step_mode"] = "base_only"
            step_tile_fracs.append(0.0)
        elif arm.kind == "single_window_nores":
            assert arm.window_name is not None
            if g58.t_hat_in_window(sigma, arm.window_name):
                window_hits += 1
                state["step_mode"] = "base_only"
                step_tile_fracs.append(0.0)
            else:
                state["step_mode"] = "exact"
                step_tile_fracs.append(1.0)
        else:
            if sigma > arm.sigma_cut:
                state["step_mode"] = "base_only"
                state["contact_3d_tiles"] = None
                step_tile_fracs.append(0.0)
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
        if arm.kind in ("geom_3d", "geom_3d_res", "geom_3d_perblock"):
            c_den, tv_den = g51.token_centroids_3d(denoised, batch["pred_dense_atom_mask"], seq_mask)
            prev_map[slot] = c_den.detach()
            state["tok_valid"] = tv_den
        state["contact_3d_tiles"] = None
        return denoised

    def _wrapped_dtrans(p, act, mask, single_cond, pair_cond, **kwargs):
        mode = str(state["step_mode"])
        if mode == "exact":
            return orig_dtrans(p, act, mask, single_cond, pair_cond, **kwargs)
        assert u2_int4_cache is not None
        base_blocks: list[torch.Tensor] = u2_int4_cache["base_blocks"]
        restored_blocks: list[torch.Tensor] | None = u2_int4_cache["restored_blocks"]
        res_tiles: list[torch.Tensor] = u2_int4_cache["res_tiles"]
        num_head = int(kwargs.get("num_head", 16))
        c3d = state["contact_3d_tiles"]

        blk_fracs_this_call: list[float] = []
        # Precompute shared 2D mask if arm.kind == "geom_3d" (uniform across 24 blocks)
        shared_m2d = None
        shared_frac = 0.0
        if mode == "masked_3d" and arm.kind == "geom_3d":
            assert isinstance(c3d, torch.Tensor)
            shared_m2d = g51.expand_tile_mask(c3d, n, v2, arm.tile_size)
            shared_frac = float(c3d.sum().item()) / max(1, n_valid_tiles)

        def _iter_blocks():
            for blk_idx, b_base in enumerate(base_blocks):
                if mode == "base_only" or restored_blocks is None:
                    logits_blk = b_base
                    blk_fracs_this_call.append(0.0)
                elif arm.kind == "geom_3d":
                    assert shared_m2d is not None
                    logits_blk = torch.where(shared_m2d[None], restored_blocks[blk_idx], b_base)
                    blk_fracs_this_call.append(shared_frac)
                else:
                    assert isinstance(c3d, torch.Tensor)
                    kf = (
                        perblock_keep_fracs[blk_idx]
                        if (arm.kind == "geom_3d_perblock" and perblock_keep_fracs is not None)
                        else arm.keep_frac
                    )
                    tmask = g58.select_3d_and_res_tiles(c3d, res_tiles[blk_idx], keep_frac=kf)
                    blk_fracs_this_call.append(float((tmask & vt_grid).sum().item()) / max(1, n_valid_tiles))
                    m2d = g51.expand_tile_mask(tmask, n, v2, arm.tile_size)
                    logits_blk = torch.where(m2d[None], restored_blocks[blk_idx], b_base)
                yield blk_idx * num_head, (blk_idx + 1) * num_head, logits_blk

        new_kwargs = dict(kwargs)
        new_kwargs["pair_logits"] = None
        new_kwargs["pair_act"] = None
        new_kwargs["query_band_rows"] = None
        new_kwargs["pair_logit_blocks"] = _iter_blocks()
        out = orig_dtrans(p, act, mask, single_cond, pair_cond, **new_kwargs)
        if mode == "masked_3d" and blk_fracs_this_call:
            mean_f = statistics.mean(blk_fracs_this_call)
            low_sigma_tile_fracs.append(mean_f)
            step_tile_fracs.append(mean_f)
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

        g_bits = g58.DIFF_BASE_BITS[arm.base_fmt]
        r_bits = g58.DIFF_RES_BITS[arm.res_fmt]
        all_mean = statistics.mean(step_tile_fracs) if step_tile_fracs else 0.0
        low_mean = statistics.mean(low_sigma_tile_fracs) if low_sigma_tile_fracs else 0.0
        eff_pcie_pct = 100.0 if arm.kind == "control" else round(100.0 * all_mean * (r_bits / 16.0), 4)
        telemetry.update(
            {
                "kind": arm.kind,
                "base_fmt": arm.base_fmt,
                "res_fmt": arm.res_fmt,
                "r_cut": arm.r_cut,
                "keep_frac": arm.keep_frac,
                "window_name": arm.window_name,
                "window_hits": window_hits,
                "low_sigma_calls": low_sigma_calls,
                "n_valid_tiles": n_valid_tiles,
                "low_sigma_tile_frac_mean": round(low_mean, 5),
                "all_steps_tile_frac_mean": round(all_mean, 5),
                "gpu_base_bits_per_entry": g_bits,
                "host_res_bits_per_entry": r_bits,
                "eff_pcie_vs_bf16_pct": eff_pcie_pct,
                "perblock_keep_fracs": (
                    [round(x, 4) for x in perblock_keep_fracs]
                    if (arm.kind == "geom_3d_perblock" and perblock_keep_fracs is not None)
                    else None
                ),
            }
        )


def _fold_and_score_diff_arm(
    *,
    model: Model,
    batch: dict,
    trunk_cache: dict,
    u2_int4_cache: dict | None,
    valid_2d: torch.Tensor,
    seq_mask: torch.Tensor,
    bucket: int,
    run_bucket: int,
    draws: dict,
    features_sha256: str | None,
    arm: Gate58DiffArm,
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
    with patch_gate58_diffusion_arm(
        arm=arm,
        cached_static=trunk_cache["static"],
        u2_int4_cache=u2_int4_cache,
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
    matched = [ln for ln in targets_tsv.read_text(encoding="utf-8").splitlines() if ln.split() and ln.split()[0] == tid]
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


def run_dry(args, commit: str) -> int:
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    reps = pick_representative_window_steps(args.num_steps)
    g = torch.Generator().manual_seed(5802)
    raw = [torch.randn((4, 4, 64, 64), generator=g, dtype=torch.bfloat16) for _ in range(2)]
    v2 = (torch.arange(64) < 56)[:, None] & (torch.arange(64) < 56)[None, :]
    vt = g51.valid_tile_grid(v2, g58.DEFAULT_TILE_SIZE)
    pack = build_quant_pack_cache(raw, v2, base_fmt="u2_max_1x32", res_fmt="int4_1x32")
    centroids = torch.randn((64, 3), generator=g) * 15.0
    tok_valid = torch.arange(64) < 56
    d_tile = g58.tile_min_3d_dist_grid(centroids, tok_valid)
    c3d = (d_tile < 12.0) & vt
    sel_counts = {
        s: int(
            g58.select_diffusion_tiles_for_curve(
                s,
                valid_tiles=vt,
                dist_tile_min=d_tile,
                res_tile_score=pack["res_tiles"][0],
                mag_tile_score=pack["mag_tiles"][0],
                target_frac=0.25,
                seed=5802,
            )
            .sum()
            .item()
        )
        for s in CURVE_SELECTORS
    }
    pb_fracs = g58.compute_perblock_keep_fracs([float(i + 1) for i in range(24)], 0.35)
    payload = {
        "gate": f"gate58_{args.part}_diffusion",
        "mode": "dry-run",
        "commit": commit,
        "thread_audit": g58.thread_audit(),
        "dry": {
            "window_rep_steps": reps,
            "pack_base_rel_l2": pack["level2_base_rel_l2"],
            "pack_rest_rel_l2": pack["level2_restored_rel_l2"],
            "c3d_tiles": int(c3d.sum().item()),
            "selector_counts_at_25pct": sel_counts,
            "perblock_keep35_mean": round(statistics.mean(pb_fracs), 6),
        },
    }
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[Gate 58-{args.part} diffusion dry-run] ok -> {args.out_json}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--part", choices=("a2", "b3", "all"), default="all")
    ap.add_argument("--mode", choices=("run", "dry-run"), default="run")
    ap.add_argument("--data", type=Path, default=Path("/mnt/fuse4_data/tae"))
    ap.add_argument("--weights", type=Path, default=Path("/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst"))
    ap.add_argument("--monlib", type=Path, default=Path("/mnt/fuse4_data/tae/runs/output/bf16_pair_016_geometry/monomers"))
    ap.add_argument("--monlib-sha256", default="5d8548eb9ad8d57650044c1a2b907ba918d87b06b0b75fb9de37cd24bd4c8e9c")
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--a2-targets", type=str, default=DEFAULT_A2_TARGETS)
    ap.add_argument("--b3-targets", type=str, default=DEFAULT_B3_TARGETS)
    ap.add_argument("--b3-arms", type=str, default=":".join(B3_ARMS.keys()))
    ap.add_argument(
        "--perblock-weights",
        choices=("auto", "oracle_le2_attn_mse", "online_res_energy_proxy"),
        default="auto",
    )
    ap.add_argument("--skip-window-folds", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--num-recycles", type=int, default=10)
    ap.add_argument("--num-samples", type=int, default=5)
    ap.add_argument("--num-steps", type=int, default=200)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/gate58_diffusion"))
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--unclean", action="store_true")
    args = ap.parse_args(argv)

    commit, dirty = _repo_clean_state()
    if args.mode == "dry-run":
        return run_dry(args, commit)
    if dirty and not args.unclean:
        raise SystemExit(f"refusing dirty repo at {commit}; commit cleanly or pass --unclean")

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    a2_targets = [x.strip() for x in args.a2_targets.replace(":", ",").split(",") if x.strip()]
    b3_targets = [x.strip() for x in args.b3_targets.replace(":", ",").split(",") if x.strip()]
    b3_arms = [x.strip() for x in args.b3_arms.replace(":", ",").split(",") if x.strip()]
    for a in b3_arms:
        if a not in B3_ARMS:
            raise ValueError(f"unknown 58-B3 arm {a!r}; choices: {sorted(B3_ARMS)}")
    if args.perblock_weights == "oracle_le2_attn_mse" and args.part == "b3":
        raise ValueError("--perblock-weights=oracle_le2_attn_mse requires --part all (58-A2 must run)")

    all_targets: list[str] = []
    if args.part in ("a2", "all"):
        all_targets.extend(a2_targets)
    if args.part in ("b3", "all"):
        for t in b3_targets:
            if t not in all_targets:
                all_targets.append(t)

    payload: dict = {
        "gate": f"gate58_{args.part}_diffusion",
        "mode": "run",
        "commit": commit,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "sf_card_bus": os.environ.get("SF_CARD_BUS"),
        "gpu_name": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "allocator": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "thread_audit": g58.thread_audit(),
        "seed": args.seed,
        "num_recycles": args.num_recycles,
        "num_samples": args.num_samples,
        "num_steps": args.num_steps,
        "targets": {},
    }

    t_load = time.perf_counter()
    params = load_official_params(args.weights).to(device=device)
    print(f"[Gate 58-Diff] loaded AF3 weights in {time.perf_counter() - t_load:.2f}s", flush=True)
    fast_pol = FastPolicy(dtype=torch.bfloat16, backend="triton")
    model = Model(params, config=OfficialAF3Config(), policy=PrecisionPolicy("official"), fast_policy=fast_pol)
    monlib = args.monlib if args.monlib.is_dir() else None

    for tid in all_targets:
        spec = g58.GATE58_AF3_TARGETS[tid]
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
        print(f"[Gate 58-Diff {tid} N={n_v} bucket={bucket}] cached clean BF16 trunk in {trunk_s}s", flush=True)

        assert trunk_cache["static"].token_pair_logits is not None
        raw_blocks = _flatten_24_blocks(trunk_cache["static"].token_pair_logits)

        t_rec: dict[str, object] = {
            "target": tid,
            "batch": str(batch_path),
            "valid_tokens": n_v,
            "bucket": int(seq_mask.shape[0]),
            "cached_trunk_s": trunk_s,
            "u2max_int4_level2": None,
            "a2_curves": None,
            "a2_single_window_folds": {},
            "b3_arms": {},
            "b3_deltas_vs_control": {},
        }
        payload["targets"][tid] = t_rec

        run_a2 = (args.part in ("a2", "all")) and (tid in a2_targets)
        run_win_folds = (args.part in ("a2", "all")) and (tid == "L1") and (not args.skip_window_folds)
        run_b3 = (args.part in ("b3", "all")) and (tid in b3_targets)

        # ---- Run control_bf16 BEFORE allocating u2_int4_cache so its GPU peak memory is uninflated! ----
        if run_win_folds or run_b3:
            ctrl_rec = _fold_and_score_diff_arm(
                model=model,
                batch=batch,
                trunk_cache=trunk_cache,
                u2_int4_cache=None,
                valid_2d=valid_2d,
                seq_mask=seq_mask,
                bucket=bucket,
                run_bucket=run_b,
                draws=draws,
                features_sha256=raw_payload.get("features_sha256"),
                arm=B3_ARMS["control_bf16"],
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
            if tid == "L1" and monlib is not None and not ctrl_rec.get("geometry"):
                raise RuntimeError(
                    f"STOP RULE #3: CCP4 geometry scoring failed on L1 control_bf16: {ctrl_rec.get('geometry_error')}"
                )
            t_rec["b3_arms"]["control_bf16"] = ctrl_rec  # type: ignore[index]
            print(
                f"[Gate 58-Diff {tid} control_bf16                ] wall={ctrl_rec['wall_s']}s "
                f"peak={ctrl_rec['peak_allocated_gib']:.2f}/{ctrl_rec['peak_reserved_gib']:.2f}GiB "
                f"topTM={ctrl_rec['top_tm_score']:.4f} mTM={ctrl_rec['mean_tm_score']:.4f} "
                f"mLDDT={ctrl_rec['mean_lddt']:.4f} conf={ctrl_rec['top_ranking_score']:.4f}",
                flush=True,
            )
            args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        u2_int4_cache = build_quant_pack_cache(
            trunk_cache["static"].token_pair_logits, valid_2d, base_fmt="u2_max_1x32", res_fmt="int4_1x32"
        )
        t_rec["u2max_int4_level2"] = {
            "base_rel_l2": u2_int4_cache["level2_base_rel_l2"],
            "restored_rel_l2": u2_int4_cache["level2_restored_rel_l2"],
        }
        block_weights: list[float] = list(u2_int4_cache["block_res_energy"])
        weights_source = "online_res_energy_proxy"

        # ---- 58-A2: Block-streamed Level-2 curves (all a2_targets; <17 GiB peak on RTX 5090) ----
        if run_a2:
            print(f"[Gate 58-A2 {tid}] capturing 5 t_hat window snapshots + block-streamed Level-2 curves...", flush=True)
            t_a2 = time.perf_counter()
            snapshots, rep_steps = capture_window_snapshots(
                model, batch, trunk_cache, seq_mask, num_steps=args.num_steps
            )
            curves = evaluate_a2_level2_curves(
                raw_blocks=raw_blocks,
                snapshots=snapshots,
                seq_mask=seq_mask,
                valid_2d=valid_2d,
                u2_int4_cache=u2_int4_cache,
                backend=fast_pol.backend,
                seed=5800 + args.seed,
            )
            curves["window_rep_steps"] = rep_steps
            curves["wall_s"] = round(time.perf_counter() - t_a2, 2)
            t_rec["a2_curves"] = curves
            if args.perblock_weights in ("auto", "oracle_le2_attn_mse"):
                block_weights = list(curves["block_sensitivity_24"]["le2_u2max_attn_mse"])
                weights_source = "oracle_le2_attn_mse"
            del snapshots
            torch.cuda.empty_cache()
            print(
                f"[Gate 58-A2 {tid}] Level-2 curves done in {curves['wall_s']}s | "
                f"proxy_vs_mse r={curves['block_sensitivity_24']['pearson_r_proxy_vs_attn_mse']} "
                f"rho={curves['block_sensitivity_24']['spearman_r_proxy_vs_attn_mse']}",
                flush=True,
            )
            args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        if run_win_folds:
            for wname, warm in WINDOW_ARMS.items():
                wrec = _fold_and_score_diff_arm(
                    model=model,
                    batch=batch,
                    trunk_cache=trunk_cache,
                    u2_int4_cache=u2_int4_cache,
                    valid_2d=valid_2d,
                    seq_mask=seq_mask,
                    bucket=bucket,
                    run_bucket=run_b,
                    draws=draws,
                    features_sha256=raw_payload.get("features_sha256"),
                    arm=warm,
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
                if tid == "L1" and monlib is not None and not wrec.get("geometry"):
                    raise RuntimeError(
                        f"STOP RULE #3: CCP4 geometry scoring failed on L1 {wname}: {wrec.get('geometry_error')}"
                    )
                t_rec["a2_single_window_folds"][wname] = wrec  # type: ignore[index]
                gm = wrec.get("geometry") or {}
                print(
                    f"[Gate 58-A2 {tid} {wname:28s}] wall={wrec['wall_s']}s mTM={wrec['mean_tm_score']:.4f} "
                    f"mLDDT={wrec['mean_lddt']:.4f} conf={wrec['top_ranking_score']:.4f} "
                    f"hits={wrec['telemetry']['window_hits']} "
                    f"bond={gm.get('max_bond_outliers')} ang={gm.get('max_angle_outliers')}",
                    flush=True,
                )
                args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        if run_b3:
            pb_keep35 = g58.compute_perblock_keep_fracs(block_weights, 0.35, min_frac=0.05, max_frac=1.0)
            for aname in b3_arms:
                if aname == "control_bf16" and "control_bf16" in t_rec["b3_arms"]:  # type: ignore[operator]
                    continue
                arm = B3_ARMS[aname]
                rec = _fold_and_score_diff_arm(
                    model=model,
                    batch=batch,
                    trunk_cache=trunk_cache,
                    u2_int4_cache=None if arm.kind == "control" else u2_int4_cache,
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
                    rec["telemetry"]["perblock_weights_source"] = weights_source
                t_rec["b3_arms"][aname] = rec  # type: ignore[index]
                if "control_bf16" in t_rec["b3_arms"] and aname != "control_bf16":  # type: ignore[operator]
                    ctrl = t_rec["b3_arms"]["control_bf16"]  # type: ignore[index]
                    t_rec["b3_deltas_vs_control"][aname] = {  # type: ignore[index]
                        "d_top_tm": round(rec["top_tm_score"] - ctrl["top_tm_score"], 5),
                        "d_mean_tm": round(rec["mean_tm_score"] - ctrl["mean_tm_score"], 5),
                        "d_top_lddt": round(rec["top_lddt"] - ctrl["top_lddt"], 5),
                        "d_mean_lddt": round(rec["mean_lddt"] - ctrl["mean_lddt"], 5),
                        "d_top_rank_conf": round(rec["top_ranking_score"] - ctrl["top_ranking_score"], 5),
                    }

                gm = rec.get("geometry") or {}
                if tid == "L1" and monlib is not None and not gm:
                    raise RuntimeError(
                        f"STOP RULE #3: CCP4 geometry scoring failed on L1 {aname}: {rec.get('geometry_error')}"
                    )
                g_str = (
                    f" clashes={gm['mean_clashes']:.1f} bond={gm['max_bond_outliers']} ang={gm['max_angle_outliers']}"
                    if "mean_clashes" in gm
                    else ""
                )
                print(
                    f"[Gate 58-B3 {tid} {aname:28s}] wall={rec['wall_s']}s topTM={rec['top_tm_score']:.4f} "
                    f"mTM={rec['mean_tm_score']:.4f} mLDDT={rec['mean_lddt']:.4f} conf={rec['top_ranking_score']:.4f} "
                    f"pcie={rec['telemetry']['eff_pcie_vs_bf16_pct']:.3f}%{g_str}",
                    flush=True,
                )
                args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

                # Stop Rule #2: positive-failure negative control guard on L1 for 58-B3 (never silently skipped!)
                if tid == "L1" and aname == "l_u2max_all200_nores":
                    if not gm or int(gm.get("max_bond_outliers", 0)) == 0:
                        raise RuntimeError(
                            "STOP RULE #2: negative control l_u2max_all200_nores on L1 had 0 (or missing) bond "
                            "outliers — Diffusion quantization hook did not fire!"
                        )

        del u2_int4_cache, trunk_cache, raw_blocks, batch, padded_arrays, raw_payload
        torch.cuda.empty_cache()

    print(f"\n=== Gate 58-{args.part.upper()} Diffusion DONE: wrote {args.out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
