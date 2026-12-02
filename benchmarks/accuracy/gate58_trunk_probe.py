"""Gate 58 Trunk Probe: Empirical Motivation Curves (58-A1) + Input-Adaptive Temporal (58-B1) & Spatial (58-B2).

Supports three parts via ``--part`` with zero edits to ``src/``:
  - ``a1`` (Job 3, fuse3 PRO 6000):
      1. Clean BF16 11-pass Trunk ``||dZ^(r)||/||Z^(r)||``, scale-invariant ``rho(r) = dZ(r)/dZ(1)``,
         and AF3 distogram ``P(d_ij <= 12 A)`` convergence (Jaccard vs pass 10) across ``7NU0, R2, L1, 7suc, 9rvy``
         (plus optional ``9lay`` under a 45-min wall guard).
      2. Trunk-only 528-block compounding drift (``48 blocks x 11 passes``) under ``INT4 sub_no_ef``,
         ``MXFP8 sub_no_ef``, and ``MXFP8+INT4 sub_ef`` using identical pre-drawn MSA permutations.
      3. 1-sample 200-step Diffusion 3D-contact trajectory (``r_cut=12 A, t_hat<=16 A``) and ``O(1/N)`` fit.
  - ``b1`` (Job 4, fuse3 PRO 6000):
      Paired Level-3 folds on ``7NU0`` + ``L1`` testing Trunk Temporal SNR: ``control_bf16``,
      ``neg_mxfp8_all11_no_ef`` (positive-failure negative control), ``temp_ron4``, ``temp_ron7``,
      ``temp_ron9``, and causal scale-invariant ``temp_adaptive_delta`` (``rho(r) < 0.45``, floor ``r <= 7``).
  - ``b2`` (Job 5, fuse3 PRO 6000):
      Paired Level-3 folds on ``7NU0`` + ``L1`` testing per-recycle Trunk Spatial Distogram + Residual:
      ``control_bf16``, ``spatial_dgram12_union_res``, ``spatial_dgram12_only``,
      ``spatial_res_only_matched``, ``spatial_rand_matched`` (negative control), ``spatial_mag_matched``,
      plus conditional ``unified_trunk_temp_spatial`` when ``--b1-json`` passes ``r_on >= 4``.
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

    if not any(name in os.environ for name in VARIABLES):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

_BENCH_RUN_DIR = str(Path(__file__).resolve().parents[1] / "run")
if _BENCH_RUN_DIR not in sys.path:
    sys.path.insert(0, _BENCH_RUN_DIR)

from official_model import load_batch as load_af3_batch  # noqa: E402
from official_model import padded_batch  # noqa: E402

from benchmarks.accuracy import gate51_mx_decdec_diff_probe as g51  # noqa: E402
from benchmarks.accuracy import gate57_trunk_split_mantissa_probe as g57  # noqa: E402
from benchmarks.accuracy import gate58_common as g58  # noqa: E402
from benchmarks.accuracy.gate45_level3_folds import Gate45Arm, _fold_and_score_arm  # noqa: E402
from benchmarks.accuracy.pair_outlier_precision_probe import _repo_clean_state  # noqa: E402
from benchmarks.accuracy.recycle_delta_probe import compute_pair_delta_metrics  # noqa: E402
from src.models.af3 import OfficialAF3Config, PrecisionPolicy, load_official_params  # noqa: E402
from src.models.af3 import diffusion as af3_diffusion  # noqa: E402
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS, pairformer_block  # noqa: E402
from src.models.af3.features import batch_from_arrays  # noqa: E402
from src.models.af3.model import Model, msa_pass_permutations  # noqa: E402
from src.models.af3.trunk import TRUNK_PAIRFORMER_SCOPE, _layers  # noqa: E402
from src.models.af3.weights import ParamScope  # noqa: E402
from src.runtime.memory import working_copy  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu  # noqa: E402

GIB = 1024**3
PAIRSTREAM_BITS_PER_BLOCK = 144.0  # 5 H2D + 4 D2H of 16-bit BF16 Z (src/stacks/host.py:20)
DRIFT_SAMPLE_ROWS = 32
DEFAULT_A1_TARGETS = "7NU0,R2,L1,7suc,9rvy"
DEFAULT_A1_DRIFT_TARGETS = "7NU0,R2,L1"
DEFAULT_B_TARGETS = "7NU0,L1"


@dataclass(frozen=True)
class Gate58TrunkArm:
    name: str
    kind: str  # "control" | "temporal" | "spatial" | "unified"
    hi_fmt: str = "mxfp8_e4m3_1x32"
    lo_fmt: str = "int4_1x32"
    r_on: int | None = None  # fixed pass index where sub_ef turns on (11 = never / no_ef)
    adaptive_rho_thresh: float | None = None  # causal knee ratio rho(r) < thresh
    safety_floor_pass: int = 7
    spatial_selector: str | None = None  # None | "dgram12_union_res" | "dgram12_only" | "res_only" | "rand" | "mag"
    dgram_prob_thresh: float = 0.05
    min_budget_frac: float = 0.35
    extra_res_frac: float = 0.10
    max_budget_frac: float = 0.45
    match_arm: str | None = None
    tile_size: int = g58.DEFAULT_TILE_SIZE


B1_ARMS: dict[str, Gate58TrunkArm] = {
    "control_bf16": Gate58TrunkArm(name="control_bf16", kind="control", hi_fmt="exact", lo_fmt="none"),
    "neg_mxfp8_all11_no_ef": Gate58TrunkArm(
        name="neg_mxfp8_all11_no_ef", kind="temporal", r_on=11, lo_fmt="none"
    ),
    "temp_ron4": Gate58TrunkArm(name="temp_ron4", kind="temporal", r_on=4),
    "temp_ron7": Gate58TrunkArm(name="temp_ron7", kind="temporal", r_on=7),
    "temp_ron9": Gate58TrunkArm(name="temp_ron9", kind="temporal", r_on=9),
    "temp_adaptive_delta": Gate58TrunkArm(
        name="temp_adaptive_delta",
        kind="temporal",
        adaptive_rho_thresh=0.45,
        safety_floor_pass=7,
    ),
}

B2_ARMS: dict[str, Gate58TrunkArm] = {
    "control_bf16": Gate58TrunkArm(name="control_bf16", kind="control", hi_fmt="exact", lo_fmt="none"),
    "spatial_dgram12_union_res": Gate58TrunkArm(
        name="spatial_dgram12_union_res",
        kind="spatial",
        r_on=0,
        spatial_selector="dgram12_union_res",
    ),
    "spatial_dgram12_only": Gate58TrunkArm(
        name="spatial_dgram12_only",
        kind="spatial",
        r_on=0,
        spatial_selector="dgram12_only",
    ),
    "spatial_res_only_matched": Gate58TrunkArm(
        name="spatial_res_only_matched",
        kind="spatial",
        r_on=0,
        spatial_selector="res_only",
        match_arm="spatial_dgram12_union_res",
    ),
    "spatial_rand_matched": Gate58TrunkArm(
        name="spatial_rand_matched",
        kind="spatial",
        r_on=0,
        spatial_selector="rand",
        match_arm="spatial_dgram12_union_res",
    ),
    "spatial_mag_matched": Gate58TrunkArm(
        name="spatial_mag_matched",
        kind="spatial",
        r_on=0,
        spatial_selector="mag",
        match_arm="spatial_dgram12_union_res",
    ),
    "unified_trunk_temp_spatial": Gate58TrunkArm(
        name="unified_trunk_temp_spatial",
        kind="unified",
        adaptive_rho_thresh=0.45,
        safety_floor_pass=7,
        spatial_selector="dgram12_union_res",
    ),
}


@torch.no_grad()
def quant_sub_no_ef_z(
    z: torch.Tensor,
    *,
    hi_fmt: str,
    valid_2d: torch.Tensor,
    row_chunk: int = g58.Z_ROW_CHUNK,
) -> tuple[torch.Tensor, float]:
    """Pure GPU quantization of ``Z [N, N, C]`` after a sublayer (zero CPU residual / zero PCIe)."""
    n = z.shape[0]
    v2 = valid_2d.to(device=z.device, dtype=torch.bool)
    z_out = torch.empty_like(z)
    ref_sq = torch.zeros((), device=z.device, dtype=torch.float64)
    err_sq = torch.zeros((), device=z.device, dtype=torch.float64)

    for r0 in range(0, n, row_chunk):
        r1 = min(n, r0 + row_chunk)
        vc = v2[r0:r1, :, None]
        xf = z[r0:r1].float()
        qh = g57._quant_tensor(xf, hi_fmt, vc)
        z_out[r0:r1] = qh.to(z.dtype)
        xv = torch.where(vc, xf, torch.zeros_like(xf))
        ev = torch.where(vc, xf - qh, torch.zeros_like(xf))
        ref_sq += (xv * xv).sum(dtype=torch.float64)
        err_sq += (ev * ev).sum(dtype=torch.float64)

    denom = math.sqrt(max(float(ref_sq.item()), 1e-30))
    return z_out, math.sqrt(float(err_sq.item())) / denom


@torch.no_grad()
def split_mantissa_sub_ef_fixed_mask_z(
    z_hi: torch.Tensor,
    z_lo: torch.Tensor | None,
    *,
    hi_fmt: str,
    lo_fmt: str,
    valid_2d: torch.Tensor,
    active_2d: torch.Tensor | None = None,
    row_chunk: int = g58.Z_ROW_CHUNK,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Hardware-faithful ``Z_hi`` (GPU) + quantized ``Z_lo`` (CPU) with a per-recycle fixed active tile mask.

    When ``active_2d`` is provided:
      - Active valid entries run unbroken ``sub_ef`` (read ``z_lo``, add, re-quantize ``z_hi`` & ``z_lo``).
      - Inactive valid entries run pure ``hi_fmt`` only (no ``z_lo`` read or write, zero PCIe).
    When ``active_2d`` is None, all valid entries run dense ``sub_ef`` (matching Gate 57 ``z_mxfp8_i4lo_sub_ef``).
    """
    n = z_hi.shape[0]
    v2 = valid_2d.to(device=z_hi.device, dtype=torch.bool)
    act_v2 = v2 if active_2d is None else (active_2d.to(device=z_hi.device, dtype=torch.bool) & v2)
    z_next = torch.empty_like(z_hi)
    z_lo_next = torch.zeros_like(z_hi)

    master_sq = torch.zeros((), device=z_hi.device, dtype=torch.float64)
    hi_err_sq = torch.zeros((), device=z_hi.device, dtype=torch.float64)
    lo_err_sq = torch.zeros((), device=z_hi.device, dtype=torch.float64)

    for r0 in range(0, n, row_chunk):
        r1 = min(n, r0 + row_chunk)
        vc = v2[r0:r1, :, None]
        sc_2d = act_v2[r0:r1]
        sc = sc_2d[:, :, None]
        hi_c = z_hi[r0:r1].float()
        if z_lo is None:
            master_c = hi_c
        elif active_2d is None:
            master_c = hi_c + z_lo[r0:r1].float()
        else:
            master_c = torch.where(sc, hi_c + z_lo[r0:r1].float(), hi_c)

        qh = g57._quant_tensor(master_c, hi_fmt, vc)
        z_next[r0:r1] = qh.to(z_hi.dtype)

        eh = torch.where(vc, master_c - qh, torch.zeros_like(master_c))
        if active_2d is None:
            rem_c = torch.where(sc, master_c - qh, torch.zeros_like(master_c))
            q_lo_c = g57._quant_tensor(rem_c, lo_fmt, sc)
            z_lo_next[r0:r1] = torch.where(sc, q_lo_c.to(z_hi.dtype), torch.zeros_like(z_hi[r0:r1]))
            el = torch.where(sc, rem_c - q_lo_c, torch.zeros_like(rem_c))
            lo_err_sq += (el * el).sum(dtype=torch.float64)
        elif bool(sc_2d.any()):
            # Gather ONLY active valid token pairs [K_active, C] so inactive tiles skip lo quantization completely.
            # Quantization is independent along the last axis C (1x32 groups), so this is bit-identical to dense.
            rem_act = (master_c - qh)[sc_2d]
            q_lo_act = g57._quant_tensor(rem_act, lo_fmt, None)
            z_lo_chunk = torch.zeros_like(z_hi[r0:r1])
            z_lo_chunk[sc_2d] = q_lo_act.to(z_hi.dtype)
            z_lo_next[r0:r1] = z_lo_chunk
            el_act = rem_act - q_lo_act
            lo_err_sq += (el_act * el_act).sum(dtype=torch.float64)

        mv = torch.where(vc, master_c, torch.zeros_like(master_c))
        master_sq += (mv * mv).sum(dtype=torch.float64)
        hi_err_sq += (eh * eh).sum(dtype=torch.float64)

    denom = math.sqrt(max(float(master_sq.item()), 1e-30))
    return (
        z_next,
        z_lo_next,
        math.sqrt(float(hi_err_sq.item())) / denom,
        math.sqrt(float(lo_err_sq.item())) / denom,
    )


@torch.no_grad()
def _tile_quant_residual_energy(
    z: torch.Tensor,
    *,
    hi_fmt: str,
    valid_2d: torch.Tensor,
    tile_size: int = g58.DEFAULT_TILE_SIZE,
    row_chunk: int = g58.Z_ROW_CHUNK,
) -> torch.Tensor:
    """Compute ``[NT, NT]`` per-tile squared L2 quantization error ``||Z - Q_hi(Z)||^2`` on GPU (zero PCIe)."""
    n = z.shape[0]
    v2 = valid_2d.to(device=z.device, dtype=torch.bool)
    pair_sq = torch.zeros((n, n), device=z.device, dtype=torch.float32)
    for r0 in range(0, n, row_chunk):
        r1 = min(n, r0 + row_chunk)
        vc = v2[r0:r1, :, None]
        xf = z[r0:r1].float()
        qh = g57._quant_tensor(xf, hi_fmt, vc)
        err = xf - qh
        pair_sq[r0:r1] = (err * err).sum(dim=-1)
    pair_sq = torch.where(v2, pair_sq, torch.zeros_like(pair_sq))
    nt = math.ceil(n / tile_size)
    pad = nt * tile_size - n
    if pad:
        pair_sq = torch.nn.functional.pad(pair_sq, (0, pad, 0, pad), value=0.0)
    return pair_sq.view(nt, tile_size, nt, tile_size).sum(dim=(1, 3))


PAIR_SUBOP_NAMES: tuple[str, ...] = (
    "trimul_out",
    "trimul_in",
    "triattn_start",
    "triattn_end",
    "pair_transition",
)


def _run_pairformer_subops(
    w_blk,
    z_cur: torch.Tensor,
    pair_mask: torch.Tensor,
    fast_pol: FastPolicy,
    on_after_subop,
) -> torch.Tensor:
    pw = w_blk.pair
    sub_ops = (
        (
            "trimul_out",
            lambda z: gpu.triangle_multiplication(
                pw.triangle_multiplication_outgoing,
                z,
                pair_mask,
                outgoing=True,
                policy=fast_pol,
                conventions=AF3_TRUNK_CONVENTIONS,
            ),
        ),
        (
            "trimul_in",
            lambda z: gpu.triangle_multiplication(
                pw.triangle_multiplication_incoming,
                z,
                pair_mask,
                outgoing=False,
                policy=fast_pol,
                conventions=AF3_TRUNK_CONVENTIONS,
            ),
        ),
        (
            "triattn_start",
            lambda z: gpu.triangle_attention(
                pw.triangle_attention_starting,
                z,
                pair_mask,
                transpose=False,
                policy=fast_pol,
                conventions=AF3_TRUNK_CONVENTIONS,
            ),
        ),
        (
            "triattn_end",
            lambda z: gpu.triangle_attention(
                pw.triangle_attention_ending,
                z,
                pair_mask,
                transpose=True,
                policy=fast_pol,
                conventions=AF3_TRUNK_CONVENTIONS,
            ),
        ),
        ("pair_transition", lambda z: gpu.transition(pw.pair_transition, z, fast_pol, AF3_TRUNK_CONVENTIONS)),
    )
    for sname, fn in sub_ops:
        fn(z_cur)
        z_cur = on_after_subop(z_cur, sname)
    return z_cur


def _build_gate58_trunk_ops(
    model: Model,
    base_ops,
    fast_pol: FastPolicy,
    arm: Gate58TrunkArm,
    valid_2d: torch.Tensor,
    seq_mask: torch.Tensor,
    *,
    matched_fracs_by_pass: dict[int, float] | None,
    rand_seed: int,
    trunk_stats: dict,
):
    if arm.kind == "control":
        return base_ops

    v2 = valid_2d.to(dtype=torch.bool)
    n = v2.shape[0]
    vt_grid = g51.valid_tile_grid(v2, arm.tile_size)
    n_valid_tiles = int(vt_grid.sum().item())
    n_v = int(seq_mask.sum().item())

    state: dict[str, object] = {
        "pass_idx": 0,
        "ef_triggered": False,
        "r_on_effective": None,
        "trigger_reason": None,
        "prev_pair_cpu": None,
        "delta_history": {},  # pass_idx -> global_pair_rel_delta
        "next_active_2d": None,
        "next_active_frac": 1.0,
        "next_spatial_meta": {},
    }
    pass_logs: list[dict] = []
    trunk_stats["passes"] = pass_logs
    trunk_stats["active_frac_by_pass"] = {}

    def q_pairformer_stack(p_params, pair, single, pair_mask, s_mask, *, scope=TRUNK_PAIRFORMER_SCOPE, num_layers=None):
        if scope != TRUNK_PAIRFORMER_SCOPE:
            return base_ops.pairformer_stack(
                p_params, pair, single, pair_mask, s_mask, scope=scope, num_layers=num_layers
            )
        pidx = int(state["pass_idx"])
        state["pass_idx"] = pidx + 1

        # Decide whether sub_ef is active on this pass
        rho_used: float | None = None
        trigger_reason = "fixed_r_on"
        if arm.adaptive_rho_thresh is not None:
            if not bool(state["ef_triggered"]):
                should_on, rho_used, trigger_reason = g58.adaptive_trunk_should_enable_ef(
                    state["delta_history"],  # type: ignore[arg-type]
                    pidx,
                    ratio_thresh=arm.adaptive_rho_thresh,
                    min_trigger_pass=2,
                    safety_floor_pass=arm.safety_floor_pass,
                )
                if should_on:
                    state["ef_triggered"] = True
                    state["r_on_effective"] = pidx
                    state["trigger_reason"] = trigger_reason
            ef_active = bool(state["ef_triggered"])
        else:
            r_on = 0 if arm.r_on is None else arm.r_on
            ef_active = (pidx >= r_on) and (arm.lo_fmt != "none")
            if ef_active and state["r_on_effective"] is None:
                state["r_on_effective"] = pidx
                state["trigger_reason"] = "fixed_r_on"

        # Spatial mask for this pass (pass 0 always runs dense when ef_active so all spatial arms share pass 0)
        active_2d: torch.Tensor | None = None
        active_frac = 0.0
        spatial_meta: dict[str, float] = {}
        if ef_active:
            if arm.spatial_selector is None or pidx == 0 or state["next_active_2d"] is None:
                active_2d = None
                active_frac = 1.0
                spatial_meta = {"dgram_frac": 1.0, "extra_res_frac": 0.0}
            else:
                active_2d = state["next_active_2d"]  # type: ignore[assignment]
                active_frac = float(state["next_active_frac"])
                spatial_meta = dict(state["next_spatial_meta"])  # type: ignore[arg-type]

        blocks = [
            pairformer_block(ParamScope(p_params, scope, layer_idx), single=True)
            for layer_idx in _layers(p_params, scope, num_layers)
        ]
        pair_w = working_copy(pair, fast_pol.dtype, inplace=True)
        single_w = working_copy(single, fast_pol.single_track_dtype, inplace=False)

        hi_rels: list[float] = []
        lo_rels: list[float] = []

        if ef_active:
            z_cur, z_lo, h_rel, l_rel = split_mantissa_sub_ef_fixed_mask_z(
                pair_w,
                None,
                hi_fmt=arm.hi_fmt,
                lo_fmt=arm.lo_fmt,
                valid_2d=v2,
                active_2d=active_2d,
            )
            del pair_w
            hi_rels.append(h_rel)
            lo_rels.append(l_rel)
        else:
            z_cur, h_rel = quant_sub_no_ef_z(pair_w, hi_fmt=arm.hi_fmt, valid_2d=v2)
            del pair_w
            z_lo = None
            hi_rels.append(h_rel)

        def _after_subop(z_in: torch.Tensor, _sname: str) -> torch.Tensor:
            nonlocal z_lo
            if ef_active:
                z_n, z_l, hr, lr = split_mantissa_sub_ef_fixed_mask_z(
                    z_in,
                    z_lo,
                    hi_fmt=arm.hi_fmt,
                    lo_fmt=arm.lo_fmt,
                    valid_2d=v2,
                    active_2d=active_2d,
                )
                z_lo = z_l
                hi_rels.append(hr)
                lo_rels.append(lr)
                return z_n
            z_n, hr = quant_sub_no_ef_z(z_in, hi_fmt=arm.hi_fmt, valid_2d=v2)
            hi_rels.append(hr)
            return z_n

        for w_blk in blocks:
            z_cur = _run_pairformer_subops(w_blk, z_cur, pair_mask, fast_pol, _after_subop)
            pair_logits = gpu._single_pair_logits(w_blk, z_cur, fast_pol, AF3_TRUNK_CONVENTIONS)
            single_w = gpu.single_attention(
                w_blk.single_attention, single_w, s_mask, pair_logits, fast_pol, AF3_TRUNK_CONVENTIONS
            )
            del pair_logits
            single_w = gpu.transition(w_blk.single_transition, single_w, fast_pol, AF3_TRUNK_CONVENTIONS)

        if ef_active and z_lo is not None:
            if active_2d is None:
                pair_out = (z_cur.float() + z_lo.float()).to(z_cur.dtype)
            else:
                act_v2 = active_2d & v2
                pair_out = torch.where(
                    act_v2[:, :, None],
                    (z_cur.float() + z_lo.float()).to(z_cur.dtype),
                    z_cur,
                )
            del z_cur, z_lo
        else:
            pair_out = z_cur
            del z_lo

        # Compute causal cross-recycle delta_z(pidx) for temporal SNR tracking / adaptive trigger
        delta_z: float | None = None
        curr_valid = pair_out[:n_v, :n_v]
        if state["prev_pair_cpu"] is not None:
            metrics, _ = compute_pair_delta_metrics(state["prev_pair_cpu"], curr_valid, chunk_rows=256)
            delta_z = float(metrics["global_pair_rel_delta"])
            state["delta_history"][pidx] = delta_z  # type: ignore[index]
        state["prev_pair_cpu"] = curr_valid.detach().to(device="cpu", dtype=torch.bfloat16)

        # Build next pass's fixed spatial tile mask ONCE at end of this pass (zero per-sublayer thrashing!)
        next_dgram_frac: float | None = None
        if arm.spatial_selector is not None:
            dgram_t = None
            res_t = None
            mag_t = None
            if arm.spatial_selector in ("dgram12_union_res", "dgram12_only"):
                p12 = g58.compute_distogram_contact_probs(
                    model.distogram_scope, pair_out, seq_mask, threshold=12.0, band_rows=g58.Z_ROW_CHUNK
                )
                dgram_t = g58.tile_max_grid(p12, v2, tile_size=arm.tile_size)
                del p12
            if arm.spatial_selector in ("dgram12_union_res", "res_only"):
                res_t = _tile_quant_residual_energy(
                    pair_out, hi_fmt=arm.hi_fmt, valid_2d=v2, tile_size=arm.tile_size
                )
            if arm.spatial_selector == "mag":
                mag_t = g58.tile_l2_energy_from_pair(pair_out, v2, tile_size=arm.tile_size)

            next_p = pidx + 1
            m_frac = None if matched_fracs_by_pass is None else matched_fracs_by_pass.get(next_p)
            tmask, tfrac, smeta = g58.select_trunk_spatial_tiles(
                arm.spatial_selector,
                valid_tiles=vt_grid,
                dgram_tile_max=dgram_t,
                res_tile_energy=res_t,
                mag_tile_energy=mag_t,
                dgram_prob_thresh=arm.dgram_prob_thresh,
                min_budget_frac=arm.min_budget_frac,
                extra_res_frac=arm.extra_res_frac,
                max_budget_frac=arm.max_budget_frac,
                matched_frac=m_frac,
                seed=rand_seed + next_p * 37,
            )
            state["next_active_2d"] = g51.expand_tile_mask(tmask, n, v2, arm.tile_size)
            state["next_active_frac"] = tfrac
            state["next_spatial_meta"] = smeta
            next_dgram_frac = smeta.get("dgram_frac")

        trunk_stats["active_frac_by_pass"][pidx] = round(active_frac, 5)
        pass_logs.append(
            {
                "pass": pidx,
                "ef_active": ef_active,
                "active_tile_frac": round(active_frac, 5),
                "n_valid_tiles": n_valid_tiles,
                "delta_z": None if delta_z is None else round(delta_z, 5),
                "rho_prev": None if rho_used is None else round(rho_used, 4),
                "trigger_reason": trigger_reason if ef_active else None,
                "mean_hi_rel_l2": round(statistics.mean(hi_rels), 5),
                "mean_lo_rel_l2": round(statistics.mean(lo_rels), 5) if lo_rels else None,
                "spatial_meta": spatial_meta,
                "next_pass_dgram_frac": next_dgram_frac,
            }
        )
        trunk_stats["r_on_effective"] = state["r_on_effective"]
        trunk_stats["trigger_reason"] = state["trigger_reason"]
        return pair_out, single_w

    return dataclasses.replace(base_ops, pairformer_stack=q_pairformer_stack)


def summarize_trunk_pcie_budget(arm: Gate58TrunkArm, trunk_stats: dict) -> dict[str, float | int | None]:
    """Compute exact effective GPU bits/entry and average PCIe bits/block across all executed passes."""
    if arm.kind == "control":
        return {
            "gpu_bits": 16.0,
            "gpu_vram_compression_x": 1.0,
            "mean_active_tile_frac": 1.0,
            "mean_pcie_bits_per_block": PAIRSTREAM_BITS_PER_BLOCK,
            "pcie_reduction_vs_pairstream_x": 1.0,
            "pcie_reduction_vs_dense_sub_ef_x": 0.25,
        }
    hi_b = g57.HI_BITS_PER_ENTRY[arm.hi_fmt]
    lo_b = g57.LO_BITS_PER_ENTRY[arm.lo_fmt]
    passes = trunk_stats.get("passes", [])
    dense_sub_ef_b = 8.0 * g57.LO_BITS_PER_ENTRY["int4_1x32"]  # 36.0 b/block
    if not passes:
        return {"gpu_bits": hi_b, "gpu_vram_compression_x": round(16.0 / hi_b, 2)}
    per_pass_fracs = [float(p["active_tile_frac"]) if p["ef_active"] else 0.0 for p in passes]
    mean_frac = statistics.mean(per_pass_fracs)
    mean_pcie_b = 8.0 * lo_b * mean_frac
    return {
        "gpu_bits": hi_b,
        "gpu_vram_compression_x": round(16.0 / hi_b, 2),
        "mean_active_tile_frac": round(mean_frac, 5),
        "ef_passes": sum(1 for p in passes if p["ef_active"]),
        "total_passes": len(passes),
        "mean_pcie_bits_per_block": round(mean_pcie_b, 3),
        "pcie_reduction_vs_pairstream_x": (
            round(PAIRSTREAM_BITS_PER_BLOCK / mean_pcie_b, 2) if mean_pcie_b > 0.0 else None
        ),
        "pcie_reduction_vs_dense_sub_ef_x": (
            round(dense_sub_ef_b / mean_pcie_b, 2) if mean_pcie_b > 0.0 else None
        ),
    }


# ------------------------------------------------------------------ Part 58-A1: Trunk Motivation & O(1/N)


@torch.no_grad()
def _trace_trunk_drift_arm(
    model: Model,
    base_ops,
    fast_pol: FastPolicy,
    batch: dict,
    msa_perms: list[torch.Tensor],
    valid_2d: torch.Tensor,
    seq_mask: torch.Tensor,
    *,
    arm_name: str,
    hi_fmt: str | None,
    lo_fmt: str | None,
    sample_row_idx: torch.Tensor,
    ref_block_rows: dict[tuple[int, int], torch.Tensor] | None,
    ref_pass_pairs: dict[int, torch.Tensor] | None,
    ref_final_dgram12: torch.Tensor | None,
) -> dict:
    """Run 11-pass Trunk-only trace, recording 528-block drift vs clean BF16 (or collecting clean BF16 refs)."""
    n_v = int(seq_mask.sum().item())
    v2 = valid_2d.to(dtype=torch.bool)
    vt_grid = g51.valid_tile_grid(v2, g58.DEFAULT_TILE_SIZE)
    n_valid_tiles = int(vt_grid.sum().item())

    is_ref = hi_fmt is None
    pass_counter = {"idx": 0}
    block_rows_out: dict[tuple[int, int], torch.Tensor] = {}
    pass_pairs_out: dict[int, torch.Tensor] = {}
    pass_dgram_masks: dict[int, torch.Tensor] = {}
    pass_dgram_tile_masks: dict[int, torch.Tensor] = {}
    block_drift_trace: list[dict] = []
    pass_trace: list[dict] = []
    block_rel_updates: dict[int, list[float]] = {}
    subop_quant_rels: dict[str, list[float]] = {s: [] for s in PAIR_SUBOP_NAMES}
    prev_pair_cpu: list[torch.Tensor | None] = [None]
    delta1_holder: list[float | None] = [None]

    s_idx_dev = sample_row_idx.to(device=seq_mask.device)

    def traced_pairformer_stack(p_params, pair, single, pair_mask, s_mask, *, scope=TRUNK_PAIRFORMER_SCOPE, num_layers=None):
        if scope != TRUNK_PAIRFORMER_SCOPE:
            return base_ops.pairformer_stack(
                p_params, pair, single, pair_mask, s_mask, scope=scope, num_layers=num_layers
            )
        pidx = pass_counter["idx"]
        pass_counter["idx"] += 1

        blocks = [
            pairformer_block(ParamScope(p_params, scope, layer_idx), single=True)
            for layer_idx in _layers(p_params, scope, num_layers)
        ]
        pair_w = working_copy(pair, fast_pol.dtype, inplace=True)
        single_w = working_copy(single, fast_pol.single_track_dtype, inplace=False)

        z_lo: torch.Tensor | None = None
        if is_ref:
            z_cur = pair_w
        elif lo_fmt is not None:
            z_cur, z_lo, _, _ = split_mantissa_sub_ef_fixed_mask_z(
                pair_w, None, hi_fmt=hi_fmt, lo_fmt=lo_fmt, valid_2d=v2, active_2d=None
            )
            del pair_w
        else:
            z_cur, _ = quant_sub_no_ef_z(pair_w, hi_fmt=hi_fmt, valid_2d=v2)
            del pair_w

        def _after_subop(z_in: torch.Tensor, sname: str) -> torch.Tensor:
            nonlocal z_lo
            if is_ref:
                return z_in
            if lo_fmt is not None:
                z_n, z_l, hr, _ = split_mantissa_sub_ef_fixed_mask_z(
                    z_in, z_lo, hi_fmt=hi_fmt, lo_fmt=lo_fmt, valid_2d=v2, active_2d=None
                )
                z_lo = z_l
                subop_quant_rels[sname].append(hr)
                return z_n
            z_n, hr = quant_sub_no_ef_z(z_in, hi_fmt=hi_fmt, valid_2d=v2)
            subop_quant_rels[sname].append(hr)
            return z_n

        for blk_idx, w_blk in enumerate(blocks):
            z_in_sample = z_cur[s_idx_dev, :n_v].float() if is_ref else None
            z_cur = _run_pairformer_subops(w_blk, z_cur, pair_mask, fast_pol, _after_subop)
            if z_in_sample is not None:
                z_out_sample = z_cur[s_idx_dev, :n_v].float()
                upd_rel = float(
                    (z_out_sample - z_in_sample).pow(2).sum().sqrt().item()
                    / z_out_sample.pow(2).sum().sqrt().clamp_min(1e-12).item()
                )
                block_rel_updates.setdefault(blk_idx, []).append(upd_rel)
                del z_in_sample, z_out_sample
            pair_logits = gpu._single_pair_logits(w_blk, z_cur, fast_pol, AF3_TRUNK_CONVENTIONS)
            single_w = gpu.single_attention(
                w_blk.single_attention, single_w, s_mask, pair_logits, fast_pol, AF3_TRUNK_CONVENTIONS
            )
            del pair_logits
            single_w = gpu.transition(w_blk.single_transition, single_w, fast_pol, AF3_TRUNK_CONVENTIONS)

            # Snapshot 32 strided valid rows at every block across all 528 blocks
            if is_ref:
                if ref_block_rows is not None:
                    block_rows_out[(pidx, blk_idx)] = (
                        z_cur[s_idx_dev, :n_v].detach().to(device="cpu", dtype=torch.bfloat16)
                    )
            elif ref_block_rows is not None and (pidx, blk_idx) in ref_block_rows:
                ref_r = ref_block_rows[(pidx, blk_idx)].to(device=z_cur.device, dtype=torch.float32)
                if z_lo is not None:
                    cur_r = z_cur[s_idx_dev, :n_v].float() + z_lo[s_idx_dev, :n_v].float()
                else:
                    cur_r = z_cur[s_idx_dev, :n_v].float()
                diff_r = cur_r - ref_r
                rel = float(diff_r.pow(2).sum().sqrt().item() / ref_r.pow(2).sum().sqrt().clamp_min(1e-12).item())
                block_drift_trace.append(
                    {
                        "global_block": pidx * len(blocks) + blk_idx,
                        "pass": pidx,
                        "block": blk_idx,
                        "rel_l2_sampled": round(rel, 5),
                    }
                )
                del ref_r, cur_r, diff_r

        if lo_fmt is not None and z_lo is not None:
            pair_out = (z_cur.float() + z_lo.float()).to(z_cur.dtype)
            del z_cur, z_lo
        else:
            pair_out = z_cur
            del z_lo
        return pair_out, single_w

    def on_pass(pidx: int, embeddings: dict[str, torch.Tensor]) -> None:
        pair_full = embeddings["pair"]
        pair_v = pair_full[:n_v, :n_v]
        row: dict[str, object] = {"pass": pidx}
        if prev_pair_cpu[0] is not None:
            dm, _ = compute_pair_delta_metrics(prev_pair_cpu[0], pair_v, chunk_rows=256)
            dz = float(dm["global_pair_rel_delta"])
            if pidx == 1:
                delta1_holder[0] = dz
            row["global_pair_rel_delta"] = round(dz, 5)
            row["rho"] = round(dz / max(delta1_holder[0] or dz, 1e-8), 4) if delta1_holder[0] else None
        prev_pair_cpu[0] = pair_v.detach().to(device="cpu", dtype=torch.bfloat16)

        if is_ref:
            if ref_pass_pairs is not None:
                pass_pairs_out[pidx] = prev_pair_cpu[0]
            p12 = g58.compute_distogram_contact_probs(
                model.distogram_scope, pair_full, seq_mask, threshold=12.0, band_rows=g58.Z_ROW_CHUNK
            )
            t12 = g58.tile_max_grid(p12, v2, tile_size=g58.DEFAULT_TILE_SIZE) > 0.05
            pass_dgram_tile_masks[pidx] = (t12 & vt_grid).cpu()
            pass_dgram_masks[pidx] = (p12[:n_v, :n_v] > 0.05).cpu()
            row["dgram12_tile_frac_gt005"] = round(float((t12 & vt_grid).sum().item()) / max(1, n_valid_tiles), 5)
            row["dgram12_pair_frac_gt005"] = round(float((p12[:n_v, :n_v] > 0.05).float().mean().item()), 5)
            if pidx == len(msa_perms) - 1:
                pass_dgram_masks["final_probs"] = p12[:n_v, :n_v].detach().cpu()  # type: ignore[index]
            del p12
        elif ref_pass_pairs is not None and pidx in ref_pass_pairs:
            # Exact full-matrix relative L2 drift at pass boundary
            ref_cpu = ref_pass_pairs[pidx]
            err_sq = 0.0
            ref_sq = 0.0
            for r0 in range(0, n_v, 256):
                r1 = min(n_v, r0 + 256)
                rb = ref_cpu[r0:r1].to(device=pair_v.device, dtype=torch.float32)
                cb = pair_v[r0:r1].float()
                err_sq += float((cb - rb).pow(2).sum(dtype=torch.float64).item())
                ref_sq += float(rb.pow(2).sum(dtype=torch.float64).item())
            row["exact_pass_drift_rel_l2"] = round(math.sqrt(err_sq) / math.sqrt(max(ref_sq, 1e-30)), 5)
            if pidx == len(msa_perms) - 1 and ref_final_dgram12 is not None:
                p12 = g58.compute_distogram_contact_probs(
                    model.distogram_scope, pair_full, seq_mask, threshold=12.0, band_rows=g58.Z_ROW_CHUNK
                )
                p12_v = p12[:n_v, :n_v].detach().cpu()
                row["final_dgram12_pearson_r"] = round(g58.pearson_corr(p12_v, ref_final_dgram12), 5)
                row["final_dgram12_pair_jaccard"] = round(g58.jaccard_bool(p12_v > 0.05, ref_final_dgram12 > 0.05), 5)
                del p12, p12_v
        pass_trace.append(row)

    device = seq_mask.device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    model.trunk_ops = dataclasses.replace(base_ops, pairformer_stack=traced_pairformer_stack)
    try:
        emb = model.run_trunk(batch, num_recycles=len(msa_perms) - 1, msa_permutations=msa_perms, on_pass=on_pass)
    finally:
        model.trunk_ops = base_ops
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = round(time.perf_counter() - t0, 2)
    peak_alloc = round(torch.cuda.max_memory_allocated(device) / GIB, 3) if device.type == "cuda" else 0.0
    peak_res = round(torch.cuda.max_memory_reserved(device) / GIB, 3) if device.type == "cuda" else 0.0

    # Fill distogram convergence Jaccards vs final pass for clean BF16
    if is_ref and (len(msa_perms) - 1) in pass_dgram_tile_masks:
        final_t = pass_dgram_tile_masks[len(msa_perms) - 1]
        final_p = pass_dgram_masks[len(msa_perms) - 1]
        for r in pass_trace:
            pidx = int(r["pass"])
            r["dgram12_tile_jaccard_vs_final"] = round(g58.jaccard_bool(pass_dgram_tile_masks[pidx], final_t), 5)
            r["dgram12_pair_jaccard_vs_final"] = round(g58.jaccard_bool(pass_dgram_masks[pidx], final_p), 5)

    res: dict[str, object] = {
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
        res["_embeddings"] = emb
        res["_block_rows"] = block_rows_out
        res["_pass_pairs"] = pass_pairs_out
        res["_final_dgram12"] = pass_dgram_masks.get("final_probs")
    else:
        del emb
    return res


@torch.no_grad()
def _measure_1sample_3d_contact_trajectory(
    model: Model,
    batch: dict,
    embeddings: dict[str, torch.Tensor],
    valid_2d: torch.Tensor,
    seq_mask: torch.Tensor,
    *,
    num_steps: int = 200,
    seed: int = 1,
) -> dict:
    """Run 1-sample clean BF16 Diffusion trajectory and measure active 16x16 3D contact fraction (r_cut=12/16 A)."""
    device = seq_mask.device
    v2 = valid_2d.to(dtype=torch.bool)
    vt_grid = g51.valid_tile_grid(v2, g58.DEFAULT_TILE_SIZE)
    n_valid_tiles = int(vt_grid.sum().item())

    orig_head = af3_diffusion.diffusion_head
    prev_centroids: list[torch.Tensor | None] = [None]
    tok_valid_holder: list[torch.Tensor | None] = [None]
    r12_low_sigma: list[float] = []
    r16_low_sigma: list[float] = []
    by_window_r12: dict[str, list[float]] = {w[0]: [] for w in g58.T_HAT_WINDOWS}

    def _wrapped_head(p, positions_noisy, noise_level, b, emb, *args, **kwargs):
        sigma = float(noise_level.item()) if isinstance(noise_level, torch.Tensor) else float(noise_level)
        if prev_centroids[0] is not None and tok_valid_holder[0] is not None:
            c = prev_centroids[0]
            tv = tok_valid_holder[0]
        else:
            c, tv = g51.token_centroids_3d(positions_noisy, b["pred_dense_atom_mask"], seq_mask)
            tok_valid_holder[0] = tv
        t12 = g51.compute_3d_contact_tile_mask(c, tv, r_cut=12.0, tile_size=g58.DEFAULT_TILE_SIZE)
        f12 = float((t12 & vt_grid).sum().item()) / max(1, n_valid_tiles)
        by_window_r12[g58.t_hat_window_name(sigma)].append(f12)
        if sigma <= 16.0:
            r12_low_sigma.append(f12)
            t16 = g51.compute_3d_contact_tile_mask(c, tv, r_cut=16.0, tile_size=g58.DEFAULT_TILE_SIZE)
            r16_low_sigma.append(float((t16 & vt_grid).sum().item()) / max(1, n_valid_tiles))

        denoised = orig_head(p, positions_noisy, noise_level, b, emb, *args, **kwargs)
        c_den, tv_den = g51.token_centroids_3d(denoised, b["pred_dense_atom_mask"], seq_mask)
        prev_centroids[0] = c_den.detach()
        tok_valid_holder[0] = tv_den
        return denoised

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    g = torch.Generator(device=device).manual_seed(seed + 5800)
    af3_diffusion.diffusion_head = _wrapped_head
    try:
        model.sample_diffusion(
            batch,
            embeddings,
            num_steps=num_steps,
            num_samples=1,
            generator=g,
            cache_pair_logits=True,
            cache_dtype=torch.bfloat16,
            cache_pair_cond=True,
            cache_static=True,
        )
    finally:
        af3_diffusion.diffusion_head = orig_head
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    return {
        "wall_s": round(time.perf_counter() - t0, 2),
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated(device) / GIB, 3) if device.type == "cuda" else 0.0,
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / GIB, 3) if device.type == "cuda" else 0.0,
        "n_valid_tiles": n_valid_tiles,
        "low_sigma_steps": len(r12_low_sigma),
        "r12_low_sigma_tile_frac_mean": round(statistics.mean(r12_low_sigma), 5) if r12_low_sigma else 0.0,
        "r12_low_sigma_tile_frac_min": round(min(r12_low_sigma), 5) if r12_low_sigma else 0.0,
        "r12_low_sigma_tile_frac_max": round(max(r12_low_sigma), 5) if r12_low_sigma else 0.0,
        "r16_low_sigma_tile_frac_mean": round(statistics.mean(r16_low_sigma), 5) if r16_low_sigma else 0.0,
        "r12_by_t_hat_window_mean": {
            k: round(statistics.mean(v), 5) if v else None for k, v in by_window_r12.items()
        },
    }


def run_part_a1(args, model: Model, base_ops, fast_pol: FastPolicy, payload: dict) -> None:
    target_list = [x.strip() for x in args.targets.replace(":", ",").split(",") if x.strip()]
    drift_set = {x.strip() for x in args.drift_targets.replace(":", ",").split(",") if x.strip()}
    if args.include_9lay and "9lay" not in target_list:
        target_list.append("9lay")

    device = torch.device("cuda")
    t_job_start = time.perf_counter()
    payload["targets_requested"] = target_list
    payload["drift_targets"] = sorted(drift_set)
    payload["targets"] = {}
    scaling_ns: list[int] = []
    scaling_r12: list[float] = []
    scaling_r16: list[float] = []

    for tid in target_list:
        if tid == "9lay" and (time.perf_counter() - t_job_start) > args.long_wall_guard_s:
            print(f"[Gate 58-A1] skipping optional 9lay: elapsed>{args.long_wall_guard_s}s", flush=True)
            payload["targets"][tid] = {"skipped": True, "reason": "wall_guard_exceeded"}
            args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            continue

        spec = g58.GATE58_AF3_TARGETS[tid]
        batch_path = args.data / spec["bundle"] / spec["batch_tpl"].format(seed=args.seed)
        if not batch_path.is_file():
            raise FileNotFoundError(f"missing AF3 batch for {tid}: {batch_path}")
        raw = load_af3_batch(batch_path)
        padded_arrays, bucket, _, _ = padded_batch(raw["batch"])
        batch = batch_from_arrays(padded_arrays, device=device)
        seq_mask = batch["seq_mask"].to(torch.bool)
        valid_2d = seq_mask[:, None] & seq_mask[None, :]
        n_v = int(seq_mask.sum().item())

        step_s = max(1, n_v // DRIFT_SAMPLE_ROWS)
        s_idx = torch.arange(0, n_v, step_s, dtype=torch.long)[:DRIFT_SAMPLE_ROWS]
        g_perm = torch.Generator(device=device).manual_seed(args.seed)
        msa_perms = msa_pass_permutations(batch["msa_mask"], args.num_recycles + 1, generator=g_perm)

        collect_refs = tid in drift_set
        print(f"[Gate 58-A1 {tid} N={n_v} bucket={bucket}] running clean BF16 trunk + distogram...", flush=True)
        clean_res = _trace_trunk_drift_arm(
            model,
            base_ops,
            fast_pol,
            batch,
            msa_perms,
            valid_2d,
            seq_mask,
            arm_name="clean_bf16",
            hi_fmt=None,
            lo_fmt=None,
            sample_row_idx=s_idx,
            ref_block_rows={} if collect_refs else None,
            ref_pass_pairs={} if collect_refs else None,
            ref_final_dgram12=None,
        )
        emb = clean_res.pop("_embeddings")
        ref_block_rows = clean_res.pop("_block_rows")
        ref_pass_pairs = clean_res.pop("_pass_pairs")
        ref_final_dgram12 = clean_res.pop("_final_dgram12")

        print(f"[Gate 58-A1 {tid}] running 1-sample 200-step Diffusion O(1/N) contact trace...", flush=True)
        diff_3d = _measure_1sample_3d_contact_trajectory(
            model, batch, emb, valid_2d, seq_mask, num_steps=args.num_steps, seed=args.seed
        )
        del emb
        torch.cuda.empty_cache()

        scaling_ns.append(n_v)
        scaling_r12.append(float(diff_3d["r12_low_sigma_tile_frac_mean"]))
        scaling_r16.append(float(diff_3d["r16_low_sigma_tile_frac_mean"]))

        t_rec: dict[str, object] = {
            "target": tid,
            "batch": str(batch_path),
            "valid_tokens": n_v,
            "bucket": int(seq_mask.shape[0]),
            "clean_bf16": clean_res,
            "diffusion_3d_contacts": diff_3d,
            "drift_arms": {},
        }
        payload["targets"][tid] = t_rec
        payload["scaling_o_inv_n"] = {
            "targets": list(payload["targets"].keys()),
            "valid_tokens": scaling_ns,
            "r12_tile_fracs": scaling_r12,
            "r16_tile_fracs": scaling_r16,
            "fit_r12": g58.fit_power_law(scaling_ns, scaling_r12),
            "fit_r16": g58.fit_power_law(scaling_ns, scaling_r16),
        }
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        if collect_refs:
            drift_arms = [
                ("mxfp8_sub_no_ef", "mxfp8_e4m3_1x32", None),
                ("mxfp8_i4lo_sub_ef", "mxfp8_e4m3_1x32", "int4_1x32"),
            ]
            if tid != "R2":
                drift_arms.insert(0, ("int4_sub_no_ef", "int4_1x32", None))
            for dname, hfmt, lfmt in drift_arms:
                print(f"[Gate 58-A1 {tid}] tracing 528-block drift: {dname}...", flush=True)
                dres = _trace_trunk_drift_arm(
                    model,
                    base_ops,
                    fast_pol,
                    batch,
                    msa_perms,
                    valid_2d,
                    seq_mask,
                    arm_name=dname,
                    hi_fmt=hfmt,
                    lo_fmt=lfmt,
                    sample_row_idx=s_idx,
                    ref_block_rows=ref_block_rows,
                    ref_pass_pairs=ref_pass_pairs,
                    ref_final_dgram12=ref_final_dgram12,
                )
                t_rec["drift_arms"][dname] = dres  # type: ignore[index]
                last_p = dres["pass_trace"][-1] if dres["pass_trace"] else {}
                print(
                    f"[Gate 58-A1 {tid} {dname:20s}] wall={dres['wall_s']}s "
                    f"final_drift={last_p.get('exact_pass_drift_rel_l2')} "
                    f"dgram_r={last_p.get('final_dgram12_pearson_r')}",
                    flush=True,
                )
                args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                torch.cuda.empty_cache()

        del ref_block_rows, ref_pass_pairs, ref_final_dgram12, batch, padded_arrays, raw
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ Parts 58-B1 & 58-B2: Level-3 Folds


def _should_append_unified_from_b1(b1_json_path: Path | None) -> tuple[bool, str]:
    """Check Gate 58 Stop Rule #5 / D4: enable unified arm only if 58-B1 passed L1 rank_conf >= 0.725 at r_on >= 4."""
    if b1_json_path is None or not b1_json_path.is_file():
        return False, "no_b1_json"
    data = json.loads(b1_json_path.read_text(encoding="utf-8"))
    l1 = data.get("targets", {}).get("L1", {})
    arms = l1.get("arms", {})
    for cand in ("temp_adaptive_delta", "temp_ron4"):
        rec = arms.get(cand)
        if not rec:
            continue
        conf = float(rec.get("top_ranking_score", 0.0))
        geom = rec.get("geometry") or {}
        bonds = int(geom.get("max_bond_outliers", 999))
        angles = int(geom.get("max_angle_outliers", 999))
        r_on_eff = rec.get("trunk_stats", {}).get("r_on_effective")
        if conf >= 0.725 and bonds == 0 and angles == 0 and (r_on_eff is None or int(r_on_eff) >= 4):
            return True, f"b1_passed:{cand}:conf={conf:.4f}:r_on={r_on_eff}"
    return False, "b1_did_not_pass_ron4_gate"


def resolve_matched_fracs(
    arm: Gate58TrunkArm,
    recorded_fracs: dict[str, dict[int, float]],
    *,
    num_recycles: int,
    cli_matched_frac: float | None,
) -> tuple[dict[int, float] | None, str | None]:
    """Resolve per-pass matched tile fractions for ``arm.match_arm``, failing fast instead of silently defaulting."""
    if arm.match_arm is None:
        return None, None
    if arm.match_arm in recorded_fracs:
        return recorded_fracs[arm.match_arm], f"arm:{arm.match_arm}"
    if cli_matched_frac is not None:
        return {p: float(cli_matched_frac) for p in range(num_recycles + 1)}, f"cli:--matched-frac={cli_matched_frac}"
    raise ValueError(
        f"arm {arm.name!r} requires matched fractions from {arm.match_arm!r}, which has not run yet; "
        "order it after its reference arm or pass --matched-frac explicitly"
    )


def run_part_b(part: str, args, model: Model, base_ops, fast_pol: FastPolicy, payload: dict) -> None:
    catalog = B1_ARMS if part == "b1" else B2_ARMS
    target_list = [x.strip() for x in args.targets.replace(":", ",").split(",") if x.strip()]
    if args.arms:
        arm_list = [x.strip() for x in args.arms.replace(":", ",").split(",") if x.strip()]
    elif part == "b1":
        arm_list = list(B1_ARMS.keys())
    else:
        arm_list = [k for k in B2_ARMS if k != "unified_trunk_temp_spatial"]
        ok_unified, reason = _should_append_unified_from_b1(args.b1_json)
        payload["conditional_unified_decision"] = {"enabled": ok_unified, "reason": reason}
        if ok_unified:
            arm_list.append("unified_trunk_temp_spatial")

    for a in arm_list:
        if a not in catalog:
            raise ValueError(f"unknown {part} arm {a!r}; choices: {sorted(catalog)}")
    # Validate match_arm ordering before spending any GPU compute
    seen_arms: set[str] = set()
    for a in arm_list:
        arm = catalog[a]
        if arm.match_arm is not None and arm.match_arm not in seen_arms and args.matched_frac is None:
            raise ValueError(
                f"arm {a!r} needs {arm.match_arm!r} earlier in --arms (or an explicit --matched-frac override)"
            )
        seen_arms.add(a)

    device = torch.device("cuda")
    monlib = args.monlib if args.monlib.is_dir() else None
    payload["targets_requested"] = target_list
    payload["arms_requested"] = arm_list
    payload["targets"] = {}

    for tid in target_list:
        spec = g58.GATE58_AF3_TARGETS[tid]
        batch_path = args.data / spec["bundle"] / spec["batch_tpl"].format(seed=args.seed)
        raw_payload = load_af3_batch(batch_path)
        padded_arrays, bucket, run_b, draws = padded_batch(raw_payload["batch"])
        batch = batch_from_arrays(padded_arrays, device=device)
        seq_mask = batch["seq_mask"].to(torch.bool)
        valid_2d = seq_mask[:, None] & seq_mask[None, :]
        n_v = int(seq_mask.sum().item())

        t_rec: dict[str, object] = {
            "target": tid,
            "batch": str(batch_path),
            "valid_tokens": n_v,
            "bucket": int(seq_mask.shape[0]),
            "arms": {},
            "deltas_vs_control": {},
        }
        payload["targets"][tid] = t_rec
        recorded_fracs: dict[str, dict[int, float]] = {}

        for aname in arm_list:
            arm = catalog[aname]
            matched_fracs, matched_source = resolve_matched_fracs(
                arm, recorded_fracs, num_recycles=args.num_recycles, cli_matched_frac=args.matched_frac
            )
            trunk_stats: dict = {"matched_frac_source": matched_source}
            rand_seed = 58000 + args.seed * 100 + sum(ord(c) for c in tid)
            custom_ops = _build_gate58_trunk_ops(
                model,
                base_ops,
                fast_pol,
                arm,
                valid_2d,
                seq_mask,
                matched_fracs_by_pass=matched_fracs,
                rand_seed=rand_seed,
                trunk_stats=trunk_stats,
            )
            dummy_g45 = Gate45Arm(name=arm.name, kind="control", fmt="bf16")
            try:
                rec = _fold_and_score_arm(
                    model=model,
                    base_ops=custom_ops,
                    fast_pol=fast_pol,
                    batch=batch,
                    valid_2d=valid_2d,
                    bucket=bucket,
                    run_bucket=run_b,
                    draws=draws,
                    features_sha256=raw_payload.get("features_sha256"),
                    arm=dummy_g45,
                    tid=tid,
                    spec=spec,
                    seed=args.seed,
                    num_recycles=args.num_recycles,
                    num_samples=args.num_samples,
                    num_steps=args.num_steps,
                    out_dir=args.out_dir,
                    repo=args.repo,
                    data=args.data,
                    monlib=monlib,
                    monlib_sha=args.monlib_sha256,
                )
            finally:
                model.trunk_ops = base_ops
            # Replace placeholder Gate45Arm fields with true Gate 58 arm provenance
            rec["kind"] = arm.kind
            rec["hi_fmt"] = arm.hi_fmt
            rec["lo_fmt"] = arm.lo_fmt
            rec.pop("fmt", None)
            rec.pop("quant_passes", None)
            rec["trunk_stats"] = trunk_stats
            rec["analytic_budget"] = summarize_trunk_pcie_budget(arm, trunk_stats)
            if trunk_stats.get("active_frac_by_pass"):
                recorded_fracs[aname] = {int(k): float(v) for k, v in trunk_stats["active_frac_by_pass"].items()}

            # Hook-fire & geometry provenance assertions
            if arm.kind != "control":
                passes_ran = trunk_stats.get("passes", [])
                if len(passes_ran) != args.num_recycles + 1 or any(
                    float(p.get("mean_hi_rel_l2", 0.0)) <= 0.0 for p in passes_ran
                ):
                    raise RuntimeError(
                        f"HOOK FAILURE on {tid} {aname}: expected {args.num_recycles + 1} quantized passes "
                        f"with mean_hi_rel_l2 > 0, got {len(passes_ran)}"
                    )
            gm_chk = rec.get("geometry") or {}
            if tid == "L1" and monlib is not None and "max_bond_outliers" not in gm_chk:
                raise RuntimeError(
                    f"STOP RULE #3: CCP4 geometry scoring failed on L1 {aname}: {gm_chk.get('skipped_reason')}"
                )

            t_rec["arms"][aname] = rec  # type: ignore[index]
            if "control_bf16" in t_rec["arms"] and aname != "control_bf16":
                ctrl = t_rec["arms"]["control_bf16"]  # type: ignore[index]
                t_rec["deltas_vs_control"][aname] = {  # type: ignore[index]
                    "d_top_tm": round(rec["top_tm_score"] - ctrl["top_tm_score"], 5),
                    "d_mean_tm": round(rec["mean_tm_score"] - ctrl["mean_tm_score"], 5),
                    "d_top_lddt": round(rec["top_lddt"] - ctrl["top_lddt"], 5),
                    "d_mean_lddt": round(rec["mean_lddt"] - ctrl["mean_lddt"], 5),
                    "d_top_rank_conf": round(rec["top_ranking_score"] - ctrl["top_ranking_score"], 5),
                }

            g_str = ""
            if rec.get("geometry") and "mean_clashes" in rec["geometry"]:
                gm = rec["geometry"]
                g_str = f" clashes={gm['mean_clashes']:.1f} bond={gm['max_bond_outliers']} ang={gm['max_angle_outliers']}"
            print(
                f"[Gate 58-{part.upper()} {tid} {aname:28s}] wall={rec['wall_s']}s "
                f"topTM={rec['top_tm_score']:.4f} mTM={rec['mean_tm_score']:.4f} "
                f"mLDDT={rec['mean_lddt']:.4f} conf={rec['top_ranking_score']:.4f} "
                f"r_on={trunk_stats.get('r_on_effective')} frac={rec['analytic_budget'].get('mean_active_tile_frac')}{g_str}",
                flush=True,
            )
            args.out_json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

            # Stop Rule #2: positive-failure negative control guards on L1
            if part == "b1" and tid == "L1" and aname == "neg_mxfp8_all11_no_ef" and "control_bf16" in t_rec["arms"]:
                drop = t_rec["arms"]["control_bf16"]["top_ranking_score"] - rec["top_ranking_score"]  # type: ignore[index]
                if drop < 0.03:
                    raise RuntimeError(
                        f"STOP RULE #2: negative control neg_mxfp8_all11_no_ef on L1 dropped rank_conf by only "
                        f"{drop:.4f} (< 0.03) — Trunk quantization hook did not fire!"
                    )
            if part == "b2" and tid == "L1" and aname == "spatial_rand_matched" and "control_bf16" in t_rec["arms"]:
                d_conf = abs(rec["top_ranking_score"] - t_rec["arms"]["control_bf16"]["top_ranking_score"])  # type: ignore[index]
                d_tm = abs(rec["mean_tm_score"] - t_rec["arms"]["control_bf16"]["mean_tm_score"])  # type: ignore[index]
                if d_conf < 1e-5 and d_tm < 1e-5:
                    raise RuntimeError(
                        "STOP RULE #2: spatial_rand_matched on L1 matched control_bf16 identically — "
                        "Trunk spatial hook did not fire!"
                    )

        del batch, padded_arrays, raw_payload
        torch.cuda.empty_cache()


def run_dry(args, commit: str) -> int:
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(5801)
    z = torch.randn((48, 48, 128), generator=g, dtype=torch.bfloat16) * 1.5
    v2 = (torch.arange(48) < 40)[:, None] & (torch.arange(48) < 40)[None, :]
    vt = g51.valid_tile_grid(v2, g58.DEFAULT_TILE_SIZE)

    _, no_ef_rel = quant_sub_no_ef_z(z, hi_fmt="mxfp8_e4m3_1x32", valid_2d=v2)
    res_e = _tile_quant_residual_energy(z, hi_fmt="mxfp8_e4m3_1x32", valid_2d=v2)
    mag_e = g58.tile_l2_energy_from_pair(z, v2)
    dgram_t = torch.rand(vt.shape, generator=g) * 0.2
    tmask, tfrac, smeta = g58.select_trunk_spatial_tiles(
        "dgram12_union_res", valid_tiles=vt, dgram_tile_max=dgram_t, res_tile_energy=res_e
    )
    a2d = g51.expand_tile_mask(tmask, 48, v2, g58.DEFAULT_TILE_SIZE)
    zh, zl, hr, lr = split_mantissa_sub_ef_fixed_mask_z(
        z, None, hi_fmt="mxfp8_e4m3_1x32", lo_fmt="int4_1x32", valid_2d=v2, active_2d=a2d
    )
    _, _, hr2, lr2 = split_mantissa_sub_ef_fixed_mask_z(
        zh, zl, hi_fmt="mxfp8_e4m3_1x32", lo_fmt="int4_1x32", valid_2d=v2, active_2d=a2d
    )
    trig = g58.adaptive_trunk_should_enable_ef({1: 0.157, 2: 0.095, 3: 0.060}, 4)
    fit = g58.fit_power_law([918, 1872, 3708], [0.247, 0.119, 0.061])
    payload = {
        "gate": f"gate58_{args.part}_trunk",
        "mode": "dry-run",
        "commit": commit,
        "thread_audit": g58.thread_audit(),
        "dry": {
            "no_ef_rel_l2": round(no_ef_rel, 5),
            "sub_ef_step1_hi_lo": [round(hr, 5), round(lr, 5)],
            "sub_ef_step2_hi_lo": [round(hr2, 5), round(lr2, 5)],
            "spatial_frac": round(tfrac, 5),
            "spatial_meta": smeta,
            "mag_energy_sum": round(float(mag_e.sum().item()), 2),
            "adaptive_trigger_l1_pass4": {"enable": trig[0], "rho": trig[1], "reason": trig[2]},
            "power_law_fit": fit,
        },
    }
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[Gate 58-{args.part} dry-run] ok -> {args.out_json}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--part", choices=("a1", "b1", "b2"), required=True)
    ap.add_argument("--mode", choices=("run", "dry-run"), default="run")
    ap.add_argument("--data", type=Path, default=Path("/mnt/fuse4_data/tae"))
    ap.add_argument("--weights", type=Path, default=Path("/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst"))
    ap.add_argument("--monlib", type=Path, default=Path("/mnt/fuse4_data/tae/runs/output/bf16_pair_016_geometry/monomers"))
    ap.add_argument("--monlib-sha256", default="5d8548eb9ad8d57650044c1a2b907ba918d87b06b0b75fb9de37cd24bd4c8e9c")
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--targets", type=str, default=None)
    ap.add_argument("--drift-targets", type=str, default=DEFAULT_A1_DRIFT_TARGETS)
    ap.add_argument("--arms", type=str, default=None)
    ap.add_argument("--matched-frac", type=float, default=None)
    ap.add_argument("--b1-json", type=Path, default=None)
    ap.add_argument("--include-9lay", action="store_true")
    ap.add_argument("--long-wall-guard-s", type=float, default=2700.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--num-recycles", type=int, default=10)
    ap.add_argument("--num-samples", type=int, default=5)
    ap.add_argument("--num-steps", type=int, default=200)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/gate58_trunk"))
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--unclean", action="store_true")
    args = ap.parse_args(argv)

    if args.targets is None:
        args.targets = DEFAULT_A1_TARGETS if args.part == "a1" else DEFAULT_B_TARGETS

    commit, dirty = _repo_clean_state()
    if args.mode == "dry-run":
        return run_dry(args, commit)
    if dirty and not args.unclean:
        raise SystemExit(f"refusing dirty repo at {commit}; commit cleanly or pass --unclean")

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    payload: dict = {
        "gate": f"gate58_{args.part}_trunk",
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
    }

    t_load = time.perf_counter()
    params = load_official_params(args.weights).to(device=device)
    print(f"[Gate 58-{args.part.upper()}] loaded AF3 weights in {time.perf_counter() - t_load:.2f}s", flush=True)
    fast_pol = FastPolicy(dtype=torch.bfloat16, backend="triton")
    model = Model(params, config=OfficialAF3Config(), policy=PrecisionPolicy("official"), fast_policy=fast_pol)
    base_ops = model.trunk_ops

    if args.part == "a1":
        run_part_a1(args, model, base_ops, fast_pol, payload)
    else:
        run_part_b(args.part, args, model, base_ops, fast_pol, payload)

    print(f"\n=== Gate 58-{args.part.upper()} DONE: wrote {args.out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
