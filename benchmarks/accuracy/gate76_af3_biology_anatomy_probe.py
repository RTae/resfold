"""Gate 76: AF3-Native Biological & Geometric 4-Bit Error Anatomy + Causal Perturbation Study.

Standalone discovery and causal-falsification harness without editing ``src/`` or any tracked file.
Tests four AF3-native biological and geometric hypotheses across AlphaFold 3 (48 blocks, 11 passes)
and Boltz-2 (64 blocks, 4 passes):

  - Hypothesis A: 3D physical contact, inter-chain interface, and ligand-pocket sparsity
    (``D_3d < 8 A`` / ``< 12 A`` scattered off-diagonal in 1D sequence vs ``>= 16 A`` distant bulk).
  - Hypothesis B: Low-rank global geometry and geometry-locked non-zero means
    (``gamma_c = |mu_c| / sigma_c`` and 2D row/col ANOVA energy) of ``Z``, ``pair_bias``,
    and 4-bit residuals ``R = X - Q4(X)``.
  - Hypothesis C: Biomolecular region heterogeneity (structured core ``pLDDT >= 70`` vs
    disordered loops ``pLDDT < 50``), coarse-to-fine 48/64-block refinement trajectory,
    and cross-recycle stability (recycle 0 vs final recycle).
  - Hypothesis D: Triangle-relay contact hubs ``deg(k) = sum_j P_contact(k, j)`` concentrating
    ``TriMul`` contraction-axis ``k`` and ``TriAttn`` key-axis ``k`` sensitivity on top-20% hubs.

Stages:
  - ``--dry``: fast CPU self-check verifying patches, bucketing, SVD/mean math, and verdicts.
  - ``--stage check``: lightweight GPU smoke check (1 recycle, 1 sample, 20 steps).
  - ``--stage anatomy``: Stage 1 error anatomy (Modules A, B, C + biochemical indicators) across 8 blocks + trajectory.
  - ``--stage causal``: Stage 2a 18-arm full-stack causal replay across ``--scopes`` with matched controls.
  - ``--stage all``: Stage 1 ``anatomy`` + Stage 2a ``causal`` + summary JSON and Markdown report.
  - ``--stage l3``: Stage 2b full E2E diffusion + BioIR/USalign/DockQ/CCP4 scoring on ``--l3-arms``.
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
import subprocess  # noqa: E402
import time  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as gate70  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import (  # noqa: E402
    SUPPORTED_MODELS,
    _patched_attrs,
    _project_trimul_slices,
    _query_gpu_stats,
    _trimul_epilogue,
    quant_nvfp4,
)
from benchmarks.accuracy.gate66_channel_rotation_z_probe import _rel_rmse  # noqa: E402
from benchmarks.accuracy.gate67_geodec_discovery_probe import (  # noqa: E402
    DEFAULT_AF3_RECYCLES,
    DEFAULT_BOLTZ2_RECYCLES,
)
from benchmarks.accuracy.gate68_diag_compute_and_chain_probe import (  # noqa: E402
    _score_contact_jaccard,
)
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels.constants import ADDITIVE_MASK_VALUE, FLOAT32_MIN  # noqa: E402
from src.kernels.flash_attention import flash_attention  # noqa: E402
from src.kernels.fused_linear import gated_projection, layer_norm_linear  # noqa: E402
from src.kernels.primitives import gated_linear_unit, layer_norm, linear  # noqa: E402
from src.kernels.triangle_multiplication import (  # noqa: E402
    TriangleMultiplicationStages,
    TriangleMultiplicationWeights,
)
from src.models.af3 import heads as af3_heads  # noqa: E402
from src.models.af3.features import GatherInfo, convert  # noqa: E402
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.model import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.boltz2 import compact as boltz2_compact  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import embedders as boltz2_embedders  # noqa: E402
from src.models.boltz2 import heads as boltz2_heads  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.ops.triangle import TriangleAttentionBands  # noqa: E402
from src.ops.weights import TriangleAttentionWeights  # noqa: E402
from src.runtime.allocator import allocator_in_effect  # noqa: E402
from src.runtime.legacy.offload_list import parse as parse_offload  # noqa: E402
from src.runtime.memory import close_pair, restore_pair  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402
from tools.official_baseline._common import timing_summary  # noqa: E402

GIB = gate70.GIB
MAIN_TRUNK_MIN_BLOCKS = gate70.MAIN_TRUNK_MIN_BLOCKS
VALID_SCOPES: tuple[str, ...] = ("z_storage", "compute_nvfp4", "joint")
VALID_STAGES: tuple[str, ...] = ("check", "anatomy", "causal", "all", "l3")
SVD_RANKS: tuple[int, ...] = (4, 8, 16, 32, 64)
PEEL_RANKS: tuple[int, ...] = (8, 16, 32, 64)

BUCKET_NAMES: tuple[str, ...] = (
    "seq_diag",
    "local_seq_band",
    "tertiary_contact_8A",
    "inter_chain_interface_8A",
    "near_range_8_16A",
    "distant_bulk_gt16A",
)
PLDDT_BUCKET_NAMES: tuple[str, ...] = ("core_core", "core_other", "disorder_disorder")


@dataclass(frozen=True)
class Gate76Arm:
    name: str
    # mask_kind: none, diag, contact_8A, contact_12A, random_12A, inv_dist_12A,
    # core, inv_disorder, hub_k20, random_k20, inv_k20
    mask_kind: str = "none"
    use_mean: bool = False
    rank: int = 0
    block_schedule: str = "all"  # all, exact_all, late_20pct, early_20pct
    is_positive_control: bool = False


CAUSAL_ARMS: tuple[Gate76Arm, ...] = (
    Gate76Arm("ctrl_bf16", block_schedule="exact_all"),
    Gate76Arm("pos_ctrl_nvfp4_all", is_positive_control=True),
    Gate76Arm("baseline_diag_only", mask_kind="diag"),
    Gate76Arm("h_a_3d_contact_8A", mask_kind="contact_8A"),
    Gate76Arm("h_a_3d_contact_12A", mask_kind="contact_12A"),
    Gate76Arm("h_a_ctrl_random_match", mask_kind="random_12A"),
    Gate76Arm("h_a_ctrl_inverted_distant", mask_kind="inv_dist_12A"),
    Gate76Arm("h_b_mean_centered", use_mean=True),
    Gate76Arm("h_b_lowrank_r16", use_mean=True, rank=16),
    Gate76Arm("h_b_lowrank_r32", use_mean=True, rank=32),
    Gate76Arm("h_c_structured_core", mask_kind="core"),
    Gate76Arm("h_c_ctrl_inverted_disorder", mask_kind="inv_disorder"),
    Gate76Arm("h_c_late_blocks_20pct", block_schedule="late_20pct"),
    Gate76Arm("h_c_ctrl_early_blocks_20pct", block_schedule="early_20pct"),
    Gate76Arm("h_ab_contact12A_plus_mean_r16", mask_kind="contact_12A", use_mean=True, rank=16),
    Gate76Arm("h_d_relay_hubs_k20", mask_kind="hub_k20"),
    Gate76Arm("h_d_ctrl_random_k20", mask_kind="random_k20"),
    Gate76Arm("h_d_ctrl_inverted_k20", mask_kind="inv_k20"),
)
CAUSAL_ARM_MAP: dict[str, Gate76Arm] = {a.name: a for a in CAUSAL_ARMS}
HUB_K_MASK_KINDS: frozenset[str] = frozenset({"hub_k20", "random_k20", "inv_k20"})


def sampled_blocks_8(n_blocks: int) -> list[int]:
    """Return 8 canonical sampled block indices (`[0,7,15,23,31,39,45,47]` for 48-block AF3)."""
    if n_blocks <= 8:
        return list(range(n_blocks))
    if n_blocks == 48:
        return [0, 7, 15, 23, 31, 39, 45, 47]
    fracs = (0.0, 7.0 / 47.0, 15.0 / 47.0, 23.0 / 47.0, 31.0 / 47.0, 39.0 / 47.0, 45.0 / 47.0, 1.0)
    return sorted({int(round(f * (n_blocks - 1))) for f in fracs})


def is_exact_block(arm: Gate76Arm, block_idx: int, n_blocks: int) -> bool:
    """Whether ``block_idx`` runs in exact BF16 under ``arm``."""
    if arm.block_schedule == "exact_all":
        return True
    if arm.block_schedule == "all":
        return False
    k20 = max(1, int(round(0.20 * n_blocks)))
    if arm.block_schedule == "late_20pct":
        return block_idx >= (n_blocks - k20)
    if arm.block_schedule == "early_20pct":
        return block_idx < k20
    raise ValueError(f"unknown block_schedule {arm.block_schedule!r}")


# ------------------------------------------------------------------ Biological Labels & Buckets


@dataclass
class BioLabels:
    model: str
    n_full: int
    n_valid: int
    valid_idx: torch.Tensor  # [N_v] long CPU
    asym_v: torch.Tensor  # [N_v] long CPU
    d3d: torch.Tensor  # [N_v, N_v] float32 CPU
    plddt_v: torch.Tensor  # [N_v] float32 CPU in [0, 100]
    is_ligand: torch.Tensor  # [N_v] bool CPU
    is_nucleic: torch.Tensor  # [N_v] bool CPU
    distance_source: str
    plddt_source: str
    top_sample_index: int
    composition: dict[str, Any]
    buckets_6: dict[str, torch.Tensor]  # each [N_v, N_v] bool CPU
    ligand_pocket_8A: torch.Tensor  # [N_v, N_v] bool CPU
    plddt_buckets: dict[str, torch.Tensor]  # each [N_v, N_v] bool CPU
    contact_deg_v: torch.Tensor  # [N_v] float32 CPU: deg(k) = sum_j P_contact(k, j)
    contact_deg_source: str
    msa_entropy_v: torch.Tensor | None = None  # [N_v] float32 CPU
    msa_gap_frac_v: torch.Tensor | None = None  # [N_v] float32 CPU
    msa_profile_available: bool = False

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": self.model,
                "n_full": self.n_full,
                "valid_idx": self.valid_idx.cpu(),
                "asym_v": self.asym_v.cpu(),
                "d3d": self.d3d.cpu(),
                "plddt_v": self.plddt_v.cpu(),
                "is_ligand": self.is_ligand.cpu(),
                "is_nucleic": self.is_nucleic.cpu(),
                "distance_source": self.distance_source,
                "plddt_source": self.plddt_source,
                "top_sample_index": self.top_sample_index,
                "contact_deg_v": self.contact_deg_v.cpu(),
                "contact_deg_source": self.contact_deg_source,
                "msa_entropy_v": None if self.msa_entropy_v is None else self.msa_entropy_v.cpu(),
                "msa_gap_frac_v": None if self.msa_gap_frac_v is None else self.msa_gap_frac_v.cpu(),
                "msa_profile_available": bool(self.msa_profile_available),
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> BioLabels:
        d = torch.load(path, map_location="cpu", weights_only=True)
        return build_bio_labels_from_tensors(
            model=str(d["model"]),
            n_full=int(d["n_full"]),
            valid_idx=d["valid_idx"],
            asym_v=d["asym_v"],
            d3d=d["d3d"],
            plddt_v=d["plddt_v"],
            is_ligand=d["is_ligand"],
            is_nucleic=d["is_nucleic"],
            distance_source=str(d["distance_source"]),
            plddt_source=str(d["plddt_source"]),
            top_sample_index=int(d["top_sample_index"]),
            contact_deg_v=d.get("contact_deg_v"),
            contact_deg_source=d.get("contact_deg_source"),
            msa_entropy_v=d.get("msa_entropy_v"),
            msa_gap_frac_v=d.get("msa_gap_frac_v"),
            msa_profile_available=bool(d.get("msa_profile_available", False)),
        )


def extract_msa_conservation(
    model_name: str,
    batch: Mapping[str, torch.Tensor],
    valid_idx: torch.Tensor,
) -> tuple[torch.Tensor | None, torch.Tensor | None, bool]:
    """Extract per-token MSA profile Shannon entropy (nats) and gap fraction at ``t = 0`` (zero trunk FLOPs)."""
    raw = batch.get("msa_profile")
    if raw is None:
        raw = batch.get("profile")
    if raw is None or not isinstance(raw, torch.Tensor):
        return None, None, False
    prof = raw.detach().cpu().float()
    if prof.ndim == 3 and prof.shape[0] == 1:
        prof = prof[0]
    if prof.ndim != 2 or prof.shape[1] == 0:
        return None, None, False
    vi = valid_idx.detach().cpu().long()
    if int(vi.numel()) == 0 or int(vi.max().item()) >= int(prof.shape[0]):
        return None, None, False
    pv = prof[vi].clamp_min(0.0)
    row_sum = pv.sum(dim=-1, keepdim=True)
    has_mass = row_sum.squeeze(-1) > 1e-12
    probs = torch.where(has_mass[:, None], pv / row_sum.clamp_min(1e-12), torch.zeros_like(pv))
    log_p = torch.where(probs > 1e-12, probs.clamp_min(1e-12).log(), torch.zeros_like(probs))
    ent = (-(probs * log_p).sum(dim=-1)).clamp_min(0.0)
    k_cls = int(probs.shape[-1])
    if model_name == "af3":
        # AF3 POLYMER_TYPES_NUM_WITH_UNKNOWN_AND_GAP=31: 0..19 AA, 20 UNK, 21 GAP, 22..30 nucleic.
        gap_idx = 21 if k_cls > 21 else k_cls - 1
    elif model_name == "boltz2":
        # Boltz-2 const.tokens (33): 0 <pad>, 1 "-" (GAP), 2..21 AA, 22 UNK, 23..32 nucleic.
        gap_idx = 1 if k_cls > 1 else k_cls - 1
    else:
        gap_idx = k_cls - 1
    gap_frac = probs[:, gap_idx].clamp(0.0, 1.0)
    return ent, gap_frac, True


def normalize_plddt_0_100(raw_plddt: torch.Tensor, model_name: str) -> torch.Tensor:
    """Normalize per-token pLDDT strictly onto ``[0.0, 100.0]`` with explicit model-scale assertions."""
    vals = raw_plddt.detach().cpu().float()
    if vals.numel() == 0:
        return vals
    if not bool(torch.isfinite(vals).all().item()):
        raise ValueError(f"{model_name}: non-finite pLDDT values encountered")
    lo, hi = float(vals.min().item()), float(vals.max().item())
    if model_name == "boltz2":
        # Boltz-2 ConfidenceHeads uses aggregated_metric(..., end=1.0) -> [0, 1].
        if lo < -1e-3 or hi > 1.0 + 1e-3:
            raise ValueError(f"boltz2 pLDDT expected in [0, 1], got [{lo:.4f}, {hi:.4f}]")
        vals = vals * 100.0
    elif model_name == "af3":
        # AF3 ConfidenceHead multiplies by PLDDT_SCALE = 100.0 -> [0, 100].
        if lo < -0.5 or hi > 100.5:
            raise ValueError(f"af3 pLDDT expected in [0, 100], got [{lo:.4f}, {hi:.4f}]")
        if hi <= 1.0 + 1e-4 and hi > 0.0:
            raise ValueError(f"af3 pLDDT looks unscaled in [0, 1] (max={hi:.4f}); expected 0..100")
    else:
        if lo < -0.5 or hi > 100.5:
            raise ValueError(f"{model_name} pLDDT out of range [{lo:.4f}, {hi:.4f}]")
        if hi <= 1.0 + 1e-3:
            vals = vals * 100.0
    return vals.clamp(0.0, 100.0)


def build_six_buckets(d3d: torch.Tensor, asym_v: torch.Tensor) -> dict[str, torch.Tensor]:
    """Partition valid ``(i, j)`` pairs into 6 strictly mutually exclusive buckets summing to 100.0%."""
    n_v = int(d3d.shape[0])
    idx = torch.arange(n_v, device=d3d.device)
    seq_dist = (idx[:, None] - idx[None, :]).abs()
    same_chain = asym_v[:, None] == asym_v[None, :]

    b_diag = seq_dist <= 1
    rem = ~b_diag
    b_local = rem & same_chain & (seq_dist >= 2) & (seq_dist <= 8)
    rem = rem & (~b_local)
    b_tert = rem & same_chain & (d3d < 8.0)
    rem = rem & (~b_tert)
    b_inter = rem & (~same_chain) & (d3d < 8.0)
    rem = rem & (~b_inter)
    b_near = rem & (d3d < 16.0)
    b_dist = rem & (~b_near)

    buckets = {
        "seq_diag": b_diag,
        "local_seq_band": b_local,
        "tertiary_contact_8A": b_tert,
        "inter_chain_interface_8A": b_inter,
        "near_range_8_16A": b_near,
        "distant_bulk_gt16A": b_dist,
    }
    count_sum = sum(m.to(torch.int32) for m in buckets.values())
    if not bool((count_sum == 1).all().item()):
        raise AssertionError("6-bucket biological partition failed exclusivity or completeness")
    return buckets


def build_plddt_buckets(plddt_v: torch.Tensor) -> dict[str, torch.Tensor]:
    """Partition valid ``(i, j)`` pairs into 3 mutually exclusive pLDDT buckets summing to 100.0%."""
    core_tok = plddt_v >= 70.0
    dis_tok = plddt_v < 50.0
    core_core = core_tok[:, None] & core_tok[None, :]
    dis_dis = dis_tok[:, None] & dis_tok[None, :]
    core_other = (~core_core) & (~dis_dis)
    buckets = {
        "core_core": core_core,
        "core_other": core_other,
        "disorder_disorder": dis_dis,
    }
    count_sum = sum(m.to(torch.int32) for m in buckets.values())
    if not bool((count_sum == 1).all().item()):
        raise AssertionError("pLDDT 3-bucket partition failed exclusivity or completeness")
    return buckets


def build_bio_labels_from_tensors(
    *,
    model: str,
    n_full: int,
    valid_idx: torch.Tensor,
    asym_v: torch.Tensor,
    d3d: torch.Tensor,
    plddt_v: torch.Tensor,
    is_ligand: torch.Tensor,
    is_nucleic: torch.Tensor,
    distance_source: str,
    plddt_source: str,
    top_sample_index: int = 0,
    contact_probs_v: torch.Tensor | None = None,
    contact_deg_v: torch.Tensor | None = None,
    contact_deg_source: str | None = None,
    msa_entropy_v: torch.Tensor | None = None,
    msa_gap_frac_v: torch.Tensor | None = None,
    msa_profile_available: bool = False,
) -> BioLabels:
    """Build validated ``BioLabels`` with composition stats, contact degree ``deg(k)``, and exact partitions."""
    valid_idx = valid_idx.detach().cpu().long().reshape(-1)
    asym_v = asym_v.detach().cpu().long().reshape(-1)
    d3d = d3d.detach().cpu().float()
    plddt_v = plddt_v.detach().cpu().float().reshape(-1)
    is_ligand = is_ligand.detach().cpu().bool().reshape(-1)
    is_nucleic = is_nucleic.detach().cpu().bool().reshape(-1)
    n_v = int(valid_idx.numel())
    if d3d.shape != (n_v, n_v) or plddt_v.numel() != n_v or asym_v.numel() != n_v:
        raise ValueError(f"inconsistent BioLabels shapes: n_v={n_v}, d3d={tuple(d3d.shape)}")
    if not bool(torch.isfinite(d3d).all().item()):
        raise ValueError("non-finite values in D_3d distance matrix")

    if contact_deg_v is not None:
        deg_v = contact_deg_v.detach().cpu().float().reshape(-1)
        deg_src = str(contact_deg_source or "provided_contact_deg")
    elif contact_probs_v is not None:
        deg_v = contact_probs_v.detach().cpu().float().sum(dim=1)
        deg_src = "distogram_p_contact_8A"
    else:
        deg_v = (d3d < 8.0).float().sum(dim=1)
        deg_src = "d3d_lt_8A"
    if deg_v.numel() != n_v:
        raise ValueError(f"inconsistent contact_deg_v length {deg_v.numel()} vs n_v={n_v}")

    msa_ent_out = msa_entropy_v.detach().cpu().float().reshape(-1) if msa_entropy_v is not None else None
    msa_gap_out = msa_gap_frac_v.detach().cpu().float().reshape(-1) if msa_gap_frac_v is not None else None
    msa_avail = bool(
        msa_profile_available
        and msa_ent_out is not None
        and msa_gap_out is not None
        and msa_ent_out.numel() == n_v
        and msa_gap_out.numel() == n_v
    )

    same_chain = asym_v[:, None] == asym_v[None, :]
    inter = ~same_chain
    idx = torch.arange(n_v)
    seq_dist = (idx[:, None] - idx[None, :]).abs()
    buckets_6 = build_six_buckets(d3d, asym_v)
    plddt_buckets = build_plddt_buckets(plddt_v)
    ligand_pocket_8A = (is_ligand[:, None] | is_ligand[None, :]) & (d3d < 8.0)

    def _frac(mask: torch.Tensor) -> float:
        return round(float(mask.float().mean().item()), 6) if mask.numel() else 0.0

    core_frac = _frac(plddt_v >= 70.0)
    mid_frac = _frac((plddt_v >= 50.0) & (plddt_v < 70.0))
    dis_frac = _frac(plddt_v < 50.0)
    inter_c8_frac = _frac(inter & (d3d < 8.0))
    inter_c12_frac = _frac(inter & (d3d < 12.0))

    composition = {
        "N_valid": n_v,
        "N_full": int(n_full),
        "num_chains": int(torch.unique(asym_v).numel()) if n_v > 0 else 0,
        "intra_chain_frac": _frac(same_chain),
        "inter_chain_frac": _frac(inter),
        "ligand_token_frac": _frac(is_ligand),
        "nucleic_token_frac": _frac(is_nucleic),
        "clash_wall_lt5A_frac": _frac(d3d < 5.0),
        "clash_wall_lt5A_off_diag_frac": _frac((d3d < 5.0) & (seq_dist > 1)),
        "range_5_12A_frac": _frac((d3d >= 5.0) & (d3d < 12.0)),
        "contact_8A_frac": _frac(d3d < 8.0),
        "contact_12A_frac": _frac(d3d < 12.0),
        "inter_contact_8A_frac": inter_c8_frac,
        "inter_contact_12A_frac": inter_c12_frac,
        "ligand_pocket_8A_frac": _frac(ligand_pocket_8A),
        "plddt_core_ge70_frac": core_frac,
        "plddt_mid_50_70_frac": mid_frac,
        "plddt_disorder_lt50_frac": dis_frac,
        "disorder_underpowered": bool(dis_frac < 0.02),
        "interface_underpowered": bool(inter_c8_frac < 0.001),
        "contact_deg_source": deg_src,
        "contact_deg_median": round(float(deg_v.median().item()), 3) if n_v > 0 else 0.0,
        "msa_profile_available": msa_avail,
        "distance_source": distance_source,
        "plddt_source": plddt_source,
        "top_sample_index": int(top_sample_index),
        "bucket_area_fracs": {k: _frac(v) for k, v in buckets_6.items()},
        "plddt_bucket_area_fracs": {k: _frac(v) for k, v in plddt_buckets.items()},
    }
    return BioLabels(
        model=model,
        n_full=int(n_full),
        n_valid=n_v,
        valid_idx=valid_idx,
        asym_v=asym_v,
        d3d=d3d,
        plddt_v=plddt_v,
        is_ligand=is_ligand,
        is_nucleic=is_nucleic,
        distance_source=distance_source,
        plddt_source=plddt_source,
        top_sample_index=int(top_sample_index),
        composition=composition,
        buckets_6=buckets_6,
        ligand_pocket_8A=ligand_pocket_8A,
        plddt_buckets=plddt_buckets,
        contact_deg_v=deg_v,
        contact_deg_source=deg_src,
        msa_entropy_v=msa_ent_out if msa_avail else None,
        msa_gap_frac_v=msa_gap_out if msa_avail else None,
        msa_profile_available=msa_avail,
    )


def extract_bio_labels(
    model_name: str,
    batch: Mapping[str, torch.Tensor],
    out: Mapping[str, Any],
    *,
    contact_probs_v: torch.Tensor | None = None,
) -> BioLabels:
    """Extract representative-atom ``D_3d``, normalized ``pLDDT`` (0..100), MSA conservation, and contact degree."""
    if model_name == "af3":
        seq_mask = batch["seq_mask"].reshape(-1).bool()
        n_full = int(seq_mask.numel())
        valid_idx = seq_mask.nonzero(as_tuple=False).squeeze(-1).cpu()
        asym_v = batch["asym_id"].reshape(-1).cpu()[valid_idx].long()
        msa_ent, msa_gap, msa_avail = extract_msa_conservation("af3", batch, valid_idx)

        atom_pos_all = out["diffusion_samples"]["atom_positions"]  # [S, N, 24, 3]
        ranks = out.get("ranking_confidence")
        top_s = int(torch.argmax(ranks.reshape(-1)).item()) if ranks is not None else 0
        pos_top = atom_pos_all[top_s].detach().cpu().float()  # [N, 24, 3]
        atom_mask = batch["pred_dense_atom_mask"].detach().cpu().bool()  # [N, 24]
        atom_counts = atom_mask.sum(dim=-1).clamp_min(1).float()
        centroid_xyz = (pos_top * atom_mask.unsqueeze(-1).float()).sum(dim=-2) / atom_counts.unsqueeze(-1)

        if "token_atoms_to_pseudo_beta:gather_idxs" in batch:
            pb_gather = GatherInfo.from_batch(batch, "token_atoms_to_pseudo_beta").to("cpu")
            rep_xyz = convert(pb_gather, pos_top, layout_axes=(-3, -2)).float()
            pb_ok = pb_gather.gather_mask.bool()
            if bool(pb_ok[valid_idx].all().item()):
                dist_src = "af3_token_atoms_to_pseudo_beta"
            else:
                rep_xyz = torch.where(pb_ok.unsqueeze(-1), rep_xyz, centroid_xyz)
                dist_src = "af3_token_atoms_to_pseudo_beta+atom_centroid_fallback"
        else:
            rep_xyz = centroid_xyz
            dist_src = "af3_atom_centroid"

        raw_plddt = out["predicted_lddt"][top_s].detach().cpu().float()
        if raw_plddt.ndim == 2:
            plddt_tok = (raw_plddt * atom_mask.float()).sum(dim=-1) / atom_counts
            plddt_src = "af3_predicted_lddt_atom_mean_0_100"
        else:
            plddt_tok = raw_plddt.reshape(-1)
            plddt_src = "af3_predicted_lddt_token_0_100"
        plddt_v = normalize_plddt_0_100(plddt_tok[valid_idx], "af3")

        aatype = batch["aatype"].detach().cpu().long().reshape(-1)
        if "is_rna" in batch or "is_dna" in batch:
            is_nuc_full = batch.get("is_rna", torch.zeros_like(aatype)).detach().cpu().bool().reshape(-1) | batch.get(
                "is_dna", torch.zeros_like(aatype)
            ).detach().cpu().bool().reshape(-1)
        else:
            is_nuc_full = (aatype >= 22) & (aatype <= 29)

        if "is_ligand" in batch:
            is_lig_full = batch["is_ligand"].detach().cpu().bool().reshape(-1)
        else:
            # In official AF3 featurization every standard AA/nucleotide has >= 4 heavy atoms,
            # while atomized non-polymer ligands/ions have 1 atom per token (aatype 20/21 or ~frames_mask).
            one_atom = atom_mask.sum(dim=-1) == 1
            non_std_aa = (aatype == 20) | (aatype == 21) | (aatype >= 30)
            if "frames_mask" in batch:
                no_frame = ~batch["frames_mask"].detach().cpu().bool().reshape(-1)
                is_lig_full = one_atom & (non_std_aa | no_frame)
            else:
                is_lig_full = one_atom & non_std_aa

        rep_v = rep_xyz[valid_idx]
        d3d = torch.cdist(rep_v, rep_v)
        return build_bio_labels_from_tensors(
            model="af3",
            n_full=n_full,
            valid_idx=valid_idx,
            asym_v=asym_v,
            d3d=d3d,
            plddt_v=plddt_v,
            is_ligand=is_lig_full[valid_idx],
            is_nucleic=is_nuc_full[valid_idx],
            distance_source=dist_src,
            plddt_source=plddt_src,
            top_sample_index=top_s,
            contact_probs_v=contact_probs_v,
            msa_entropy_v=msa_ent,
            msa_gap_frac_v=msa_gap,
            msa_profile_available=msa_avail,
        )

    if model_name == "boltz2":
        tok_mask = batch["token_pad_mask"][0].reshape(-1).bool()
        n_full = int(tok_mask.numel())
        valid_idx = tok_mask.nonzero(as_tuple=False).squeeze(-1).cpu()
        asym_v = batch["asym_id"][0].reshape(-1).cpu()[valid_idx].long()
        msa_ent, msa_gap, msa_avail = extract_msa_conservation("boltz2", batch, valid_idx)

        coords_all = out["sample_atom_coords"]  # [S, A, 3]
        ranks = out.get("confidence_score")
        top_s = int(torch.argmax(ranks.reshape(-1)).item()) if ranks is not None else 0
        pos_top = coords_all[top_s : top_s + 1].detach().float()
        rep_xyz = boltz2_compact.gather_rep_atoms(batch, pos_top)[0].detach().cpu().float()
        dist_src = "boltz2_token_to_rep_atom_idx" if "token_to_rep_atom_idx" in batch else "boltz2_token_to_rep_atom"

        raw_plddt = out["plddt"][top_s].detach().cpu().float().reshape(-1)
        plddt_v = normalize_plddt_0_100(raw_plddt[valid_idx], "boltz2")
        plddt_src = "boltz2_plddt_scaled_x100"

        mol_type = batch["mol_type"][0].detach().cpu().long().reshape(-1)
        is_lig_full = mol_type == boltz2_heads.NONPOLYMER  # 3
        is_nuc_full = (mol_type == 1) | (mol_type == 2)  # DNA=1, RNA=2

        rep_v = rep_xyz[valid_idx]
        d3d = torch.cdist(rep_v, rep_v)
        return build_bio_labels_from_tensors(
            model="boltz2",
            n_full=n_full,
            valid_idx=valid_idx,
            asym_v=asym_v,
            d3d=d3d,
            plddt_v=plddt_v,
            is_ligand=is_lig_full[valid_idx],
            is_nucleic=is_nuc_full[valid_idx],
            distance_source=dist_src,
            plddt_source=plddt_src,
            top_sample_index=top_s,
            contact_probs_v=contact_probs_v,
            msa_entropy_v=msa_ent,
            msa_gap_frac_v=msa_gap,
            msa_profile_available=msa_avail,
        )

    raise ValueError(f"unsupported model {model_name!r}")


def _select_symmetric_off_diag_pairs(
    k_off: int,
    n_v: int,
    *,
    diag: torch.Tensor,
    scores_2d: torch.Tensor | None = None,
    largest: bool = True,
    seed: int | None = None,
) -> torch.Tensor:
    """Build a symmetric ``[N_v, N_v]`` mask containing ``diag`` plus exact ``k_off`` off-diagonal entries."""
    out = diag.clone()
    if k_off <= 0 or n_v <= 2:
        return out
    idx = torch.arange(n_v)
    upper_off = (idx[None, :] - idx[:, None]) > 1  # strictly upper triangle, j - i > 1
    ui, uj = upper_off.nonzero(as_tuple=True)
    n_up = int(ui.numel())
    if n_up == 0:
        return out
    k_pairs = min(k_off // 2, n_up)
    if k_pairs > 0:
        if scores_2d is None:
            assert seed is not None
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            sel = torch.randperm(n_up, generator=gen)[:k_pairs]
        else:
            s_up = scores_2d[ui, uj]
            sel = torch.topk(s_up, k_pairs, largest=largest, sorted=False).indices
        out[ui[sel], uj[sel]] = True
        out[uj[sel], ui[sel]] = True
    # Defensive fallback if a caller passed an odd off-diagonal target count from an asymmetric matrix.
    rem_need = k_off - int((out & (~diag)).sum().item())
    if rem_need > 0:
        avail = ((~out) & (~diag)).reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        if avail.numel() > 0:
            take = min(rem_need, int(avail.numel()))
            out.reshape(-1)[avail[:take]] = True
    return out


def build_arm_protect_masks(
    arm_name: str,
    bio: BioLabels,
    *,
    seed: int = 1,
) -> tuple[torch.Tensor | None, torch.Tensor | None, int | None]:
    """Return ``(prot_2d_v [N_v, N_v] | None, prot_k_v [N_v] | None, mask_seed | None)`` for a Gate 76 arm.

    For Hypothesis D (``hub_k20`` / ``random_k20`` / ``inv_k20``):
      - ``prot_2d_v`` protects ``diag`` plus rows/cols of the selected top/random/bottom 10% hub residues
        (``~19%`` pair area for ``z_storage`` scope);
      - ``prot_k_v`` protects the selected 20% relay residues ``k`` along ``TriMul``'s contraction axis ``k``
        and ``TriAttn``'s key axis ``k`` (plus ``|i-j| <= 1`` diag band).
    """
    arm = CAUSAL_ARM_MAP[arm_name]
    if arm.mask_kind == "none":
        return None, None, None
    n_v = bio.n_valid
    idx = torch.arange(n_v)
    diag = (idx[:, None] - idx[None, :]).abs() <= 1
    off_diag = ~diag

    if arm.mask_kind == "diag":
        return diag, None, None
    if arm.mask_kind == "contact_8A":
        return diag | (bio.d3d < 8.0), None, None
    if arm.mask_kind == "contact_12A":
        return diag | (bio.d3d < 12.0), None, None

    if arm.mask_kind in ("random_12A", "inv_dist_12A"):
        k_off = int(((bio.d3d < 12.0) & off_diag).sum().item())
        if arm.mask_kind == "random_12A":
            mask_seed = int(seed) * 10007 + 76
            m = _select_symmetric_off_diag_pairs(k_off, n_v, diag=diag, seed=mask_seed)
            return m, None, mask_seed
        # inv_dist_12A: exact k_off LARGEST D_3d off-diagonal pairs, symmetrized (i,j)+(j,i).
        m = _select_symmetric_off_diag_pairs(k_off, n_v, diag=diag, scores_2d=bio.d3d, largest=True)
        return m, None, None

    if arm.mask_kind == "core":
        core_tok = bio.plddt_v >= 70.0
        return diag | (core_tok[:, None] & core_tok[None, :]), None, None

    if arm.mask_kind == "inv_disorder":
        core_tok = bio.plddt_v >= 70.0
        k_off = int(((core_tok[:, None] & core_tok[None, :]) & off_diag).sum().item())
        score_2d = bio.plddt_v[:, None] + bio.plddt_v[None, :]
        m = _select_symmetric_off_diag_pairs(k_off, n_v, diag=diag, scores_2d=score_2d, largest=False)
        return m, None, None

    if arm.mask_kind in HUB_K_MASK_KINDS:
        k20 = max(1, min(n_v, int(round(0.20 * n_v)))) if n_v > 0 else 0
        k10 = max(1, min(n_v, int(round(0.10 * n_v)))) if n_v > 0 else 0
        tok_20 = torch.zeros(n_v, dtype=torch.bool)
        tok_10 = torch.zeros(n_v, dtype=torch.bool)
        mask_seed: int | None = None
        if n_v > 0:
            if arm.mask_kind == "hub_k20":
                order = torch.argsort(bio.contact_deg_v, descending=True, stable=True)
            elif arm.mask_kind == "inv_k20":
                order = torch.argsort(bio.contact_deg_v, descending=False, stable=True)
            else:
                mask_seed = int(seed) * 10007 + 760
                gen = torch.Generator(device="cpu").manual_seed(mask_seed)
                order = torch.randperm(n_v, generator=gen)
            tok_20[order[:k20]] = True
            tok_10[order[:k10]] = True
        prot_z = diag | tok_10[:, None] | tok_10[None, :]
        return prot_z, tok_20, mask_seed

    raise ValueError(f"unsupported mask_kind {arm.mask_kind!r}")


def build_arm_protect_mask(
    arm_name: str,
    bio: BioLabels,
    *,
    seed: int = 1,
) -> tuple[torch.Tensor | None, int | None]:
    """Return ``(protect_mask_v [N_v, N_v] bool | None, mask_seed | None)`` for a Gate 76 causal arm."""
    prot_v, _, mask_seed = build_arm_protect_masks(arm_name, bio, seed=seed)
    return prot_v, mask_seed


def expand_mask_to_full(mask_v: torch.Tensor | None, bio: BioLabels, device: torch.device) -> torch.Tensor | None:
    """Scatter ``[N_v, N_v]`` boolean mask onto ``[N_full, N_full]`` on ``device``."""
    if mask_v is None:
        return None
    full = torch.zeros((bio.n_full, bio.n_full), device=device, dtype=torch.bool)
    vi = bio.valid_idx.to(device=device)
    full[vi[:, None], vi[None, :]] = mask_v.to(device=device, dtype=torch.bool)
    return full


def expand_token_mask_to_full(tok_v: torch.Tensor | None, bio: BioLabels, device: torch.device) -> torch.Tensor | None:
    """Scatter 1D ``[N_v]`` boolean token mask onto ``[N_full]`` on ``device``."""
    if tok_v is None:
        return None
    full = torch.zeros((bio.n_full,), device=device, dtype=torch.bool)
    vi = bio.valid_idx.to(device=device)
    full[vi] = tok_v.to(device=device, dtype=torch.bool)
    return full


# ------------------------------------------------------------------ Math: Gamma, ANOVA 2D, SVD, Low-Rank Peeling


def compute_channel_gamma_and_anova_2d(
    x: torch.Tensor,
    *,
    chunk_rows: int = 128,
    return_means: bool = False,
) -> tuple[dict[str, Any], tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
    """Compute per-channel ``gamma_c = |mu_c|/(sigma_c + 1e-8)`` and exact 2D row+col ANOVA energy share.

    ``x`` has shape ``[M, N, C]`` over valid entries (no padding). Uses streaming row chunks so
    ``[4096, 4096, 128]`` never allocates an FP32 copy of the whole grid.
    """
    m, n, c = x.shape
    dev = x.device
    row_sum = torch.zeros((m, c), device=dev, dtype=torch.float64)
    col_sum = torch.zeros((n, c), device=dev, dtype=torch.float64)
    tot_sq = torch.zeros((c,), device=dev, dtype=torch.float64)

    for r0 in range(0, m, chunk_rows):
        r1 = min(r0 + chunk_rows, m)
        sub = x[r0:r1].float()
        row_sum[r0:r1] = sub.sum(dim=1, dtype=torch.float64)
        col_sum += sub.sum(dim=0, dtype=torch.float64)
        tot_sq += sub.square().sum(dim=(0, 1), dtype=torch.float64)

    mn = float(max(m * n, 1))
    mu_c = (row_sum.sum(dim=0) / mn).float()  # [C]
    var_c = (tot_sq / mn - mu_c.double().square()).clamp_min(0.0).float()
    sigma_c = var_c.sqrt()
    gamma_c = mu_c.abs() / (sigma_c + 1e-8)

    mu_row = (row_sum / float(max(n, 1))).float() - mu_c[None, :]  # [M, C]
    mu_col = (col_sum / float(max(m, 1))).float() - mu_c[None, :]  # [N, C]

    e_tot = max(float(tot_sq.sum().item()), 1e-30)
    e_global = float((mn * mu_c.double().square()).sum().item())
    e_row = float((float(n) * mu_row.double().square()).sum().item())
    e_col = float((float(m) * mu_col.double().square()).sum().item())
    e_add = min(e_tot, e_global + e_row + e_col)

    g_sorted = gamma_c.sort().values
    k_c = max(1, int(g_sorted.numel()))
    p50 = float(g_sorted[k_c // 2].item())
    p90 = float(g_sorted[min(k_c - 1, int(round(0.90 * (k_c - 1))))].item())
    g_max = float(g_sorted[-1].item())

    stats = {
        "channels": c,
        "gamma_median": round(p50, 4),
        "gamma_p90": round(p90, 4),
        "gamma_max": round(g_max, 4),
        "global_mean_energy_share": round(e_global / e_tot, 5),
        "row_mean_energy_share": round(e_row / e_tot, 5),
        "col_mean_energy_share": round(e_col / e_tot, 5),
        "row_col_mean_energy_share": round(e_add / e_tot, 5),
    }
    means = (mu_c, mu_row, mu_col) if return_means else None
    return stats, means


def _gram_spectrum_stats(eigvals: torch.Tensor, ranks: Sequence[int] = SVD_RANKS) -> dict[str, Any]:
    """Compute Roy-Vetterli singular-value effective rank, energy effective rank, and top-r cumulative energy."""
    ev = eigvals.detach().float().clamp_min(0.0)
    ev, _ = torch.sort(ev, descending=True)
    tot_e = float(ev.sum().item())
    if tot_e <= 1e-30:
        return {
            "effective_rank": 0.0,
            "effective_rank_energy": 0.0,
            "total_energy": 0.0,
            "cum_energy": {f"r{r}": 0.0 for r in ranks},
        }
    sv = ev.sqrt()
    p_sv = sv / sv.sum().clamp_min(1e-30)
    p_sv_pos = p_sv[p_sv > 1e-12]
    erank_sv = float(math.exp(-float((p_sv_pos * p_sv_pos.log()).sum().item())))

    p_en = ev / tot_e
    p_en_pos = p_en[p_en > 1e-12]
    erank_en = float(math.exp(-float((p_en_pos * p_en_pos.log()).sum().item())))

    csum = torch.cumsum(p_en, dim=0)
    cum = {f"r{r}": round(float(csum[min(r - 1, csum.numel() - 1)].item()), 5) for r in ranks}
    return {
        "effective_rank": round(erank_sv, 2),
        "effective_rank_energy": round(erank_en, 2),
        "total_energy": round(tot_e, 4),
        "cum_energy": cum,
    }


def spatial_gram_svd_3d(
    x: torch.Tensor,
    *,
    ranks: Sequence[int] = SVD_RANKS,
    col_chunk: int = 128,
    means: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    return_top_eigvecs: int = 0,
) -> tuple[dict[str, Any], torch.Tensor | None]:
    """Exact spatial Gram SVD ``G = M @ M^T`` in FP32 for ``[M, N, C]`` unfolded as ``[M, N*C]``."""
    m, n, c = x.shape
    dev = x.device
    gram = torch.zeros((m, m), device=dev, dtype=torch.float32)
    for j0 in range(0, n, col_chunk):
        j1 = min(j0 + col_chunk, n)
        blk = x[:, j0:j1, :].float()
        if means is not None:
            mu_c, mu_row, mu_col = means
            blk = blk - (mu_c[None, None, :] + mu_row[:, None, :] + mu_col[None, j0:j1, :])
        flat = blk.reshape(m, (j1 - j0) * c)
        gram.addmm_(flat, flat.t())
        del blk, flat

    if return_top_eigvecs > 0:
        evals, evecs = torch.linalg.eigh(gram)
        evals = evals.clamp_min(0.0).flip(0)
        k = min(int(return_top_eigvecs), m)
        u_top = evecs.flip(1)[:, :k].contiguous()
        del evecs
    else:
        evals = torch.linalg.eigvalsh(gram).clamp_min(0.0).flip(0)
        u_top = None
    del gram
    stats = _gram_spectrum_stats(evals, ranks=ranks)
    stats["unfolding"] = [m, n * c]
    return stats, u_top


def _top_r_from_gram(gram: torch.Tensor, rank: int, *, seed: int = 0) -> torch.Tensor:
    """Deterministic top-``r`` eigenvectors of symmetric PSD ``gram [M, M]`` via exact eigh or subspace iteration."""
    m = int(gram.shape[0])
    r_eff = min(int(rank), m)
    if m <= 256 or r_eff >= m // 2:
        _, evecs = torch.linalg.eigh(gram)
        return evecs.flip(1)[:, :r_eff].contiguous()
    oversamp = min(m, r_eff + 8)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) * 131 + r_eff)
    omega = torch.randn((m, oversamp), generator=gen, dtype=torch.float32).to(gram.device)
    q, _ = torch.linalg.qr(gram @ omega, mode="reduced")
    for _ in range(2):
        q, _ = torch.linalg.qr(gram @ q, mode="reduced")
    small = q.t() @ (gram @ q)
    small = 0.5 * (small + small.t())
    _, s_vecs = torch.linalg.eigh(small)
    return (q @ s_vecs.flip(1)[:, :r_eff]).contiguous()


def _average_ranks(v: torch.Tensor) -> torch.Tensor:
    """Exact tie-aware 0-based average ranks of a 1D float32 CPU tensor."""
    n = int(v.numel())
    order = torch.argsort(v, stable=True)
    sv = v[order]
    diffs = torch.ones(n + 1, dtype=torch.bool)
    diffs[1:n] = sv[1:] != sv[:-1]
    starts = diffs[:-1].nonzero(as_tuple=False).squeeze(-1)
    ends = diffs[1:].nonzero(as_tuple=False).squeeze(-1)
    avg_r = 0.5 * (starts.float() + ends.float())
    ranks_sorted = torch.repeat_interleave(avg_r, ends - starts + 1)
    ranks = torch.empty(n, dtype=torch.float32)
    ranks[order] = ranks_sorted
    return ranks


def _pearson_and_spearman(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    max_samples: int = 200_000,
) -> dict[str, Any]:
    """Memory-safe pure-PyTorch Pearson and tie-aware Spearman correlations on CPU."""
    xf = x.detach().cpu().float().reshape(-1)
    yf = y.detach().cpu().float().reshape(-1)
    if xf.numel() != yf.numel():
        raise ValueError(f"correlation length mismatch: {xf.numel()} vs {yf.numel()}")
    finite = torch.isfinite(xf) & torch.isfinite(yf)
    xf = xf[finite]
    yf = yf[finite]
    n_tot = int(xf.numel())
    if n_tot < 3:
        return {"pearson": None, "spearman": None, "n": n_tot}
    if n_tot > max_samples:
        step = max(1, n_tot // max_samples)
        xf = xf[::step]
        yf = yf[::step]

    def _pearson_1d(a: torch.Tensor, b: torch.Tensor) -> float | None:
        ad = a.double() - a.double().mean()
        bd = b.double() - b.double().mean()
        den = math.sqrt(float((ad * ad).sum().item()) * float((bd * bd).sum().item()))
        if den <= 1e-18:
            return None
        val = max(-1.0, min(1.0, float((ad * bd).sum().item()) / den))
        return round(val, 5)

    p_r = _pearson_1d(xf, yf)
    s_r = _pearson_1d(_average_ranks(xf), _average_ranks(yf))
    return {"pearson": p_r, "spearman": s_r, "n": int(xf.numel())}


def _compute_masked_2d_means_mnc(
    x: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
    chunk_rows: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute streaming masked additive 2D means ``(mu_c [C], mu_row [M, C], mu_col [N, C])`` for ``[M, N, C]``.

    When ``valid_mask [M, N]`` is given, entries outside ``valid_mask`` are excluded via ``torch.where`` so
    protected outliers or padding values never perturb bulk means.
    """
    m, n, c = x.shape
    dev = x.device
    row_sum = torch.zeros((m, c), device=dev, dtype=torch.float64)
    col_sum = torch.zeros((n, c), device=dev, dtype=torch.float64)
    row_cnt = torch.zeros((m,), device=dev, dtype=torch.float64)
    col_cnt = torch.zeros((n,), device=dev, dtype=torch.float64)

    for r0 in range(0, m, chunk_rows):
        r1 = min(r0 + chunk_rows, m)
        sub = x[r0:r1].float()
        if valid_mask is not None:
            m_sub = valid_mask[r0:r1]
            sub = torch.where(m_sub.unsqueeze(-1), sub, torch.zeros_like(sub))
            row_cnt[r0:r1] = m_sub.sum(dim=1, dtype=torch.float64)
            col_cnt += m_sub.sum(dim=0, dtype=torch.float64)
        row_sum[r0:r1] = sub.sum(dim=1, dtype=torch.float64)
        col_sum += sub.sum(dim=0, dtype=torch.float64)
        del sub

    if valid_mask is None:
        row_cnt.fill_(float(n))
        col_cnt.fill_(float(m))

    tot_cnt = row_cnt.sum().clamp_min(1.0)
    mu_c = (row_sum.sum(dim=0) / tot_cnt).float()
    mu_c_d = mu_c.double()
    mu_row = ((row_sum - mu_c_d[None, :] * row_cnt[:, None]) / row_cnt.clamp_min(1.0)[:, None]).float()
    mu_col = ((col_sum - mu_c_d[None, :] * col_cnt[:, None]) / col_cnt.clamp_min(1.0)[:, None]).float()
    return mu_c, mu_row, mu_col


def fast_top_r_spatial_basis(
    x: torch.Tensor,
    rank: int,
    *,
    means: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    valid_mask: torch.Tensor | None = None,
    col_chunk: int = 128,
    seed: int = 0,
) -> torch.Tensor:
    """Fast deterministic chunk-safe top-``r`` spatial basis ``U_r [M, r_eff]`` via Gram subspace iteration."""
    m, n, c = x.shape
    gram = torch.zeros((m, m), device=x.device, dtype=torch.float32)
    for j0 in range(0, n, col_chunk):
        j1 = min(j0 + col_chunk, n)
        blk = x[:, j0:j1, :].float()
        if means is not None:
            mu_c, mu_row, mu_col = means
            blk = blk - (mu_c[None, None, :] + mu_row[:, None, :] + mu_col[None, j0:j1, :])
        if valid_mask is not None:
            blk = torch.where(valid_mask[:, j0:j1, None], blk, torch.zeros_like(blk))
        flat = blk.reshape(m, (j1 - j0) * c)
        gram.addmm_(flat, flat.t())
        del blk, flat
    return _top_r_from_gram(gram, rank, seed=seed)


def _quant_nvfp4_along_axis(x: torch.Tensor, quant_axis: int, group_size: int = 16) -> torch.Tensor:
    """Apply NVFP4 quantization along ``quant_axis`` (moving it to the trailing axis when needed)."""
    q_ax = quant_axis % x.ndim
    if q_ax == x.ndim - 1:
        return quant_nvfp4(x, group_size).float()
    xt = x.movedim(q_ax, -1).contiguous()
    return quant_nvfp4(xt, group_size).float().movedim(-1, q_ax)


def measure_peeling_nvfp4_reduction(
    x_v: torch.Tensor,
    *,
    ranks: Sequence[int] = PEEL_RANKS,
    col_chunk: int = 128,
    quant_axis: int = -1,
) -> dict[str, Any]:
    """Measure NVFP4 rel-RMSE on ``x_v [M, N, C]`` raw, after 2D mean-centering (r=0), and rank-r peeling.

    Unfolds along axis 0 (``[M, N*C]``), enforces strict ``rank < M`` (never clamping full-rank noise to 100%),
    and quantizes along ``quant_axis`` (``-1`` for ``Z`` channel axis ``C``, ``0`` for TriMul ``K = N_v``).
    """
    m, n, c = x_v.shape
    q_ax = quant_axis % 3
    if q_ax == 1:
        raise ValueError("quant_axis=1 (chunked axis N) is unsupported; use 0 (M) or 2/-1 (C)")
    _, means = compute_channel_gamma_and_anova_2d(x_v, chunk_rows=col_chunk, return_means=True)
    assert means is not None
    mu_c, mu_row, mu_col = means
    valid_ranks = [int(r) for r in ranks if 0 < int(r) < m]
    max_r = max(valid_ranks) if valid_ranks else 0
    _, u_max = spatial_gram_svd_3d(x_v, ranks=(), col_chunk=col_chunk, means=means, return_top_eigvecs=max_r)

    tot_sq = 0.0
    raw_err_sq = 0.0
    r0_err_sq = 0.0
    peel_err_sq: dict[int, float] = {r: 0.0 for r in valid_ranks}

    for j0 in range(0, n, col_chunk):
        j1 = min(j0 + col_chunk, n)
        blk = x_v[:, j0:j1, :].float()
        tot_sq += float(blk.square().sum().item())
        raw_err_sq += float((blk - _quant_nvfp4_along_axis(blk, q_ax, 16)).square().sum().item())

        blk_c = blk - (mu_c[None, None, :] + mu_row[:, None, :] + mu_col[None, j0:j1, :])
        r0_err_sq += float((blk_c - _quant_nvfp4_along_axis(blk_c, q_ax, 16)).square().sum().item())

        if u_max is not None and max_r > 0:
            flat_c = blk_c.reshape(m, (j1 - j0) * c)
            proj_all = u_max.t() @ flat_c  # [max_r, chunk*C]
            for r in valid_ranks:
                res_r = (flat_c - u_max[:, :r] @ proj_all[:r]).reshape(m, j1 - j0, c)
                peel_err_sq[r] += float((res_r - _quant_nvfp4_along_axis(res_r, q_ax, 16)).square().sum().item())
            del flat_c, proj_all
        del blk, blk_c

    denom = math.sqrt(max(tot_sq, 1e-30))
    raw_rel = math.sqrt(raw_err_sq) / denom
    r0_rel = math.sqrt(r0_err_sq) / denom
    out: dict[str, Any] = {
        "unfolding": [m, n * c],
        "peel_dim": m,
        "quant_axis": q_ax,
        "quant_dim": int(x_v.shape[q_ax]),
        "raw_nvfp4_rel_rmse": round(raw_rel, 6),
        "r0_mean_centered": {
            "rel_rmse": round(r0_rel, 6),
            "reduction_pct": round(100.0 * (1.0 - r0_rel / max(raw_rel, 1e-12)), 2),
        },
    }
    for r in ranks:
        ri = int(r)
        if ri in peel_err_sq:
            rr = math.sqrt(peel_err_sq[ri]) / denom
            out[f"r{ri}_peeled"] = {
                "rel_rmse": round(rr, 6),
                "reduction_pct": round(100.0 * (1.0 - rr / max(raw_rel, 1e-12)), 2),
            }
        else:
            out[f"r{ri}_peeled"] = {
                "rel_rmse": None,
                "reduction_pct": None,
                "skipped_rank_ge_dim": True,
            }
    return out


# ------------------------------------------------------------------ Memory-Safe Arm Quantization Transforms


def transform_pair_grid_inplace(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    valid_idx: torch.Tensor,
    arm: Gate76Arm,
    prot_v: torch.Tensor | None,
    *,
    chunk_rows: int = 128,
    seed: int = 0,
) -> torch.Tensor:
    """In-place chunked NVFP4 + optional mask/mean/low-rank transform on valid entries of ``act [N, N, C]``.

    2D means and low-rank spatial basis are fit strictly on ``valid_bulk = ~prot_v`` so protected outliers
    and padding never perturb bulk quantization.
    """
    v_dev = valid_idx.to(device=act.device)
    n_v = int(v_dev.numel())
    if n_v == 0:
        return act
    contiguous_valid = bool(n_v == int(act.shape[0]) or torch.equal(v_dev, torch.arange(n_v, device=act.device)))
    z_view = act[:n_v, :n_v] if contiguous_valid else act[v_dev][:, v_dev]

    prot_dev = prot_v.to(device=act.device, dtype=torch.bool) if prot_v is not None else None
    bulk_dev = (~prot_dev) if prot_dev is not None else None

    means: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    u_r: torch.Tensor | None = None
    if arm.use_mean or arm.rank > 0:
        means = _compute_masked_2d_means_mnc(z_view, valid_mask=bulk_dev, chunk_rows=chunk_rows)
    if arm.rank > 0:
        u_r = fast_top_r_spatial_basis(
            z_view, arm.rank, means=means, valid_mask=bulk_dev, col_chunk=chunk_rows, seed=seed
        )

    c = int(z_view.shape[-1])
    step = max(1, min(int(chunk_rows), 33_554_432 // max(1, n_v * c)))

    if u_r is None:
        for r0 in range(0, n_v, step):
            r1 = min(r0 + step, n_v)
            blk = z_view[r0:r1].float()
            if means is not None:
                mu_c, mu_row, mu_col = means
                scaff = mu_c[None, None, :] + mu_row[r0:r1, None, :] + mu_col[None, :, :]
                res = blk - scaff
            else:
                scaff = None
                res = blk
            if prot_dev is not None:
                p_slc = prot_dev[r0:r1]
                q_valid = (~p_slc).unsqueeze(-1)
                res_bulk = torch.where(q_valid, res, torch.zeros_like(res))
                q_res = quant_nvfp4(res_bulk, 16, valid=q_valid).float()
                hat = (scaff + q_res) if scaff is not None else q_res
                hat = torch.where(p_slc.unsqueeze(-1), blk, hat)
                del res_bulk
            else:
                q_res = quant_nvfp4(res, 16).float()
                hat = (scaff + q_res) if scaff is not None else q_res
            z_view[r0:r1].copy_(hat.to(act.dtype))
            del blk, res, q_res, hat
    else:
        for j0 in range(0, n_v, step):
            j1 = min(j0 + step, n_v)
            blk = z_view[:, j0:j1, :].float()
            if means is not None:
                mu_c, mu_row, mu_col = means
                m_add = mu_c[None, None, :] + mu_row[:, None, :] + mu_col[None, j0:j1, :]
                blk_c = blk - m_add
            else:
                m_add = None
                blk_c = blk
            if prot_dev is not None:
                p_slc = prot_dev[:, j0:j1]
                q_valid = (~p_slc).unsqueeze(-1)
                blk_c = torch.where(q_valid, blk_c, torch.zeros_like(blk_c))
            else:
                p_slc = None
                q_valid = None
            flat_c = blk_c.reshape(n_v, (j1 - j0) * c)
            lr_part = (u_r @ (u_r.t() @ flat_c)).reshape(n_v, j1 - j0, c)
            scaff = (m_add + lr_part) if m_add is not None else lr_part
            res = blk - scaff
            if p_slc is not None and q_valid is not None:
                res_bulk = torch.where(q_valid, res, torch.zeros_like(res))
                q_res = quant_nvfp4(res_bulk, 16, valid=q_valid).float()
                hat = torch.where(p_slc.unsqueeze(-1), blk, scaff + q_res)
                del res_bulk
            else:
                q_res = quant_nvfp4(res, 16).float()
                hat = scaff + q_res
            z_view[:, j0:j1, :].copy_(hat.to(act.dtype))
            del blk, blk_c, flat_c, lr_part, scaff, res, q_res, hat

    if not contiguous_valid:
        act[v_dev[:, None], v_dev[None, :]] = z_view
    # Preserve padding invariant cleanly (masked_fill_ avoids 0 * inf = nan).
    if not bool((pair_mask > 0.5).all().item()):
        pm_bool = pair_mask > 0.5
        for r0 in range(0, int(act.shape[0]), chunk_rows):
            r1 = min(r0 + chunk_rows, int(act.shape[0]))
            act[r0:r1].masked_fill_(~pm_bool[r0:r1].unsqueeze(-1), 0.0)
    return act


@dataclass
class _TrimulGlobalStats:
    mu_c: torch.Tensor  # [C, 1, 1] float32
    mu_row: torch.Tensor  # [C, N_outer, 1] float32
    mu_col: torch.Tensor  # [C, 1, N_k] float32
    v_r: torch.Tensor | None  # [N_k, r_eff] float32


def _compute_trimul_global_stats(
    band_iter_fn,
    *,
    c_dim: int,
    n_outer: int,
    n_k: int,
    arm: Gate76Arm,
    c_chunk: int,
    seed: int,
    device: torch.device,
) -> _TrimulGlobalStats | None:
    """2-pass streaming reduction computing ONE global 2D mean and ONE global top-``r`` basis over ``valid_bulk``.

    ``band_iter_fn()`` yields ``(r0, r1, view_band [C, rb, K], valid_bulk_band [1, rb, K] bool)``.
    """
    if not (arm.use_mean or arm.rank > 0):
        return None
    sum_row = torch.zeros((c_dim, n_outer), device=device, dtype=torch.float64)
    sum_col = torch.zeros((c_dim, n_k), device=device, dtype=torch.float64)
    cnt_row = torch.zeros((n_outer,), device=device, dtype=torch.float64)
    cnt_col = torch.zeros((n_k,), device=device, dtype=torch.float64)

    for r0, r1, view_band, vb_band in band_iter_fn():
        vb_2d = vb_band[0]
        cnt_row[r0:r1] = vb_2d.sum(dim=1, dtype=torch.float64)
        cnt_col += vb_2d.sum(dim=0, dtype=torch.float64)
        for c0 in range(0, c_dim, c_chunk):
            c1 = min(c0 + c_chunk, c_dim)
            sub = view_band[c0:c1].float()
            sub = torch.where(vb_band, sub, torch.zeros_like(sub))
            sum_row[c0:c1, r0:r1] = sub.sum(dim=2, dtype=torch.float64)
            sum_col[c0:c1] += sub.sum(dim=1, dtype=torch.float64)
            del sub

    cnt_tot = cnt_row.sum().clamp_min(1.0)
    mu_c_1d = sum_row.sum(dim=1) / cnt_tot
    mu_c = mu_c_1d.float().view(c_dim, 1, 1)
    mu_row = ((sum_row - mu_c_1d[:, None] * cnt_row[None, :]) / cnt_row.clamp_min(1.0)[None, :]).float().unsqueeze(2)
    mu_col = ((sum_col - mu_c_1d[:, None] * cnt_col[None, :]) / cnt_col.clamp_min(1.0)[None, :]).float().unsqueeze(1)
    del sum_row, sum_col, cnt_row, cnt_col

    v_r: torch.Tensor | None = None
    if arm.rank > 0:
        gram_k = torch.zeros((n_k, n_k), device=device, dtype=torch.float32)
        for r0, r1, view_band, vb_band in band_iter_fn():
            rb = r1 - r0
            for c0 in range(0, c_dim, c_chunk):
                c1 = min(c0 + c_chunk, c_dim)
                sub = view_band[c0:c1].float()
                m_add = mu_c[c0:c1] + mu_row[c0:c1, r0:r1, :] + mu_col[c0:c1]
                xc = torch.where(vb_band, sub - m_add, torch.zeros_like(sub))
                flat = xc.reshape((c1 - c0) * rb, n_k)
                gram_k.addmm_(flat.t(), flat)
                del sub, m_add, xc, flat
        v_r = _top_r_from_gram(gram_k, arm.rank, seed=seed)
        del gram_k

    return _TrimulGlobalStats(mu_c=mu_c, mu_row=mu_row, mu_col=mu_col, v_r=v_r)


def transform_trimul_operand_inplace(
    op: torch.Tensor,
    *,
    axis_k: int,
    mask_2d: torch.Tensor,
    prot_2d: torch.Tensor | None,
    arm: Gate76Arm,
    c_chunk: int = 16,
    seed: int = 0,
    precomputed_stats: _TrimulGlobalStats | None = None,
    row_offset: int = 0,
) -> torch.Tensor:
    """In-place NVFP4 + mask/mean/low-rank transform along ``axis_k`` of TriMul operand ``[C, R, N]``/``[C, N, R]``.

    Fits global 2D means and top-``r`` basis strictly on ``valid_bulk = valid_base & (~prot)`` (or consumes
    ``precomputed_stats`` computed globally across all bands of the operand).
    """
    view = op if axis_k == 2 else op.transpose(1, 2)  # [C, Outer, K]
    c_dim, n_outer, n_k = view.shape
    dev = view.device

    valid_base = ((mask_2d > 0.5) if axis_k == 2 else (mask_2d.transpose(0, 1) > 0.5)).unsqueeze(0)  # [1, Outer, K]
    if prot_2d is not None:
        m_prot = (prot_2d if axis_k == 2 else prot_2d.transpose(0, 1)).to(device=dev, dtype=torch.bool).unsqueeze(0)
        valid_bulk = valid_base & (~m_prot)
    else:
        m_prot = None
        valid_bulk = valid_base

    stats = precomputed_stats
    if stats is None and (arm.use_mean or arm.rank > 0):
        stats = _compute_trimul_global_stats(
            lambda: [(0, n_outer, view, valid_bulk)],
            c_dim=c_dim,
            n_outer=n_outer,
            n_k=n_k,
            arm=arm,
            c_chunk=c_chunk,
            seed=seed,
            device=dev,
        )

    for c0 in range(0, c_dim, c_chunk):
        c1 = min(c0 + c_chunk, c_dim)
        sub_f = view[c0:c1].float()
        if stats is not None:
            m_add = stats.mu_c[c0:c1] + stats.mu_row[c0:c1, row_offset : row_offset + n_outer, :] + stats.mu_col[c0:c1]
            xc = torch.where(valid_bulk, sub_f - m_add, torch.zeros_like(sub_f))
            if stats.v_r is not None:
                lr = torch.matmul(torch.matmul(xc, stats.v_r), stats.v_r.t())
                scaff = torch.where(valid_bulk, m_add + lr, torch.zeros_like(sub_f))
                del lr
            else:
                scaff = torch.where(valid_bulk, m_add, torch.zeros_like(sub_f))
            del m_add, xc
        else:
            scaff = None

        res = (sub_f - scaff) if scaff is not None else sub_f
        res = torch.where(valid_bulk, res, torch.zeros_like(res))
        q_res = quant_nvfp4(res, 16, valid=valid_bulk).float()
        hat = (scaff + q_res) if scaff is not None else q_res
        if m_prot is not None:
            hat = torch.where(m_prot, sub_f, hat)
        hat = torch.where(valid_base, hat, torch.zeros_like(hat))
        view[c0:c1].copy_(hat.to(view.dtype))
        del sub_f, res, q_res, hat
    return op


def _transform_single_qkv_tensor(
    x: torch.Tensor,
    *,
    valid_band: torch.Tensor,
    prot_band: torch.Tensor | None,
    arm: Gate76Arm,
    seed: int = 0,
    precomputed_means: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    precomputed_u: torch.Tensor | None = None,
) -> torch.Tensor:
    """Transform one TriAttn band tensor ``[B, H, N, D]`` with exact protection + global mean/low-rank + NVFP4."""
    band, heads, n, dim = x.shape
    dtype = x.dtype
    dev = x.device
    v_bn = valid_band.to(device=dev, dtype=torch.bool)  # [B, N]
    p_bn = prot_band.to(device=dev, dtype=torch.bool) if prot_band is not None else None
    bulk_bn = (v_bn & (~p_bn)) if p_bn is not None else v_bn

    xf = x.float()
    scaff: torch.Tensor | None = None
    if arm.use_mean or arm.rank > 0:
        x_bnc = xf.permute(0, 2, 1, 3).reshape(band, n, heads * dim)
        if precomputed_means is not None:
            mu_c, mu_row_b, mu_col = precomputed_means
            m_add = mu_c[None, None, :] + mu_row_b[:, None, :] + mu_col[None, :, :]
        else:
            mu_c, mu_row_b, mu_col = _compute_masked_2d_means_mnc(x_bnc, valid_mask=bulk_bn, chunk_rows=band)
            m_add = mu_c[None, None, :] + mu_row_b[:, None, :] + mu_col[None, :, :]
        xc = torch.where(bulk_bn.unsqueeze(-1), x_bnc - m_add, torch.zeros_like(x_bnc))
        if arm.rank > 0:
            mat_n = xc.permute(1, 0, 2).reshape(n, band * heads * dim)
            u_n = precomputed_u if precomputed_u is not None else _top_r_from_gram(mat_n @ mat_n.t(), arm.rank, seed=seed)
            lr_n = (u_n @ (u_n.t() @ mat_n)).reshape(n, band, heads * dim).permute(1, 0, 2)
            scaff_bnc = torch.where(bulk_bn.unsqueeze(-1), m_add + lr_n, torch.zeros_like(x_bnc))
            del mat_n, lr_n
        else:
            scaff_bnc = torch.where(bulk_bn.unsqueeze(-1), m_add, torch.zeros_like(x_bnc))
        scaff = scaff_bnc.reshape(band, n, heads, dim).permute(0, 2, 1, 3)
        del x_bnc, m_add, xc, scaff_bnc

    res = (xf - scaff) if scaff is not None else xf
    valid_4d = bulk_bn[:, None, :, None]
    res_bulk = torch.where(valid_4d, res, torch.zeros_like(res))
    q_res = quant_nvfp4(res_bulk, 16, valid=valid_4d).float()
    hat = (scaff + q_res) if scaff is not None else q_res
    hat = torch.where(v_bn[:, None, :, None], hat, torch.zeros_like(hat))
    if p_bn is not None:
        hat = torch.where(p_bn[:, None, :, None], xf, hat)
    return hat.to(dtype)


# ------------------------------------------------------------------ Patched Trunk Operators & Context Manager


def _trimul_effective_prot(
    pair_mask: torch.Tensor,
    prot_full: torch.Tensor | None,
    prot_k_full: torch.Tensor | None,
    *,
    outgoing: bool,
) -> torch.Tensor | None:
    """Resolve effective ``[N, N]`` TriMul protection mask (supporting Hypothesis D contraction-axis ``k`` hubs)."""
    if prot_k_full is None:
        return prot_full
    n = int(pair_mask.shape[0])
    dev = pair_mask.device
    idx = torch.arange(n, device=dev)
    diag = (idx[:, None] - idx[None, :]).abs() <= 1
    pk = prot_k_full.to(device=dev, dtype=torch.bool)
    # outgoing: axis_k=2 -> a[c, i, k], b[c, j, k] -> k is col axis (dim 1)
    # incoming: axis_k=1 -> a[c, k, j], b[c, k, i] -> k is row axis (dim 0)
    prot_k_2d = (diag | pk[None, :]) if outgoing else (diag | pk[:, None])
    return prot_k_2d & (pair_mask > 0.5)


def bio_nvfp4_triangle_multiplication(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleMultiplicationWeights,
    *,
    outgoing: bool,
    arm: Gate76Arm,
    prot_full: torch.Tensor | None,
    band_rows: int | None,
    contraction: str,
    backend: str,
    fast_variance: bool,
    seed: int = 0,
    residual: bool = True,
    prot_k_full: torch.Tensor | None = None,
) -> torch.Tensor:
    """Drop-in ``TriangleMultiplication`` applying ``arm``'s NVFP4 + biological transform to ``a, b``.

    Computes ONE global 2D mean and ONE global top-``r`` spatial basis over ``valid_bulk`` separately for
    ``a`` (using 2-pass band streaming on Triton so 4k never materializes full ``a``) and ``b``, guaranteeing
    identical numerical behavior across ``torch`` and ``triton`` backends.
    """
    n, _, c = act.shape
    mask_t = pair_mask.to(act.dtype)
    axis_k = 2 if outgoing else 1
    band = n if band_rows is None else min(int(band_rows), n)
    prot_eff = _trimul_effective_prot(pair_mask, prot_full, prot_k_full, outgoing=outgoing)
    c_chunk = 16

    def _band_mask_bulk(pm_rows: torch.Tensor, pr_rows: torch.Tensor | None) -> torch.Tensor:
        vb = ((pm_rows > 0.5) if axis_k == 2 else (pm_rows.transpose(0, 1) > 0.5)).unsqueeze(0)
        if pr_rows is None:
            return vb
        mp = (pr_rows if axis_k == 2 else pr_rows.transpose(0, 1)).to(device=act.device, dtype=torch.bool).unsqueeze(0)
        return vb & (~mp)

    if backend == "torch":
        x = layer_norm(act, w.ln_scale, w.ln_offset, fast_variance=fast_variance)
        glu = torch.stack([w.w_gate, w.w_projection], dim=1)
        p = gated_linear_unit(x, glu, "sigmoid").permute(2, 0, 1) * mask_t[None]
        p = p.reshape(c, 2, n, n)
        a_full = p[:, 0].contiguous()
        b_full = p[:, 1].contiguous()

        transform_trimul_operand_inplace(
            b_full, axis_k=axis_k, mask_2d=pair_mask, prot_2d=prot_eff, arm=arm, c_chunk=c_chunk, seed=seed + 1
        )

        def _iter_a_torch():
            for r0 in range(0, n, band):
                r1 = min(r0 + band, n)
                if outgoing:
                    a_v = a_full[:, r0:r1, :]
                    pm_r = pair_mask[r0:r1]
                    pr_r = prot_eff[r0:r1] if prot_eff is not None else None
                else:
                    a_v = a_full[:, :, r0:r1].transpose(1, 2)
                    pm_r = pair_mask[:, r0:r1]
                    pr_r = prot_eff[:, r0:r1] if prot_eff is not None else None
                yield r0, r1, a_v, _band_mask_bulk(pm_r, pr_r)

        stats_a = _compute_trimul_global_stats(
            _iter_a_torch, c_dim=c, n_outer=n, n_k=n, arm=arm, c_chunk=c_chunk, seed=seed, device=act.device
        )
        for r0 in range(0, n, band):
            r1 = min(r0 + band, n)
            if outgoing:
                a_band = a_full[:, r0:r1, :]
                pm_r = pair_mask[r0:r1]
                pr_r = prot_eff[r0:r1] if prot_eff is not None else None
            else:
                a_band = a_full[:, :, r0:r1]
                pm_r = pair_mask[:, r0:r1]
                pr_r = prot_eff[:, r0:r1] if prot_eff is not None else None
            transform_trimul_operand_inplace(
                a_band,
                axis_k=axis_k,
                mask_2d=pm_r,
                prot_2d=pr_r,
                arm=arm,
                c_chunk=c_chunk,
                seed=seed,
                precomputed_stats=stats_a,
                row_offset=r0,
            )
        del stats_a

        out = torch.einsum("cik,cjk->cij" if outgoing else "ckj,cki->cij", a_full, b_full)
        out = layer_norm(out.movedim(0, -1), w.center_scale, w.center_offset, fast_variance=fast_variance)
        upd = linear(out, w.w_output) * torch.sigmoid(linear(x, w.w_gating))
        return act.add_(upd) if residual else upd

    stages = TriangleMultiplicationStages(w, act, contraction=contraction, fast_variance=fast_variance, backend=backend)
    b = stages.new_operand(n, act.device)
    if b.is_contiguous():
        stages.operand(act, mask_t, out=b.view(c, n * n))
    else:
        share = stages.operand(act, mask_t)
        b.copy_(share.view(c, n, n))
        del share
    transform_trimul_operand_inplace(
        b, axis_k=axis_k, mask_2d=pair_mask, prot_2d=prot_eff, arm=arm, c_chunk=c_chunk, seed=seed + 1
    )

    def _iter_a_stream():
        for r0 in range(0, n, band):
            rb = min(band, n - r0)
            if outgoing:
                rows, mask_rows = act[r0 : r0 + rb], mask_t[r0 : r0 + rb]
                pm_r = pair_mask[r0 : r0 + rb]
                pr_r = prot_eff[r0 : r0 + rb] if prot_eff is not None else None
            else:
                rows, mask_rows = act[:, r0 : r0 + rb], mask_t[:, r0 : r0 + rb]
                pm_r = pair_mask[:, r0 : r0 + rb]
                pr_r = prot_eff[:, r0 : r0 + rb] if prot_eff is not None else None
            a_b = stages.operand_a(rows, mask_rows).view(c, *rows.shape[:2])
            a_v = a_b if axis_k == 2 else a_b.transpose(1, 2)
            yield r0, r0 + rb, a_v, _band_mask_bulk(pm_r, pr_r)
            del a_b, a_v

    stats_a = _compute_trimul_global_stats(
        _iter_a_stream, c_dim=c, n_outer=n, n_k=n, arm=arm, c_chunk=c_chunk, seed=seed, device=act.device
    )

    out = act if residual else torch.empty_like(act)
    for r0 in range(0, n, band):
        rb = min(band, n - r0)
        if outgoing:
            rows, dest, mask_rows = act[r0 : r0 + rb], out[r0 : r0 + rb], mask_t[r0 : r0 + rb]
            pm_rows = pair_mask[r0 : r0 + rb]
            pr_rows = prot_eff[r0 : r0 + rb] if prot_eff is not None else None
        else:
            rows, dest, mask_rows = act[:, r0 : r0 + rb], out[:, r0 : r0 + rb], mask_t[:, r0 : r0 + rb]
            pm_rows = pair_mask[:, r0 : r0 + rb]
            pr_rows = prot_eff[:, r0 : r0 + rb] if prot_eff is not None else None
        a = stages.operand_a(rows, mask_rows).view(c, *rows.shape[:2])
        transform_trimul_operand_inplace(
            a,
            axis_k=axis_k,
            mask_2d=pm_rows,
            prot_2d=pr_rows,
            arm=arm,
            c_chunk=c_chunk,
            seed=seed,
            precomputed_stats=stats_a,
            row_offset=r0,
        )
        cij = stages.bmm(a, b.transpose(1, 2)) if outgoing else stages.bmm(b.transpose(1, 2), a)
        del a
        stages._epilogue(cij, rows, dest, residual)
        del cij
    del b, stats_a
    return out


def bio_nvfp4_triangle_attention(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleAttentionWeights,
    *,
    transpose: bool,
    arm: Gate76Arm,
    prot_full: torch.Tensor | None,
    band_rows: int,
    backend: str,
    fast_variance: bool,
    key_mask_swapped: bool,
    bias_from_untransposed: bool,
    mask_mode: str,
    seed: int = 0,
    prot_k_full: torch.Tensor | None = None,
) -> torch.Tensor:
    """Drop-in ``TriangleAttention`` applying ``arm``'s NVFP4 + biological transform to ``Q, K, V``.

    Uses a 2-pass streaming reduction over row/column bands to fit ONE global 2D mean and ONE global
    top-``r`` spatial basis per operand (Q, K, V) strictly over ``valid_bulk``. When ``prot_k_full`` is
    provided (Hypothesis D), protects ``diag`` on ``Q`` and ``diag | prot_k_full`` along the key axis ``k``
    of ``K, V``.
    """
    n = int(act.shape[0])
    dev = act.device
    attn = TriangleAttentionBands(
        pair_mask,
        w,
        dtype=act.dtype,
        backend=backend,
        fast_variance=fast_variance,
        key_mask_swapped=key_mask_swapped,
        bias_from_untransposed=bias_from_untransposed,
        mask_mode=mask_mode,
    )
    bias = attn.new_bias(n, dev)
    attn.bias_rows(act, bias, 0)
    bias_eff = bias.transpose(-1, -2).contiguous() if (transpose and not bias_from_untransposed) else bias

    km_bool = pair_mask.transpose(0, 1).to(torch.bool) if key_mask_swapped else pair_mask.to(torch.bool)
    if transpose and not key_mask_swapped:
        km_bool = km_bool.transpose(0, 1)
    km_bool = km_bool.contiguous()

    heads, dim, hd = attn.heads, attn.dim, attn.hd
    pk_dev = prot_k_full.to(device=dev, dtype=torch.bool) if prot_k_full is not None else None
    col_ids = torch.arange(n, device=dev) if pk_dev is not None else None

    def by_head(t: torch.Tensor) -> torch.Tensor:
        u = t.unflatten(-1, (heads, dim))
        return u.permute(1, 2, 0, 3) if transpose else u.permute(0, 2, 1, 3)

    def _band_masks(r0: int, band: int):
        v_b = (pair_mask[:, r0 : r0 + band].transpose(0, 1) > 0.5) if transpose else (pair_mask[r0 : r0 + band] > 0.5)
        if pk_dev is not None and col_ids is not None:
            r_ids = torch.arange(r0, r0 + band, device=dev)
            diag_b = ((r_ids[:, None] - col_ids[None, :]).abs() <= 1) & v_b
            p_q = diag_b
            p_kv = (diag_b | pk_dev[None, :]) & v_b
            p_list: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] = (p_q, p_kv, p_kv)
        elif prot_full is not None:
            p_b = (prot_full[:, r0 : r0 + band].transpose(0, 1) if transpose else prot_full[r0 : r0 + band]).to(
                device=dev, dtype=torch.bool
            )
            p_list = (p_b, p_b, p_b)
        else:
            p_list = (None, None, None)
        bulk_list = tuple((v_b & (~pb)) if pb is not None else v_b for pb in p_list)
        return v_b, p_list, bulk_list

    # Pass 1 & Pass 2: global 2D means and global top-r spatial basis for Q, K, V over valid_bulk.
    global_means: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None
    global_u: list[torch.Tensor] | None = None
    if arm.use_mean or arm.rank > 0:
        sum_row = torch.zeros((3, n, hd), device=dev, dtype=torch.float64)
        sum_col = torch.zeros((3, n, hd), device=dev, dtype=torch.float64)
        cnt_row = torch.zeros((3, n), device=dev, dtype=torch.float64)
        cnt_col = torch.zeros((3, n), device=dev, dtype=torch.float64)
        for r0 in range(0, n, band_rows):
            band = min(band_rows, n - r0)
            r1 = r0 + band
            rows = act[:, r0:r1] if transpose else act[r0:r1]
            _, _, bulk_list = _band_masks(r0, band)
            proj = layer_norm_linear(
                rows, w.norm_scale, w.norm_offset, attn.w_qkvg, fast_variance=fast_variance, backend=backend
            )
            q, k, v, _ = proj.split(hd, dim=-1)
            for t_idx, t in enumerate((q, k, v)):
                bk = bulk_list[t_idx]
                cnt_row[t_idx, r0:r1] = bk.sum(dim=1, dtype=torch.float64)
                cnt_col[t_idx] += bk.sum(dim=0, dtype=torch.float64)
                tb = (t.transpose(0, 1) if transpose else t).float()
                tb = torch.where(bk.unsqueeze(-1), tb, torch.zeros_like(tb))
                sum_row[t_idx, r0:r1] = tb.sum(dim=1, dtype=torch.float64)
                sum_col[t_idx] += tb.sum(dim=0, dtype=torch.float64)
                del tb
            del proj, q, k, v

        global_means = []
        for t_idx in range(3):
            ctot = cnt_row[t_idx].sum().clamp_min(1.0)
            mc_d = sum_row[t_idx].sum(dim=0) / ctot
            mr = ((sum_row[t_idx] - mc_d[None, :] * cnt_row[t_idx, :, None]) / cnt_row[t_idx].clamp_min(1.0)[:, None]).float()
            mc_col = (
                (sum_col[t_idx] - mc_d[None, :] * cnt_col[t_idx, :, None]) / cnt_col[t_idx].clamp_min(1.0)[:, None]
            ).float()
            global_means.append((mc_d.float(), mr, mc_col))
        del sum_row, sum_col, cnt_row, cnt_col

        if arm.rank > 0:
            grams = [torch.zeros((n, n), device=dev, dtype=torch.float32) for _ in range(3)]
            for r0 in range(0, n, band_rows):
                band = min(band_rows, n - r0)
                r1 = r0 + band
                rows = act[:, r0:r1] if transpose else act[r0:r1]
                _, _, bulk_list = _band_masks(r0, band)
                proj = layer_norm_linear(
                    rows, w.norm_scale, w.norm_offset, attn.w_qkvg, fast_variance=fast_variance, backend=backend
                )
                q, k, v, _ = proj.split(hd, dim=-1)
                for t_idx, t in enumerate((q, k, v)):
                    bk = bulk_list[t_idx]
                    mc, mr, mcol = global_means[t_idx]
                    tb = (t.transpose(0, 1) if transpose else t).float()
                    m_add = mc[None, None, :] + mr[r0:r1, None, :] + mcol[None, :, :]
                    xc = torch.where(bk.unsqueeze(-1), tb - m_add, torch.zeros_like(tb))
                    mat_n = xc.permute(1, 0, 2).reshape(n, band * hd)
                    grams[t_idx].addmm_(mat_n, mat_n.t())
                    del tb, m_add, xc, mat_n
                del proj, q, k, v
            global_u = [_top_r_from_gram(grams[t_idx], arm.rank, seed=seed + t_idx) for t_idx in range(3)]
            del grams

    # Pass 3: band execution using global means & global spatial basis.
    for r0 in range(0, n, band_rows):
        band = min(band_rows, n - r0)
        r1 = r0 + band
        rows = act[:, r0:r1] if transpose else act[r0:r1]
        v_band, p_list, _ = _band_masks(r0, band)

        proj = layer_norm_linear(
            rows, w.norm_scale, w.norm_offset, attn.w_qkvg, fast_variance=fast_variance, backend=backend
        )
        q, k, v, gate = proj.split(hd, dim=-1)
        hats: list[torch.Tensor] = []
        for t_idx, t in enumerate((q, k, v)):
            pm_t = (
                (global_means[t_idx][0], global_means[t_idx][1][r0:r1], global_means[t_idx][2])
                if global_means is not None
                else None
            )
            u_t = global_u[t_idx] if global_u is not None else None
            hats.append(
                _transform_single_qkv_tensor(
                    by_head(t),
                    valid_band=v_band,
                    prot_band=p_list[t_idx],
                    arm=arm,
                    seed=seed + t_idx,
                    precomputed_means=pm_t,
                    precomputed_u=u_t,
                )
            )
        q_hat, k_hat, v_hat = hats
        out_bh = flash_attention(
            q_hat,
            k_hat,
            v_hat,
            bias=bias_eff[None].expand(band, heads, n, n),
            key_mask=km_bool[r0:r1],
            mask_mode=mask_mode,
            backend=backend,
        )
        out_band = (
            out_bh.permute(2, 0, 1, 3).reshape(n, band, hd)
            if transpose
            else out_bh.permute(0, 2, 1, 3).reshape(band, n, hd)
        ).contiguous()
        gated_projection(out_band, gate, attn.w_out, residual=rows, out=rows, backend=backend)
        del proj, q, k, v, gate, hats, q_hat, k_hat, v_hat, out_bh, out_band
    del bias, bias_eff, global_means, global_u
    return act


@contextlib.contextmanager
def patch_gate76_trunk(
    arm: Gate76Arm,
    scope: str,
    *,
    prot_v: torch.Tensor | None,
    bio: BioLabels | None,
    counts: dict[str, int],
    prot_k_v: torch.Tensor | None = None,
    chunk_rows: int = 128,
    min_blocks: int = MAIN_TRUNK_MIN_BLOCKS,
    seed: int = 1,
):
    """Monkeypatch ``src.stacks.gpu`` cleanly for ``z_storage``, ``compute_nvfp4``, or ``joint``."""
    if scope not in VALID_SCOPES:
        raise ValueError(f"unsupported scope {scope!r}; expected one of {VALID_SCOPES}")
    if arm.block_schedule == "exact_all":
        yield
        return

    do_z = scope in ("z_storage", "joint")
    do_c = scope in ("compute_nvfp4", "joint")
    orig_pf_stack = trunk_gpu.pairformer_stack
    orig_pf_iter = trunk_gpu._pairformer_iteration
    orig_pair_updates = trunk_gpu.pair_updates
    orig_tm = trunk_gpu.triangle_multiplication
    orig_ta = trunk_gpu.triangle_attention

    state: dict[str, Any] = {
        "in_main": False,
        "block_idx": -1,
        "n_blocks": 0,
        "prot_full": None,
        "prot_k_full": None,
        "prot_dev": None,
        "valid_idx": None,
    }

    def _ensure_masks(act: torch.Tensor, pair_mask: torch.Tensor) -> None:
        if state["valid_idx"] is not None and state["valid_idx"].device == act.device:
            return
        if bio is not None:
            state["valid_idx"] = bio.valid_idx.to(device=act.device)
            state["prot_full"] = expand_mask_to_full(prot_v, bio, act.device)
            state["prot_k_full"] = expand_token_mask_to_full(prot_k_v, bio, act.device)
            state["prot_dev"] = prot_v.to(device=act.device, dtype=torch.bool) if prot_v is not None else None
        else:
            v_idx = (pair_mask.diagonal() > 0.5).nonzero(as_tuple=False).squeeze(-1)
            state["valid_idx"] = v_idx
            state["prot_dev"] = prot_v.to(device=act.device, dtype=torch.bool) if prot_v is not None else None
            if prot_v is not None:
                pf = torch.zeros(pair_mask.shape, device=act.device, dtype=torch.bool)
                pf[v_idx[:, None], v_idx[None, :]] = state["prot_dev"]
                state["prot_full"] = pf
            if prot_k_v is not None:
                pkf = torch.zeros((int(pair_mask.shape[0]),), device=act.device, dtype=torch.bool)
                pkf[v_idx] = prot_k_v.to(device=act.device, dtype=torch.bool)
                state["prot_k_full"] = pkf

    def _active_block() -> bool:
        return bool(state["in_main"]) and not is_exact_block(arm, int(state["block_idx"]), int(state["n_blocks"]))

    def wrapped_pf_stack(blocks, pair, single, pair_mask, seq_mask, **kwargs):
        if len(blocks) < min_blocks:
            counts["pf_bypassed_small"] = counts.get("pf_bypassed_small", 0) + 1
            return orig_pf_stack(blocks, pair, single, pair_mask, seq_mask, **kwargs)
        state["in_main"] = True
        state["block_idx"] = -1
        state["n_blocks"] = len(blocks)
        try:
            out = orig_pf_stack(blocks, pair, single, pair_mask, seq_mask, **kwargs)
            counts["pf_calls"] = counts.get("pf_calls", 0) + 1
            return out
        finally:
            state["in_main"] = False

    def wrapped_pf_iter(w, act, pair_mask, single_act, seq_mask, policy, conventions, extra_logit_bias=None):
        if state["in_main"]:
            state["block_idx"] += 1
            _ensure_masks(act, pair_mask)
        return orig_pf_iter(w, act, pair_mask, single_act, seq_mask, policy, conventions, extra_logit_bias)

    def wrapped_pair_updates(w, act, pair_mask, policy: FastPolicy, conventions) -> None:
        orig_pair_updates(w, act, pair_mask, policy, conventions)
        if do_z and _active_block():
            _ensure_masks(act, pair_mask)
            transform_pair_grid_inplace(
                act,
                pair_mask,
                state["valid_idx"],
                arm,
                state["prot_dev"],
                chunk_rows=chunk_rows,
                seed=seed + int(state["block_idx"]) * 17,
            )
            counts["z_quant_calls"] = counts.get("z_quant_calls", 0) + 1

    def wrapped_tm(w, act, pair_mask, *, outgoing: bool, policy: FastPolicy, conventions):
        if do_c and _active_block():
            _ensure_masks(act, pair_mask)
            counts["trimul_quant_calls"] = counts.get("trimul_quant_calls", 0) + 1
            return bio_nvfp4_triangle_multiplication(
                act,
                pair_mask,
                w,
                outgoing=outgoing,
                arm=arm,
                prot_full=state["prot_full"],
                prot_k_full=state["prot_k_full"],
                band_rows=policy.trimul_band_rows,
                contraction=policy.trimul_contraction,
                backend=policy.backend,
                fast_variance=conventions.triangle_multiplication_fast_variance,
                seed=seed + int(state["block_idx"]) * 31 + int(outgoing),
                residual=True,
            )
        counts["trimul_passthrough"] = counts.get("trimul_passthrough", 0) + 1
        return orig_tm(w, act, pair_mask, outgoing=outgoing, policy=policy, conventions=conventions)

    def wrapped_ta(w, act, pair_mask, *, transpose: bool, policy: FastPolicy, conventions):
        if do_c and _active_block():
            _ensure_masks(act, pair_mask)
            counts["triattn_quant_calls"] = counts.get("triattn_quant_calls", 0) + 1
            return bio_nvfp4_triangle_attention(
                act,
                pair_mask,
                w,
                transpose=transpose,
                arm=arm,
                prot_full=state["prot_full"],
                prot_k_full=state["prot_k_full"],
                band_rows=policy.band_rows,
                backend=policy.backend,
                seed=seed + int(state["block_idx"]) * 47 + int(transpose),
                **conventions.triangle_attention(),
            )
        counts["triattn_passthrough"] = counts.get("triattn_passthrough", 0) + 1
        return orig_ta(w, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)

    patches: list[tuple[Any, str, Any]] = [
        (trunk_gpu, "pairformer_stack", wrapped_pf_stack),
        (trunk_gpu, "_pairformer_iteration", wrapped_pf_iter),
    ]
    if do_z:
        patches.append((trunk_gpu, "pair_updates", wrapped_pair_updates))
    if do_c:
        patches.append((trunk_gpu, "triangle_multiplication", wrapped_tm))
        patches.append((trunk_gpu, "triangle_attention", wrapped_ta))

    with _patched_attrs(patches):
        yield


# ------------------------------------------------------------------ Stage 1 (Anatomy): Modules A, B, C


def _bucket_rms_metrics(
    x_ref: torch.Tensor,
    x_err: torch.Tensor,
    mask_2d: torch.Tensor,
) -> dict[str, Any]:
    """Compute RMS of signal and error + rel-RMSE over 2D boolean mask for ``[M, N, C]``."""
    cnt = int(mask_2d.sum().item())
    area = float(cnt) / float(max(mask_2d.numel(), 1))
    if cnt == 0:
        return {"count": 0, "area_frac": 0.0, "rms": None, "err_rms": None, "rel_rmse": None}
    ref_sel = x_ref[mask_2d].float()
    err_sel = x_err[mask_2d].float()
    sig_rms = math.sqrt(max(float(ref_sel.square().mean().item()), 1e-30))
    err_rms = math.sqrt(max(float(err_sel.square().mean().item()), 0.0))
    return {
        "count": cnt,
        "area_frac": round(area, 6),
        "rms": round(sig_rms, 6),
        "err_rms": round(err_rms, 6),
        "rel_rmse": round(err_rms / max(sig_rms, 1e-12), 6),
    }


def _compute_triattn_64x64_tile_mass(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleAttentionWeights,
    valid_idx: torch.Tensor,
    *,
    conventions,
    sample_rows: int = 16,
    row_chunk: int = 4,
) -> torch.Tensor:
    """Compute averaged ``64x64`` starting-node TriAttn softmax probability mass tiles ``[T_q, T_k]`` on CPU."""
    n = int(act.shape[0])
    heads = int(w.num_heads)
    hd = int(w.q.shape[1])
    dim = hd // heads
    v_dev = valid_idx.to(device=act.device)
    n_v = int(v_dev.numel())
    r_cnt = min(int(sample_rows), n_v)
    row_pos = torch.linspace(0, n_v - 1, steps=r_cnt, device=act.device).long()
    row_idx = v_dev[row_pos]

    bias_full = torch.empty((heads, n, n), device=act.device, dtype=act.dtype)
    layer_norm_linear(
        act,
        w.norm_scale,
        w.norm_offset,
        w.pair_bias,
        out=bias_full.permute(1, 2, 0),
        fast_variance=conventions.triangle_attention_fast_variance,
        backend="torch",
    )
    bias_v = bias_full[:, v_dev][:, :, v_dev].float()
    del bias_full

    w_qkv = torch.cat([w.q, w.k, w.v], dim=1).to(act.dtype).contiguous()
    rows = act[row_idx][:, v_dev]
    proj = layer_norm_linear(
        rows, w.norm_scale, w.norm_offset, w_qkv, fast_variance=conventions.triangle_attention_fast_variance, backend="torch"
    )
    q_sub, k_sub, _ = proj.split(hd, dim=-1)
    q_sub = q_sub.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).float()
    k_sub = k_sub.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).float()
    del proj

    p_mean_jk = torch.zeros((n_v, n_v), device=act.device, dtype=torch.float32)
    scale = dim**-0.5
    for r0 in range(0, r_cnt, row_chunk):
        r1 = min(r0 + row_chunk, r_cnt)
        logits = torch.einsum("bhqd,bhkd->bhqk", q_sub[r0:r1], k_sub[r0:r1]) * scale + bias_v[None]
        probs = torch.softmax(logits, dim=-1)
        p_mean_jk += probs.sum(dim=(0, 1))
        del logits, probs
    p_mean_jk /= float(max(r_cnt * heads, 1))

    tile = 64
    pad = (-n_v) % tile
    p_pad = F.pad(p_mean_jk, (0, pad, 0, pad)) if pad else p_mean_jk
    nt = p_pad.shape[0] // tile
    tiles = p_pad.reshape(nt, tile, nt, tile).sum(dim=(1, 3)).detach().cpu()
    del bias_v, q_sub, k_sub, p_mean_jk, p_pad
    return tiles


def topk_jaccard(a: torch.Tensor, b: torch.Tensor, frac: float = 0.20) -> float:
    """Exact Jaccard overlap between top-``frac`` entries of tensors ``a`` and ``b``."""
    af = a.detach().cpu().float().reshape(-1)
    bf = b.detach().cpu().float().reshape(-1)
    m = int(af.numel())
    if m == 0:
        return 0.0
    k = max(1, min(m, int(round(frac * m))))
    ia = torch.topk(af, k, largest=True, sorted=False).indices
    ib = torch.topk(bf, k, largest=True, sorted=False).indices
    ma = torch.zeros(m, dtype=torch.bool)
    mb = torch.zeros(m, dtype=torch.bool)
    ma[ia] = True
    mb[ib] = True
    inter = int((ma & mb).sum().item())
    union = int((ma | mb).sum().item())
    return round(inter / max(union, 1), 4)


def probe_block_anatomy(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    blk,
    bio: BioLabels,
    *,
    conventions,
    chunk_rows: int = 128,
    trimul_rows: int = 64,
    triattn_rows: int = 24,
    dgram_entropy_v: torch.Tensor | None = None,
    dgram_overflow63_v: torch.Tensor | None = None,
) -> tuple[dict[str, Any], torch.Tensor]:
    """Run Stage 1 Modules A, B, C and pure biochemical indicators on one sampled Pairformer block."""
    dev = act.device
    v_dev = bio.valid_idx.to(dev)
    n_v = bio.n_valid
    c = int(act.shape[-1])
    contiguous_valid = bool(n_v == int(act.shape[0]) or torch.equal(v_dev, torch.arange(n_v, device=dev)))
    z_v = act[:n_v, :n_v] if contiguous_valid else act[v_dev][:, v_dev]

    all_masks: dict[str, torch.Tensor] = {
        **bio.buckets_6,
        **bio.plddt_buckets,
    }
    if bio.composition["ligand_token_frac"] > 0.0:
        all_masks["ligand_pocket_8A"] = bio.ligand_pocket_8A

    idx_v = torch.arange(n_v)
    seq_dist_v = (idx_v[:, None] - idx_v[None, :]).abs()
    bio_z_masks: dict[str, torch.Tensor] = {
        "lt5A": bio.d3d < 5.0,
        "lt5A_off_seq_diag": (bio.d3d < 5.0) & (seq_dist_v > 1),
        "range_5_12A": (bio.d3d >= 5.0) & (bio.d3d < 12.0),
    }
    if dgram_overflow63_v is not None:
        bio_z_masks["overflow_bin63"] = dgram_overflow63_v.detach().cpu().bool()

    # ---- Z: per-bucket NVFP4 error + streaming Gram SVD of Z and R_Z + asymmetry + clash/overflow/entropy ----
    z_sig_sq = {k: 0.0 for k in all_masks}
    z_err_sq = {k: 0.0 for k in all_masks}
    z_cnts = {k: int(m.sum().item()) for k, m in all_masks.items()}

    bio_sig_sq = {k: 0.0 for k in bio_z_masks}
    bio_err_sq = {k: 0.0 for k in bio_z_masks}
    bio_err_rms_sum = {k: 0.0 for k in bio_z_masks}
    bio_cnts = {k: int(m.sum().item()) for k, m in bio_z_masks.items()}

    z_err_rms_2d = torch.empty((n_v, n_v), dtype=torch.float32, device="cpu")
    asym_norm_2d = torch.empty((n_v, n_v), dtype=torch.float32, device="cpu")
    asym_num_sq = 0.0
    asym_den_sq = 0.0

    gram_z = torch.zeros((n_v, n_v), device=dev, dtype=torch.float32)
    gram_rz = torch.zeros((n_v, n_v), device=dev, dtype=torch.float32)

    step = max(1, min(int(chunk_rows), 33_554_432 // max(1, n_v * c)))
    for j0 in range(0, n_v, step):
        j1 = min(j0 + step, n_v)
        blk_z = z_v[:, j0:j1, :].float()
        blk_z_t = z_v[j0:j1, :, :].transpose(0, 1).float()
        q_z = quant_nvfp4(blk_z, 16).float()
        r_z = blk_z - q_z

        z_sq_2d = blk_z.square().mean(dim=-1).cpu()
        r_sq_2d = r_z.square().mean(dim=-1).cpu()
        r_rms_2d = r_sq_2d.clamp_min(0.0).sqrt()
        z_err_rms_2d[:, j0:j1] = r_rms_2d

        asym_sq_2d = (blk_z - blk_z_t).square().sum(dim=-1)
        asym_num_sq += float(asym_sq_2d.sum().item())
        asym_den_sq += float(blk_z.square().sum().item())
        asym_norm_2d[:, j0:j1] = asym_sq_2d.clamp_min(0.0).sqrt().cpu()

        for k, m2d in all_masks.items():
            ms = m2d[:, j0:j1]
            if bool(ms.any()):
                z_sig_sq[k] += float(z_sq_2d[ms].sum().item())
                z_err_sq[k] += float(r_sq_2d[ms].sum().item())
        for k, m2d in bio_z_masks.items():
            ms = m2d[:, j0:j1]
            if bool(ms.any()):
                bio_sig_sq[k] += float(z_sq_2d[ms].sum().item())
                bio_err_sq[k] += float(r_sq_2d[ms].sum().item())
                bio_err_rms_sum[k] += float(r_rms_2d[ms].sum().item())

        fz = blk_z.reshape(n_v, (j1 - j0) * c)
        fr = r_z.reshape(n_v, (j1 - j0) * c)
        gram_z.addmm_(fz, fz.t())
        gram_rz.addmm_(fr, fr.t())
        del blk_z, blk_z_t, q_z, r_z, z_sq_2d, r_sq_2d, r_rms_2d, asym_sq_2d, fz, fr

    z_svd = _gram_spectrum_stats(torch.linalg.eigvalsh(gram_z), ranks=SVD_RANKS)
    rz_svd = _gram_spectrum_stats(torch.linalg.eigvalsh(gram_rz), ranks=SVD_RANKS)
    del gram_z, gram_rz

    z_gamma, _ = compute_channel_gamma_and_anova_2d(z_v, chunk_rows=chunk_rows)
    z_peel = measure_peeling_nvfp4_reduction(z_v, ranks=PEEL_RANKS, col_chunk=step, quant_axis=-1)

    z_asym_ratio = math.sqrt(max(asym_num_sq, 0.0)) / math.sqrt(max(asym_den_sq, 1e-30))
    off_self = idx_v[:, None] != idx_v[None, :]
    z_row_err_rms = z_err_rms_2d.mean(dim=1)
    asym_corr_all = _pearson_and_spearman(asym_norm_2d.reshape(-1), z_err_rms_2d.reshape(-1))
    asym_corr_off = _pearson_and_spearman(asym_norm_2d[off_self], z_err_rms_2d[off_self])
    dgram_ent_corr = (
        {
            "entropy_mean": round(float(dgram_entropy_v.mean().item()), 5),
            "entropy_median": round(float(dgram_entropy_v.median().item()), 5),
            "overflow_bin63_frac": (
                round(float(dgram_overflow63_v.float().mean().item()), 6) if dgram_overflow63_v is not None else None
            ),
            **_pearson_and_spearman(dgram_entropy_v.reshape(-1), z_err_rms_2d.reshape(-1)),
        }
        if dgram_entropy_v is not None
        else None
    )
    if bio.msa_profile_available and bio.msa_entropy_v is not None and bio.msa_gap_frac_v is not None:
        msa_block_stats: dict[str, Any] = {
            "msa_profile_available": True,
            "entropy_mean": round(float(bio.msa_entropy_v.mean().item()), 5),
            "gap_frac_mean": round(float(bio.msa_gap_frac_v.mean().item()), 5),
            "entropy_vs_plddt": _pearson_and_spearman(bio.msa_entropy_v, bio.plddt_v),
            "gap_frac_vs_plddt": _pearson_and_spearman(bio.msa_gap_frac_v, bio.plddt_v),
            "entropy_vs_z_nvfp4_row_err": _pearson_and_spearman(bio.msa_entropy_v, z_row_err_rms),
            "gap_frac_vs_z_nvfp4_row_err": _pearson_and_spearman(bio.msa_gap_frac_v, z_row_err_rms),
        }
    else:
        msa_block_stats = {"msa_profile_available": False}
    del z_err_rms_2d, asym_norm_2d, z_row_err_rms

    def _finish_z_bucket(k: str) -> dict[str, Any]:
        cnt = z_cnts[k]
        if cnt == 0:
            return {"count": 0, "area_frac": 0.0, "rms": None, "err_rms": None, "rel_rmse": None}
        sig_rms = math.sqrt(max(z_sig_sq[k] / cnt, 1e-30))
        err_rms = math.sqrt(max(z_err_sq[k] / cnt, 0.0))
        return {
            "count": cnt,
            "area_frac": round(cnt / float(max(n_v * n_v, 1)), 6),
            "rms": round(sig_rms, 6),
            "err_rms": round(err_rms, 6),
            "rel_rmse": round(err_rms / max(sig_rms, 1e-12), 6),
        }

    def _finish_bio_z(k: str) -> dict[str, Any] | None:
        if k not in bio_cnts:
            return None
        cnt = bio_cnts[k]
        if cnt == 0:
            return {
                "count": 0,
                "area_frac": 0.0,
                "rms": None,
                "err_rms": None,
                "mean_pair_err_rms": None,
                "rel_rmse": None,
            }
        sig_rms = math.sqrt(max(bio_sig_sq[k] / cnt, 1e-30))
        err_rms = math.sqrt(max(bio_err_sq[k] / cnt, 0.0))
        return {
            "count": cnt,
            "area_frac": round(cnt / float(max(n_v * n_v, 1)), 6),
            "rms": round(sig_rms, 6),
            "err_rms": round(err_rms, 6),
            "mean_pair_err_rms": round(bio_err_rms_sum[k] / cnt, 6),
            "rel_rmse": round(err_rms / max(sig_rms, 1e-12), 6),
        }

    # ---- TriMul (outgoing) on sampled rows (channel-chunked b to avoid 16 GiB FP32 peak on 4k) ----
    tm_w = blk.pair.triangle_multiplication_outgoing
    r_tm = min(int(trimul_rows), n_v)
    row_pos_tm = torch.linspace(0, n_v - 1, steps=r_tm, device=dev).long()
    row_idx_tm = v_dev[row_pos_tm].contiguous()
    a_tm, b_tm, x_rows_tm, _ = _project_trimul_slices(
        act, pair_mask, tm_w, v_dev, row_idx_tm, outgoing=True, fast_variance=conventions.triangle_multiplication_fast_variance
    )
    a_f = a_tm.float()  # [C, R_tm, N_v]
    a_q = quant_nvfp4(a_f, 16).float()
    a_err_rnc = (a_f - a_q).permute(1, 2, 0).cpu()
    a_ref_rnc = a_f.permute(1, 2, 0).cpu()
    b_ref_rnc = torch.empty((r_tm, n_v, c), dtype=torch.float32)
    b_err_rnc = torch.empty((r_tm, n_v, c), dtype=torch.float32)

    e_b_full_k = torch.zeros((n_v,), dtype=torch.float64)
    s_b_full_k = torch.zeros((n_v,), dtype=torch.float64)

    raw_ref = torch.empty((c, r_tm, n_v), device=dev, dtype=torch.float32)
    raw_q4 = torch.empty((c, r_tm, n_v), device=dev, dtype=torch.float32)
    for c0 in range(0, c, 16):
        c1 = min(c0 + 16, c)
        bc = b_tm[c0:c1].float()
        bq = quant_nvfp4(bc, 16).float()
        raw_ref[c0:c1] = torch.bmm(a_f[c0:c1], bc.transpose(1, 2))
        raw_q4[c0:c1] = torch.bmm(a_q[c0:c1], bq.transpose(1, 2))
        b_ref_rnc[:, :, c0:c1] = bc[:, row_pos_tm, :].permute(1, 2, 0).cpu()
        b_err_rnc[:, :, c0:c1] = (bc[:, row_pos_tm, :] - bq[:, row_pos_tm, :]).permute(1, 2, 0).cpu()
        e_b_full_k += (bc - bq).square().sum(dim=(0, 1), dtype=torch.float64).cpu()
        s_b_full_k += bc.square().sum(dim=(0, 1), dtype=torch.float64).cpu()
        del bc, bq
    y_ref = _trimul_epilogue(raw_ref, x_rows_tm, tm_w, fast_variance=conventions.triangle_multiplication_fast_variance)
    y_q4 = _trimul_epilogue(raw_q4, x_rows_tm, tm_w, fast_variance=conventions.triangle_multiplication_fast_variance)
    e_trimul = y_q4 - y_ref  # [R_tm, N_v, C]

    # Triangle-Relay Contact Hubs deg(k): top-20% hub residues' share of TriMul a[:, :, k] / b[:, :, k] NVFP4 residual energy
    e_a_k = a_err_rnc.square().sum(dim=(0, 2), dtype=torch.float64)
    s_a_k = a_ref_rnc.square().sum(dim=(0, 2), dtype=torch.float64)
    k20 = max(1, min(n_v, int(round(0.20 * n_v)))) if n_v > 0 else 0
    hub_k20_mask = torch.zeros(n_v, dtype=torch.bool)
    if k20 > 0:
        hub_order = torch.argsort(bio.contact_deg_v, descending=True, stable=True)
        hub_k20_mask[hub_order[:k20]] = True
    a_hub20_err_share = float(e_a_k[hub_k20_mask].sum().item()) / max(float(e_a_k.sum().item()), 1e-30)
    b_hub20_err_share = float(e_b_full_k[hub_k20_mask].sum().item()) / max(float(e_b_full_k.sum().item()), 1e-30)
    a_hub20_sig_share = float(s_a_k[hub_k20_mask].sum().item()) / max(float(s_a_k.sum().item()), 1e-30)
    b_hub20_sig_share = float(s_b_full_k[hub_k20_mask].sum().item()) / max(float(s_b_full_k.sum().item()), 1e-30)
    relay_hub_stats = {
        "contact_deg_source": bio.contact_deg_source,
        "hub_count": int(hub_k20_mask.sum().item()),
        "hub_frac": round(float(hub_k20_mask.float().mean().item()), 6) if n_v > 0 else 0.0,
        "trimul_a_hub20_err_energy_share": round(a_hub20_err_share, 6),
        "trimul_b_hub20_err_energy_share": round(b_hub20_err_share, 6),
        "trimul_a_hub20_sig_energy_share": round(a_hub20_sig_share, 6),
        "trimul_b_hub20_sig_energy_share": round(b_hub20_sig_share, 6),
        "deg_vs_trimul_a_k_err_energy": _pearson_and_spearman(bio.contact_deg_v, e_a_k.float()),
        "deg_vs_trimul_b_k_err_energy": _pearson_and_spearman(bio.contact_deg_v, e_b_full_k.float()),
    }
    del e_a_k, s_a_k, e_b_full_k, s_b_full_k

    # Unfold E_trimul along N_v: [N_v, R_tm * C] so rank up to N_v is not capped by R_tm.
    et_mat = e_trimul.permute(1, 0, 2).reshape(n_v, r_tm * c)
    e_trimul_svd = _gram_spectrum_stats(torch.linalg.eigvalsh(et_mat @ et_mat.t()), ranks=SVD_RANKS)
    e_trimul_svd["unfolding"] = [n_v, r_tm * c]
    del et_mat

    a_gamma, _ = compute_channel_gamma_and_anova_2d(a_f.permute(1, 2, 0), chunk_rows=chunk_rows)
    b_gamma, _ = compute_channel_gamma_and_anova_2d(b_tm.permute(1, 2, 0), chunk_rows=chunk_rows)
    # Unfold a, b along K = N_v ([N_v, R_tm * C]) and quantize along K (quant_axis=0) matching TriMul NVFP4 compute.
    a_peel = measure_peeling_nvfp4_reduction(
        a_f.permute(2, 1, 0), ranks=PEEL_RANKS, col_chunk=min(chunk_rows, r_tm), quant_axis=0
    )
    b_peel = measure_peeling_nvfp4_reduction(
        b_tm[:, row_pos_tm, :].permute(2, 1, 0), ranks=PEEL_RANKS, col_chunk=min(chunk_rows, r_tm), quant_axis=0
    )

    rp_tm_cpu = row_pos_tm.cpu()
    y_ref_cpu, y_err_cpu = y_ref.cpu(), e_trimul.cpu()
    trimul_buckets: dict[str, Any] = {}
    for k, m2d in all_masks.items():
        ms = m2d[rp_tm_cpu]
        trimul_buckets[k] = {
            "a": _bucket_rms_metrics(a_ref_rnc, a_err_rnc, ms),
            "b": _bucket_rms_metrics(b_ref_rnc, b_err_rnc, ms),
            "y": _bucket_rms_metrics(y_ref_cpu, y_err_cpu, ms),
        }
    del a_tm, b_tm, x_rows_tm, a_f, a_q, raw_ref, raw_q4, y_ref, y_q4, e_trimul
    del a_ref_rnc, a_err_rnc, b_ref_rnc, b_err_rnc, y_ref_cpu, y_err_cpu

    # ---- TriAttn (starting node) on sampled rows ----
    ta_w = blk.pair.triangle_attention_starting
    n_full = int(act.shape[0])
    heads = int(ta_w.num_heads)
    hd = int(ta_w.q.shape[1])
    dim = hd // heads
    r_ta = min(int(triattn_rows), n_v)
    row_pos_ta = torch.linspace(0, n_v - 1, steps=r_ta, device=dev).long()
    row_idx_ta = v_dev[row_pos_ta].contiguous()

    bias_full = torch.empty((heads, n_full, n_full), device=dev, dtype=act.dtype)
    layer_norm_linear(
        act,
        ta_w.norm_scale,
        ta_w.norm_offset,
        ta_w.pair_bias,
        out=bias_full.permute(1, 2, 0),
        fast_variance=conventions.triangle_attention_fast_variance,
        backend="torch",
    )
    bias_v = bias_full[:, v_dev][:, :, v_dev].float()
    del bias_full

    w_qkv = torch.cat([ta_w.q, ta_w.k, ta_w.v], dim=1).to(act.dtype).contiguous()
    proj = layer_norm_linear(
        act[row_idx_ta][:, v_dev],
        ta_w.norm_scale,
        ta_w.norm_offset,
        w_qkv,
        fast_variance=conventions.triangle_attention_fast_variance,
        backend="torch",
    )
    q_s, k_s, v_s = proj.split(hd, dim=-1)
    q_f = q_s.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).float().contiguous()
    k_f = k_s.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).float().contiguous()
    v_f = v_s.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).float().contiguous()
    del proj, q_s, k_s, v_s

    q_q4 = quant_nvfp4(q_f, 16).float()
    k_q4 = quant_nvfp4(k_f, 16).float()
    v_q4 = quant_nvfp4(v_f, 16).float()

    o_ref = torch.empty((r_ta, heads, n_v, dim), device=dev, dtype=torch.float32)
    o_q4 = torch.empty((r_ta, heads, n_v, dim), device=dev, dtype=torch.float32)
    p_mean_jk = torch.zeros((n_v, n_v), device=dev, dtype=torch.float32)
    scale = dim**-0.5
    km_raw = pair_mask.transpose(0, 1) if conventions.key_mask_swapped else pair_mask
    km_sub = km_raw[row_idx_ta][:, v_dev].bool()
    mask_mode = conventions.triangle_mask_mode

    for r0 in range(0, r_ta, 4):
        r1 = min(r0 + 4, r_ta)
        km = km_sub[r0:r1, None, None, :]
        s_ref = torch.einsum("bhqd,bhkd->bhqk", q_f[r0:r1], k_f[r0:r1]) * scale + bias_v[None]
        s_q4 = torch.einsum("bhqd,bhkd->bhqk", q_q4[r0:r1], k_q4[r0:r1]) * scale + bias_v[None]
        if mask_mode == "where":
            s_ref = s_ref.masked_fill(~km, FLOAT32_MIN)
            s_q4 = s_q4.masked_fill(~km, FLOAT32_MIN)
        else:
            s_ref = s_ref - ADDITIVE_MASK_VALUE * (~km).float()
            s_q4 = s_q4 - ADDITIVE_MASK_VALUE * (~km).float()
        p_ref = torch.softmax(s_ref, dim=-1)
        p_q4 = torch.softmax(s_q4, dim=-1)
        p_mean_jk += p_ref.sum(dim=(0, 1))
        o_ref[r0:r1] = torch.einsum("bhqk,bhkd->bhqd", p_ref, v_f[r0:r1])
        o_q4[r0:r1] = torch.einsum("bhqk,bhkd->bhqd", p_q4, v_q4[r0:r1])
        del s_ref, s_q4, p_ref, p_q4
    p_mean_jk /= float(max(r_ta * heads, 1))
    p_jk_cpu = p_mean_jk.cpu()

    # 64x64 attention-mass tiles for cross-recycle stability
    pad64 = (-n_v) % 64
    p_pad = F.pad(p_mean_jk, (0, pad64, 0, pad64)) if pad64 else p_mean_jk
    nt = p_pad.shape[0] // 64
    tile_mass_64 = p_pad.reshape(nt, 64, nt, 64).sum(dim=(1, 3)).detach().cpu()
    del p_mean_jk, p_pad

    o_ref_rnc = o_ref.permute(0, 2, 1, 3).reshape(r_ta, n_v, hd).cpu()
    e_ta = (o_q4 - o_ref).permute(0, 2, 1, 3).reshape(r_ta, n_v, hd)
    e_ta_cpu = e_ta.cpu()
    e_ta_mat = e_ta.permute(1, 0, 2).reshape(n_v, r_ta * hd)
    e_triattn_svd = _gram_spectrum_stats(torch.linalg.eigvalsh(e_ta_mat @ e_ta_mat.t()), ranks=SVD_RANKS)
    e_triattn_svd["unfolding"] = [n_v, r_ta * hd]
    del e_ta, e_ta_mat

    # Per-head & stacked SVD of pair_bias B [H, N_v, N_v]
    head_svds = [_gram_spectrum_stats(torch.linalg.eigvalsh(bias_v[h] @ bias_v[h].t()), ranks=SVD_RANKS) for h in range(heads)]
    bias_svd = {
        "per_head_mean_effective_rank": round(statistics.fmean(s["effective_rank"] for s in head_svds), 2),
        "per_head_mean_effective_rank_energy": round(statistics.fmean(s["effective_rank_energy"] for s in head_svds), 2),
        "per_head_mean_cum_energy": {
            f"r{r}": round(statistics.fmean(s["cum_energy"][f"r{r}"] for s in head_svds), 5) for r in SVD_RANKS
        },
        "per_head": head_svds,
    }
    q_gamma, _ = compute_channel_gamma_and_anova_2d(q_f.permute(0, 2, 1, 3).reshape(r_ta, n_v, hd), chunk_rows=chunk_rows)
    k_gamma, _ = compute_channel_gamma_and_anova_2d(k_f.permute(0, 2, 1, 3).reshape(r_ta, n_v, hd), chunk_rows=chunk_rows)
    v_gamma, _ = compute_channel_gamma_and_anova_2d(v_f.permute(0, 2, 1, 3).reshape(r_ta, n_v, hd), chunk_rows=chunk_rows)
    b_gamma_ta, _ = compute_channel_gamma_and_anova_2d(bias_v.permute(1, 2, 0), chunk_rows=chunk_rows)

    rp_ta_cpu = row_pos_ta.cpu()
    triattn_buckets: dict[str, Any] = {}
    for k, m2d in all_masks.items():
        mass_share = float((p_jk_cpu * m2d.float()).sum().item()) / float(max(n_v, 1))
        o_stats = _bucket_rms_metrics(o_ref_rnc, e_ta_cpu, m2d[rp_ta_cpu])
        triattn_buckets[k] = {
            "attn_mass_share": round(mass_share, 6),
            **o_stats,
        }

    del bias_v, q_f, k_f, v_f, q_q4, k_q4, v_q4, o_ref, o_q4, o_ref_rnc, e_ta_cpu, p_jk_cpu

    mod_a_keys = list(BUCKET_NAMES) + (["ligand_pocket_8A"] if "ligand_pocket_8A" in all_masks else [])
    rec = {
        "module_a_3d_buckets": {
            k: {
                "z": _finish_z_bucket(k),
                "trimul": trimul_buckets[k],
                "triattn": triattn_buckets[k],
            }
            for k in mod_a_keys
        },
        "module_b_lowrank_and_mean": {
            "gamma_and_anova": {
                "Z": z_gamma,
                "TriMul_a": a_gamma,
                "TriMul_b": b_gamma,
                "TriAttn_Q": q_gamma,
                "TriAttn_K": k_gamma,
                "TriAttn_V": v_gamma,
                "TriAttn_B": b_gamma_ta,
            },
            "svd": {
                "Z": z_svd,
                "pair_bias_B": bias_svd,
                "R_Z": rz_svd,
                "E_trimul": e_trimul_svd,
                "E_triattn": e_triattn_svd,
            },
            "peeling_nvfp4_reduction": {
                "Z": z_peel,
                "TriMul_a": a_peel,
                "TriMul_b": b_peel,
            },
        },
        "module_c_plddt_buckets": {
            k: {
                "z": _finish_z_bucket(k),
                "trimul": trimul_buckets[k],
                "triattn": triattn_buckets[k],
            }
            for k in PLDDT_BUCKET_NAMES
        },
        "biochemical_indicators": {
            "clash_and_overflow_z_nvfp4": {
                "lt5A": _finish_bio_z("lt5A"),
                "lt5A_off_seq_diag": _finish_bio_z("lt5A_off_seq_diag"),
                "range_5_12A": _finish_bio_z("range_5_12A"),
                "overflow_bin63": _finish_bio_z("overflow_bin63"),
            },
            "distogram_entropy_vs_z_nvfp4_err": dgram_ent_corr,
            "msa_conservation": msa_block_stats,
            "z_asymmetry": {
                "frobenius_asym_ratio": round(z_asym_ratio, 6),
                "local_asym_vs_z_nvfp4_err_all": asym_corr_all,
                "local_asym_vs_z_nvfp4_err_off_diag": asym_corr_off,
            },
            "relay_contact_hubs_k20": relay_hub_stats,
        },
    }
    return rec, tile_mass_64


# ------------------------------------------------------------------ Reference Fold Capture & Distogram Helpers


def _compute_contact_and_kl(
    model_name: str,
    disto_ctx: Any,
    pair_arm: torch.Tensor,
    pair_ref_v: torch.Tensor | None,
    valid_idx: torch.Tensor,
    *,
    band_rows: int = 64,
    return_anatomy: bool = False,
) -> tuple[torch.Tensor, float | None] | tuple[torch.Tensor, float | None, torch.Tensor, torch.Tensor]:
    """Row-chunked distogram ``contact_probs [N_v, N_v]`` (CPU), optional mean ``KL(P_ref || P_arm)``,
    and when ``return_anatomy=True``, also ``(dgram_entropy_v [N_v, N_v], overflow_bin63_v [N_v, N_v])``.
    """
    dev = pair_arm.device
    v_dev = valid_idx.to(dev)
    n_v = int(v_dev.numel())
    contact_v = torch.empty((n_v, n_v), device="cpu", dtype=torch.float32)
    entropy_v = torch.empty((n_v, n_v), device="cpu", dtype=torch.float32) if return_anatomy else None
    overflow_v = torch.empty((n_v, n_v), device="cpu", dtype=torch.bool) if return_anatomy else None
    kl_sum = 0.0
    n_pairs = max(n_v * n_v, 1)

    if model_name == "af3":
        w = disto_ctx.get("half_logits", "weights").to(dev)
        breaks = af3_heads.distogram_bin_edges(num_bins=w.shape[-1], device=dev)
        is_c = af3_heads.contact_bin_mask(breaks).to(torch.float32)
        contiguous_v = bool(n_v == int(pair_arm.shape[0]) or torch.equal(v_dev, torch.arange(n_v, device=dev)))
        p_arm_v = pair_arm[:n_v, :n_v] if contiguous_v else pair_arm[v_dev][:, v_dev]

        for r0 in range(0, n_v, band_rows):
            r1 = min(r0 + band_rows, n_v)
            l_rows = linear(p_arm_v[r0:r1].float(), w)
            l_cols = linear(p_arm_v[:, r0:r1].float(), w).transpose(0, 1)
            logits_arm = l_rows + l_cols
            log_p_arm = F.log_softmax(logits_arm, dim=-1)
            p_arm = log_p_arm.exp()
            contact_v[r0:r1] = (p_arm * is_c).sum(dim=-1).cpu()
            if entropy_v is not None and overflow_v is not None:
                p_log_p = torch.where(p_arm > 0, p_arm * log_p_arm, torch.zeros_like(p_arm))
                entropy_v[r0:r1] = (-p_log_p.sum(dim=-1)).clamp_min(0.0).cpu()
                overflow_v[r0:r1] = (logits_arm.argmax(dim=-1) == (logits_arm.shape[-1] - 1)).cpu()
                del p_log_p
            if pair_ref_v is not None:
                rr = pair_ref_v[r0:r1].to(dev, dtype=torch.float32)
                rc = pair_ref_v[:, r0:r1].to(dev, dtype=torch.float32)
                logits_ref = linear(rr, w) + linear(rc, w).transpose(0, 1)
                log_p_ref = F.log_softmax(logits_ref, dim=-1)
                kl_sum += float((log_p_ref.exp() * (log_p_ref - log_p_arm)).sum().item())
                del rr, rc, logits_ref, log_p_ref
            del l_rows, l_cols, logits_arm, log_p_arm, p_arm
        kl_val = round(kl_sum / n_pairs, 6) if pair_ref_v is not None else None
        if return_anatomy:
            assert entropy_v is not None and overflow_v is not None
            return contact_v, kl_val, entropy_v, overflow_v
        return contact_v, kl_val

    if model_name == "boltz2":
        p_disto = disto_ctx.scope("distogram_module")
        contiguous_v = bool(n_v == int(pair_arm.shape[0]) or torch.equal(v_dev, torch.arange(n_v, device=dev)))
        p_arm_v = pair_arm[:n_v, :n_v] if contiguous_v else pair_arm[v_dev][:, v_dev]
        for r0 in range(0, n_v, band_rows):
            r1 = min(r0 + band_rows, n_v)
            logits_arm = boltz2_embedders.distogram_rows(p_disto, p_arm_v[r0:r1].float(), p_arm_v[:, r0:r1].float())
            log_p_arm = F.log_softmax(logits_arm, dim=-1)
            contact_v[r0:r1] = boltz2_heads.contact_mass(logits_arm).cpu()
            if entropy_v is not None and overflow_v is not None:
                p_arm = log_p_arm.exp()
                p_log_p = torch.where(p_arm > 0, p_arm * log_p_arm, torch.zeros_like(p_arm))
                entropy_v[r0:r1] = (-p_log_p.sum(dim=-1)).clamp_min(0.0).cpu()
                overflow_v[r0:r1] = (logits_arm.argmax(dim=-1) == (logits_arm.shape[-1] - 1)).cpu()
                del p_arm, p_log_p
            if pair_ref_v is not None:
                rr = pair_ref_v[r0:r1].to(dev, dtype=torch.float32)
                rc = pair_ref_v[:, r0:r1].to(dev, dtype=torch.float32)
                logits_ref = boltz2_embedders.distogram_rows(p_disto, rr, rc)
                log_p_ref = F.log_softmax(logits_ref, dim=-1)
                kl_sum += float((log_p_ref.exp() * (log_p_ref - log_p_arm)).sum().item())
                del rr, rc, logits_ref, log_p_ref
            del logits_arm, log_p_arm
        kl_val = round(kl_sum / n_pairs, 6) if pair_ref_v is not None else None
        if return_anatomy:
            assert entropy_v is not None and overflow_v is not None
            return contact_v, kl_val, entropy_v, overflow_v
        return contact_v, kl_val

    raise ValueError(f"unsupported model {model_name!r}")


@dataclass
class ReferenceCapture:
    model_name: str
    case_name: str
    bio: BioLabels
    blocks: list[Any]
    policy: FastPolicy
    conventions: Any
    extra_logit_bias: torch.Tensor | None
    disto_ctx: Any
    pair_in_cpu: torch.Tensor
    single_in_cpu: torch.Tensor
    pair_mask_cpu: torch.Tensor
    seq_mask_cpu: torch.Tensor
    final_pair_v_cpu: torch.Tensor
    final_single_v_cpu: torch.Tensor
    final_contact_v_cpu: torch.Tensor
    final_dgram_entropy_v_cpu: torch.Tensor | None
    final_dgram_overflow63_v_cpu: torch.Tensor | None
    r0_contact_v_cpu: torch.Tensor | None
    r0_tile_mass_64: torch.Tensor | None
    recycles: int
    steps: int
    samples: int
    ref_wall_s: float


def _run_fold_forward(
    model_name: str,
    params: Any,
    config: Any,
    batch: Mapping[str, torch.Tensor],
    args: argparse.Namespace,
    *,
    recycles: int,
    steps: int,
    samples: int,
    af3_model: AF3Model | None = None,
    tracker: e2e_driver._PhaseTracker | None = None,
) -> dict[str, Any]:
    """Run one AF3 or Boltz-2 E2E fold with paired CPU RNG draws and optional phase tracking."""
    mark = (lambda nm: tracker.mark(nm)) if tracker is not None else (lambda _nm: None)
    if model_name == "af3":
        if af3_model is None:
            policy = FastPolicy(
                backend=args.backend,
                dtype=torch.bfloat16,
                band_rows=int(args.band_rows),
                trimul_band_rows=int(args.trimul_band),
            )
            af3_model = AF3Model(params, config, AF3PrecisionPolicy("official"), fast_policy=policy, offload_whole_trunk=False)
        gen = torch.Generator(device="cpu").manual_seed(int(args.seed))
        gathers = af3_model.atom_gathers(batch)
        embeddings = af3_model.run_trunk(batch, num_recycles=recycles, generator=gen, gathers=gathers)
        mark("trunk")
        sampling: dict[str, Any] = {
            "num_steps": steps,
            "num_samples": samples,
            "attention_backend": args.backend,
            "token_bias_projection": "triton",
            "band_rows": int(args.band_rows),
            "offload_whole": True,
            "cache_dtype": torch.bfloat16,
            "generator": gen,
        }
        if gathers is not None:
            sampling["gathers"] = gathers
        try:
            diff_out = af3_model.sample_diffusion(batch, embeddings, **sampling)
            mark("diffusion")
            restore_pair(embeddings, embeddings["single"].device)
            confidence = af3_model.confidence_heads(batch, embeddings, diff_out["atom_positions"])
            distogram = af3_model.distogram_head(batch, embeddings)
            out = {"diffusion_samples": diff_out, "distogram": distogram, **confidence}
            out.update(af3_model.confidence_scores(batch, confidence))
            mark("heads")
            return out
        finally:
            close_pair(embeddings)

    b2_prec = boltz2_model.Boltz2Precision(
        "native", backend=args.backend, band_rows=int(args.band_rows), trimul_band_rows=int(args.trimul_band)
    )
    offload = parse_offload("pair:diffusion+confidence", gate70.BOLTZ2_RULES, mode="recompute")
    draws = boltz2_dm.SamplerDraws(generator=torch.Generator(device="cpu").manual_seed(int(args.seed) + 1))
    return boltz2_model.fold(
        params,
        batch,
        recycling_steps=recycles,
        sampling_steps=steps,
        samples=samples,
        msa_indices=None,
        draws=draws,
        mode="recompute",
        precision=b2_prec,
        config=config,
        offload=offload,
        phase_hook=(lambda nm: mark("heads" if nm == "confidence" else nm)) if tracker is not None else None,
    )


def run_reference_fold_and_capture(
    model_name: str,
    case: bench_driver.CaseSpec,
    args: argparse.Namespace,
    device: torch.device,
    *,
    smoke: bool = False,
) -> ReferenceCapture:
    """Run one exact BF16 reference fold, extract ``BioLabels``, and capture final-recycle stack inputs."""
    t0 = time.perf_counter()
    default_rec = DEFAULT_AF3_RECYCLES if model_name == "af3" else DEFAULT_BOLTZ2_RECYCLES
    recycles = 1 if smoke else (default_rec if args.recycles is None else int(args.recycles))
    steps = 20 if smoke else (200 if args.steps is None else int(args.steps))
    samples = 1 if smoke else (5 if args.samples is None else int(args.samples))

    load_ns = argparse.Namespace(
        model=model_name,
        release="preview2",
        seed=int(args.seed),
        weights=args.weights,
        band_rows=int(args.band_rows),
        trimul_band=int(args.trimul_band),
        backend=args.backend,
    )
    wpath = e2e_driver._resolve_weights_path(model_name, args.weights)
    if wpath is None:
        raise FileNotFoundError(f"missing weights env var for {model_name}")
    params, config = e2e_driver._load_model_params(load_ns, device, wpath)
    bpath = case.batch_for(model_name)
    if bpath is None or not bpath.is_file():
        raise FileNotFoundError(f"missing {model_name} batch for case {case.name}: {bpath}")
    batch, _, _ = e2e_driver._load_batch_from_path(model_name, bpath, device)

    af3_model: AF3Model | None = None
    if model_name == "af3":
        policy = FastPolicy(
            backend=args.backend, dtype=torch.bfloat16, band_rows=int(args.band_rows), trimul_band_rows=int(args.trimul_band)
        )
        af3_model = AF3Model(params, config, AF3PrecisionPolicy("official"), fast_policy=policy, offload_whole_trunk=False)
        disto_ctx: Any = af3_model.distogram_scope
    else:
        disto_ctx = params

    orig_pf_stack = trunk_gpu.pairformer_stack
    cap: dict[str, Any] = {
        "pass_idx": -1,
        "blocks": None,
        "policy": None,
        "conventions": None,
        "extra_logit_bias": None,
        "pair_in_cpu": None,
        "single_in_cpu": None,
        "pair_mask_cpu": None,
        "seq_mask_cpu": None,
        "final_pair_v_cpu": None,
        "final_single_v_cpu": None,
        "final_contact_v_cpu": None,
        "final_dgram_entropy_v_cpu": None,
        "final_dgram_overflow63_v_cpu": None,
        "r0_contact_v_cpu": None,
        "r0_tile_mass_64": None,
    }

    @torch.no_grad()
    def capture_pf_stack(blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace=False, extra_logit_bias=None):
        if len(blocks) < MAIN_TRUNK_MIN_BLOCKS:
            return orig_pf_stack(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )
        cap["pass_idx"] += 1
        p_idx = int(cap["pass_idx"])
        v_idx = (
            (seq_mask.reshape(-1) > 0.5).nonzero(as_tuple=False).squeeze(-1)
            if seq_mask is not None
            else (pair_mask.diagonal() > 0.5).nonzero(as_tuple=False).squeeze(-1)
        )
        is_final = p_idx == recycles

        if is_final:
            cap["blocks"] = list(blocks)
            cap["policy"] = policy
            cap["conventions"] = conventions
            cap["extra_logit_bias"] = extra_logit_bias.detach().cpu().clone() if extra_logit_bias is not None else None
            cap["pair_in_cpu"] = pair.detach().cpu().clone()
            cap["single_in_cpu"] = single.detach().cpu().clone()
            cap["pair_mask_cpu"] = pair_mask.detach().cpu().clone()
            cap["seq_mask_cpu"] = seq_mask.detach().cpu().clone()

        if p_idx == 0:
            # Capture recycle-0 64x64 TriAttn tile mass averaged across the 8 sampled blocks
            # using the same sample_rows (24 if n_v <= 2500 else 16) as probe_block_anatomy.
            sampled = set(sampled_blocks_8(len(blocks)))
            r0_sample_rows = 24 if int(v_idx.numel()) <= 2500 else 16
            act = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
            s_act = trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False)
            tile_sum: torch.Tensor | None = None
            tile_cnt = 0
            for b_i, blk in enumerate(blocks):
                if b_i in sampled:
                    tm = _compute_triattn_64x64_tile_mass(
                        act,
                        pair_mask,
                        blk.pair.triangle_attention_starting,
                        v_idx,
                        conventions=conventions,
                        sample_rows=r0_sample_rows,
                    )
                    tile_sum = tm if tile_sum is None else (tile_sum + tm)
                    tile_cnt += 1
                act, s_act = trunk_gpu._pairformer_iteration(
                    blk, act, pair_mask, s_act, seq_mask, policy, conventions, extra_logit_bias
                )
            out_p, out_s = act, s_act
            if tile_sum is not None and tile_cnt > 0:
                cap["r0_tile_mass_64"] = tile_sum / float(tile_cnt)
            c_r0, _ = _compute_contact_and_kl(
                model_name, disto_ctx, out_p, None, v_idx, band_rows=int(args.band_rows)
            )
            cap["r0_contact_v_cpu"] = c_r0
        else:
            out_p, out_s = orig_pf_stack(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )

        if is_final:
            cap["final_pair_v_cpu"] = out_p[v_idx][:, v_idx].detach().cpu().clone()
            cap["final_single_v_cpu"] = out_s[v_idx].detach().cpu().clone()
            c_fin, _, dgram_ent_v, dgram_ovf63_v = _compute_contact_and_kl(
                model_name, disto_ctx, out_p, None, v_idx, band_rows=int(args.band_rows), return_anatomy=True
            )
            cap["final_contact_v_cpu"] = c_fin
            cap["final_dgram_entropy_v_cpu"] = dgram_ent_v
            cap["final_dgram_overflow63_v_cpu"] = dgram_ovf63_v
        return out_p, out_s

    with _patched_attrs([(trunk_gpu, "pairformer_stack", capture_pf_stack)]):
        out = _run_fold_forward(
            model_name,
            params,
            config,
            batch,
            args,
            recycles=recycles,
            steps=steps,
            samples=samples,
            af3_model=af3_model,
        )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    bio = extract_bio_labels(model_name, batch, out, contact_probs_v=cap["final_contact_v_cpu"])
    bio.save(args.out / "bio_labels" / f"{model_name}_{case.name}.pt")
    del out, batch
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if cap["pair_in_cpu"] is None or cap["blocks"] is None:
        raise RuntimeError(f"failed to capture final-recycle Pairformer inputs for {model_name}/{case.name}")

    return ReferenceCapture(
        model_name=model_name,
        case_name=case.name,
        bio=bio,
        blocks=cap["blocks"],
        policy=cap["policy"],
        conventions=cap["conventions"],
        extra_logit_bias=cap["extra_logit_bias"],
        disto_ctx=disto_ctx,
        pair_in_cpu=cap["pair_in_cpu"],
        single_in_cpu=cap["single_in_cpu"],
        pair_mask_cpu=cap["pair_mask_cpu"],
        seq_mask_cpu=cap["seq_mask_cpu"],
        final_pair_v_cpu=cap["final_pair_v_cpu"],
        final_single_v_cpu=cap["final_single_v_cpu"],
        final_contact_v_cpu=cap["final_contact_v_cpu"],
        final_dgram_entropy_v_cpu=cap["final_dgram_entropy_v_cpu"],
        final_dgram_overflow63_v_cpu=cap["final_dgram_overflow63_v_cpu"],
        r0_contact_v_cpu=cap["r0_contact_v_cpu"],
        r0_tile_mass_64=cap["r0_tile_mass_64"],
        recycles=recycles,
        steps=steps,
        samples=samples,
        ref_wall_s=round(time.perf_counter() - t0, 2),
    )


# ------------------------------------------------------------------ Stage 1 Driver


def run_stage_anatomy(
    ref: ReferenceCapture,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    """Replay final-recycle Pairformer once to run Modules A, B, C across 8 sampled blocks + full trajectory."""
    t0 = time.perf_counter()
    bio = ref.bio
    n_blocks = len(ref.blocks)
    sampled = set(sampled_blocks_8(n_blocks))
    same_chain_v = bio.asym_v[:, None] == bio.asym_v[None, :]
    tok_cat_2d = torch.where(same_chain_v, torch.zeros_like(same_chain_v, dtype=torch.int8), torch.ones_like(same_chain_v, dtype=torch.int8))

    act = ref.pair_in_cpu.to(device=device, dtype=ref.policy.dtype).clone()
    single = ref.single_in_cpu.to(device=device, dtype=ref.policy.single_track_dtype).clone()
    pair_mask = ref.pair_mask_cpu.to(device=device)
    seq_mask = ref.seq_mask_cpu.to(device=device)
    extra_bias = ref.extra_logit_bias.to(device=device) if ref.extra_logit_bias is not None else None
    v_dev = bio.valid_idx.to(device=device)
    n_v = bio.n_valid
    contiguous_v = bool(n_v == int(act.shape[0]) or torch.equal(v_dev, torch.arange(n_v, device=device)))

    sampled_records: dict[str, Any] = {}
    trajectory: list[dict[str, Any]] = []
    final_tile_sum: torch.Tensor | None = None
    final_tile_cnt = 0

    z_prev_cpu = torch.empty((n_v, n_v, int(act.shape[-1])), dtype=act.dtype, device="cpu")
    for b_idx, blk in enumerate(ref.blocks):
        if b_idx in sampled:
            rec, tile_m = probe_block_anatomy(
                act,
                pair_mask,
                blk,
                bio,
                conventions=ref.conventions,
                chunk_rows=int(args.chunk_rows),
                trimul_rows=64 if n_v <= 2500 else 48,
                triattn_rows=24 if n_v <= 2500 else 16,
                dgram_entropy_v=ref.final_dgram_entropy_v_cpu,
                dgram_overflow63_v=ref.final_dgram_overflow63_v_cpu,
            )
            rec["block"] = b_idx
            sampled_records[str(b_idx)] = rec
            final_tile_sum = tile_m if final_tile_sum is None else (final_tile_sum + tile_m)
            final_tile_cnt += 1

        # Reuse one host buffer across all blocks to avoid repeated 4 GiB host allocations at 4k.
        z_cur_v = act[:n_v, :n_v] if contiguous_v else act[v_dev][:, v_dev]
        z_prev_cpu.copy_(z_cur_v, non_blocking=False)
        act, single = trunk_gpu._pairformer_iteration(
            blk, act, pair_mask, single, seq_mask, ref.policy, ref.conventions, extra_bias
        )
        z_after_v = act[:n_v, :n_v] if contiguous_v else act[v_dev][:, v_dev]

        num_sq = 0.0
        den_sq = 0.0
        for r0 in range(0, n_v, int(args.chunk_rows)):
            r1 = min(r0 + int(args.chunk_rows), n_v)
            zb = z_prev_cpu[r0:r1].to(device=device, dtype=torch.float32)
            za = z_after_v[r0:r1].float()
            num_sq += float((za - zb).square().sum().item())
            den_sq += float(zb.square().sum().item())
            del zb, za
        dz_rel = math.sqrt(num_sq) / math.sqrt(max(den_sq, 1e-30))

        z_svd_b, _ = spatial_gram_svd_3d(z_after_v, ranks=(16, 32), col_chunk=int(args.chunk_rows))
        c_b, _ = _compute_contact_and_kl(
            ref.model_name, ref.disto_ctx, act, None, v_dev, band_rows=int(args.band_rows)
        )
        cj = _score_contact_jaccard(c_b, ref.final_contact_v_cpu, tok_cat_2d)
        trajectory.append(
            {
                "block": b_idx,
                "dz_over_z": round(dz_rel, 5),
                "z_effective_rank": z_svd_b["effective_rank"],
                "z_effective_rank_energy": z_svd_b["effective_rank_energy"],
                "z_cum_r16": z_svd_b["cum_energy"]["r16"],
                "z_cum_r32": z_svd_b["cum_energy"]["r32"],
                "j50_all_vs_final": cj["j50_all"],
                "j50_inter_vs_final": cj["j50_inter"],
            }
        )
        del c_b

    cross_recycle: dict[str, Any] = {
        "r0_vs_final_triattn_top20_tile64_jaccard": None,
        "r0_vs_final_dgram_top20_contact_jaccard": None,
        "r0_vs_final_dgram_j50_all": None,
        "r0_vs_final_dgram_j50_inter": None,
    }
    if ref.r0_tile_mass_64 is not None and final_tile_sum is not None and final_tile_cnt > 0:
        final_tile_mean = final_tile_sum / float(final_tile_cnt)
        cross_recycle["r0_vs_final_triattn_top20_tile64_jaccard"] = topk_jaccard(ref.r0_tile_mass_64, final_tile_mean, 0.20)
    if ref.r0_contact_v_cpu is not None:
        cross_recycle["r0_vs_final_dgram_top20_contact_jaccard"] = topk_jaccard(
            ref.r0_contact_v_cpu, ref.final_contact_v_cpu, 0.20
        )
        r0_cj = _score_contact_jaccard(ref.r0_contact_v_cpu, ref.final_contact_v_cpu, tok_cat_2d)
        cross_recycle["r0_vs_final_dgram_j50_all"] = r0_cj["j50_all"]
        cross_recycle["r0_vs_final_dgram_j50_inter"] = r0_cj["j50_inter"]

    bio_summary: dict[str, Any] = {
        "clash_wall_lt5A_frac": bio.composition["clash_wall_lt5A_frac"],
        "clash_wall_lt5A_off_diag_frac": bio.composition["clash_wall_lt5A_off_diag_frac"],
        "overflow_bin63_frac": (
            round(float(ref.final_dgram_overflow63_v_cpu.float().mean().item()), 6)
            if ref.final_dgram_overflow63_v_cpu is not None
            else None
        ),
        "dgram_entropy_mean": (
            round(float(ref.final_dgram_entropy_v_cpu.mean().item()), 5)
            if ref.final_dgram_entropy_v_cpu is not None
            else None
        ),
        "msa_conservation_t0": (
            {
                "msa_profile_available": True,
                "entropy_median": round(float(bio.msa_entropy_v.median().item()), 5),
                "gap_frac_median": round(float(bio.msa_gap_frac_v.median().item()), 5),
                "entropy_vs_plddt": _pearson_and_spearman(bio.msa_entropy_v, bio.plddt_v),
                "gap_frac_vs_plddt": _pearson_and_spearman(bio.msa_gap_frac_v, bio.plddt_v),
            }
            if bio.msa_profile_available and bio.msa_entropy_v is not None and bio.msa_gap_frac_v is not None
            else {"msa_profile_available": False}
        ),
        "contact_deg_source": bio.contact_deg_source,
        "z_frobenius_asym_ratio_median": (
            round(
                statistics.median(
                    b["biochemical_indicators"]["z_asymmetry"]["frobenius_asym_ratio"] for b in sampled_records.values()
                ),
                6,
            )
            if sampled_records
            else None
        ),
        "trimul_a_hub20_err_share_median": (
            round(
                statistics.median(
                    b["biochemical_indicators"]["relay_contact_hubs_k20"]["trimul_a_hub20_err_energy_share"]
                    for b in sampled_records.values()
                ),
                6,
            )
            if sampled_records
            else None
        ),
        "trimul_b_hub20_err_share_median": (
            round(
                statistics.median(
                    b["biochemical_indicators"]["relay_contact_hubs_k20"]["trimul_b_hub20_err_energy_share"]
                    for b in sampled_records.values()
                ),
                6,
            )
            if sampled_records
            else None
        ),
    }

    del act, single, pair_mask, seq_mask, extra_bias
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model": ref.model_name,
        "case": ref.case_name,
        "n_blocks": n_blocks,
        "sampled_blocks": sorted(sampled),
        "recycles": ref.recycles,
        "ref_wall_s": ref.ref_wall_s,
        "anatomy_wall_s": round(time.perf_counter() - t0, 2),
        "composition": bio.composition,
        "biochemical_summary": bio_summary,
        "sampled_block_anatomy": sampled_records,
        "block_trajectory": trajectory,
        "cross_recycle_stability": cross_recycle,
    }


# ------------------------------------------------------------------ Stage 2a Driver (18 Causal Arms) & Verdicts


def _compute_bucket_pair_rel_rmse(
    pair_arm_v: torch.Tensor,
    pair_ref_v: torch.Tensor,
    bio: BioLabels,
    *,
    chunk_rows: int = 128,
) -> tuple[float, dict[str, float | None]]:
    """Streaming overall and per-bucket pair rel-RMSE between ``pair_arm_v`` (GPU/CPU) and ``pair_ref_v`` (CPU)."""
    n_v = bio.n_valid
    masks = {
        "contact_8A": bio.d3d < 8.0,
        "interface_8A": bio.buckets_6["inter_chain_interface_8A"],
        "tertiary_contact_8A": bio.buckets_6["tertiary_contact_8A"],
        "distant_bulk": bio.buckets_6["distant_bulk_gt16A"],
    }
    all_num = 0.0
    all_den = 0.0
    b_num = {k: 0.0 for k in masks}
    b_den = {k: 0.0 for k in masks}
    b_cnt = {k: int(m.sum().item()) for k, m in masks.items()}

    for r0 in range(0, n_v, chunk_rows):
        r1 = min(r0 + chunk_rows, n_v)
        pa = pair_arm_v[r0:r1].detach().cpu().float()
        pr = pair_ref_v[r0:r1].detach().cpu().float()
        diff_sq = (pa - pr).square().sum(dim=-1)
        ref_sq = pr.square().sum(dim=-1)
        all_num += float(diff_sq.sum().item())
        all_den += float(ref_sq.sum().item())
        for k, m2d in masks.items():
            ms = m2d[r0:r1]
            if bool(ms.any()):
                b_num[k] += float(diff_sq[ms].sum().item())
                b_den[k] += float(ref_sq[ms].sum().item())
        del pa, pr, diff_sq, ref_sq

    overall = round(math.sqrt(all_num) / math.sqrt(max(all_den, 1e-30)), 6)
    by_b: dict[str, float | None] = {}
    for k in masks:
        by_b[k] = round(math.sqrt(b_num[k]) / math.sqrt(max(b_den[k], 1e-30)), 6) if b_cnt[k] > 0 else None
    return overall, by_b


def run_stage_causal(
    ref: ReferenceCapture,
    scopes: Sequence[str],
    args: argparse.Namespace,
    device: torch.device,
    *,
    arms: Sequence[Gate76Arm] = CAUSAL_ARMS,
) -> dict[str, Any]:
    """Run causal arms across ``scopes`` via full Pairformer replay from final-recycle inputs."""
    bio = ref.bio
    n_blocks = len(ref.blocks)
    same_chain_v = bio.asym_v[:, None] == bio.asym_v[None, :]
    tok_cat_2d = torch.where(same_chain_v, torch.zeros_like(same_chain_v, dtype=torch.int8), torch.ones_like(same_chain_v, dtype=torch.int8))
    idx_v = torch.arange(bio.n_valid)
    diag_v = (idx_v[:, None] - idx_v[None, :]).abs() <= 1

    pair_mask = ref.pair_mask_cpu.to(device=device)
    seq_mask = ref.seq_mask_cpu.to(device=device)
    extra_bias = ref.extra_logit_bias.to(device=device) if ref.extra_logit_bias is not None else None
    v_dev = bio.valid_idx.to(device=device)

    results_by_scope: dict[str, dict[str, Any]] = {}
    for scope in scopes:
        scope_arms: dict[str, Any] = {}
        for arm in arms:
            prot_v, prot_k_v, mask_seed = build_arm_protect_masks(arm.name, bio, seed=int(args.seed))
            exact_blocks = sum(1 for b in range(n_blocks) if is_exact_block(arm, b, n_blocks))
            exact_block_frac = exact_blocks / float(max(n_blocks, 1))
            if arm.mask_kind in HUB_K_MASK_KINDS and scope == "compute_nvfp4" and prot_k_v is not None:
                spatial_prot_frac = float((diag_v | prot_k_v[None, :]).float().mean().item())
            else:
                spatial_prot_frac = float(prot_v.float().mean().item()) if prot_v is not None else 0.0
            eff_prot_frac = exact_block_frac + (1.0 - exact_block_frac) * spatial_prot_frac

            act = ref.pair_in_cpu.to(device=device, dtype=ref.policy.dtype).clone()
            single = ref.single_in_cpu.to(device=device, dtype=ref.policy.single_track_dtype).clone()
            counts: dict[str, int] = {}

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with patch_gate76_trunk(
                arm,
                scope,
                prot_v=prot_v,
                prot_k_v=prot_k_v,
                bio=bio,
                counts=counts,
                chunk_rows=int(args.chunk_rows),
                min_blocks=1,
                seed=int(args.seed),
            ):
                out_p, out_s = trunk_gpu.pairformer_stack(
                    ref.blocks,
                    act,
                    single,
                    pair_mask,
                    seq_mask,
                    policy=ref.policy,
                    conventions=ref.conventions,
                    inplace=True,
                    extra_logit_bias=extra_bias,
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            wall_s = round(time.perf_counter() - t0, 3)

            n_v = bio.n_valid
            contiguous_v = bool(n_v == int(out_p.shape[0]) or torch.equal(v_dev, torch.arange(n_v, device=device)))
            p_arm_v = out_p[:n_v, :n_v] if contiguous_v else out_p[v_dev][:, v_dev]
            pair_rmse, bucket_rmse = _compute_bucket_pair_rel_rmse(
                p_arm_v, ref.final_pair_v_cpu, bio, chunk_rows=int(args.chunk_rows)
            )
            single_rmse = _rel_rmse(out_s[v_dev].detach().cpu(), ref.final_single_v_cpu)
            c_arm, dgram_kl = _compute_contact_and_kl(
                ref.model_name,
                ref.disto_ctx,
                out_p,
                ref.final_pair_v_cpu,
                v_dev,
                band_rows=int(args.band_rows),
            )
            cj = _score_contact_jaccard(c_arm, ref.final_contact_v_cpu, tok_cat_2d)

            scope_arms[arm.name] = {
                "arm": arm.name,
                "scope": scope,
                "protected_frac": round(eff_prot_frac, 6),
                "spatial_protected_frac": round(spatial_prot_frac, 6),
                "k_hub_protected_frac": round(float(prot_k_v.float().mean().item()), 6) if prot_k_v is not None else None,
                "exact_block_frac": round(exact_block_frac, 6),
                "mask_seed": mask_seed,
                "pair_rel_rmse": pair_rmse,
                "bucket_pair_rel_rmse": bucket_rmse,
                "single_rel_rmse": single_rmse,
                "j50_all": cj["j50_all"],
                "j50_inter": cj["j50_inter"],
                "dgram_kl": dgram_kl,
                "wall_s": wall_s,
                "counts": counts,
            }
            print(
                f"[gate76-causal] {ref.model_name}/{ref.case_name}/{scope}/{arm.name}: "
                f"prot={eff_prot_frac:.3f} pair_rmse={pair_rmse:.5f} single_rmse={single_rmse:.5f} "
                f"J50={cj['j50_all']:.4f}/{cj['j50_inter']:.4f} KL={dgram_kl} ({wall_s:.1f}s)",
                flush=True,
            )
            del act, single, out_p, out_s, p_arm_v, c_arm
            if device.type == "cuda":
                torch.cuda.empty_cache()

        results_by_scope[scope] = scope_arms

    del pair_mask, seq_mask, extra_bias
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results_by_scope


def _finite_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def evaluate_gate76_verdicts(
    scope_arms: Mapping[str, Mapping[str, Any]],
    composition: Mapping[str, Any],
    *,
    rel_margin: float = 0.05,
    kl_regress_tol: float = 0.02,
    pos_ctrl_min_rmse: float = 0.02,
) -> dict[str, Any]:
    """Compute crisp PASS / KILL / UNRESOLVED / UNDERPOWERED verdicts for Hypotheses A, B, C, D, and Synergy AB."""
    ctrl = scope_arms.get("ctrl_bf16")
    pos = scope_arms.get("pos_ctrl_nvfp4_all")
    diag = scope_arms.get("baseline_diag_only")

    ctrl_err = _finite_float(ctrl.get("pair_rel_rmse")) if ctrl is not None else None
    ctrl_ok = bool(ctrl_err is not None and ctrl_err < 1e-5)
    ctrl_strict_1e6 = bool(ctrl_err is not None and ctrl_err < 1e-6)

    pos_err = _finite_float(pos.get("pair_rel_rmse")) if pos is not None else None
    pos_j50 = _finite_float(pos.get("j50_all", 1.0)) if pos is not None else 1.0
    pos_kl = _finite_float(pos.get("dgram_kl")) if pos is not None else 0.0
    pos_degraded = bool(
        pos is not None
        and (
            pos_err is None
            or pos_err >= pos_ctrl_min_rmse
            or (pos_j50 is None or pos_j50 <= 0.98)
            or (pos_kl is None or pos_kl >= 0.01)
        )
    )

    def _rel_gain(cand_name: str, ctrl_name: str) -> float | None:
        c_row, b_row = scope_arms.get(cand_name), scope_arms.get(ctrl_name)
        if c_row is None or b_row is None:
            return None
        c_err = _finite_float(c_row.get("pair_rel_rmse"))
        b_err = _finite_float(b_row.get("pair_rel_rmse"))
        if c_err is None:
            return float("-inf")
        if b_err is None:
            return 1.0
        return (b_err - c_err) / max(b_err, 1e-12)

    def _kl_ok(cand_name: str, ctrl_name: str) -> bool:
        c_row, b_row = scope_arms.get(cand_name), scope_arms.get(ctrl_name)
        if c_row is None or b_row is None:
            return False
        ck_raw, bk_raw = c_row.get("dgram_kl"), b_row.get("dgram_kl")
        if ck_raw is None or bk_raw is None:
            return True
        ck, bk = _finite_float(ck_raw), _finite_float(bk_raw)
        if ck is None:
            return False
        if bk is None:
            return True
        return ck <= bk * (1.0 + kl_regress_tol) + 1e-6

    def _judge(cand_name: str, required_ctrls: Sequence[str], *, underpowered: bool = False) -> dict[str, Any]:
        if underpowered:
            return {"verdict": "UNDERPOWERED", "candidate": cand_name, "gains": {}}
        if not ctrl_ok or not pos_degraded:
            return {
                "verdict": "UNRESOLVED",
                "candidate": cand_name,
                "reason": "control_or_positive_control_guard_failed",
                "gains": {},
            }
        cand_row = scope_arms.get(cand_name)
        if cand_row is not None and _finite_float(cand_row.get("pair_rel_rmse")) is None:
            return {
                "verdict": "KILL",
                "candidate": cand_name,
                "reason": "nonfinite_candidate_rmse",
                "gains": {},
                "kl_ok": {},
            }
        gains: dict[str, float | None] = {}
        kl_checks: dict[str, bool] = {}
        for cn in required_ctrls:
            g = _rel_gain(cand_name, cn)
            gains[cn] = None if g is None else (g if not math.isfinite(g) else round(g, 4))
            kl_checks[cn] = _kl_ok(cand_name, cn)
        if any(g is None for g in gains.values()):
            return {"verdict": "UNRESOLVED", "candidate": cand_name, "reason": "missing_arm", "gains": gains}
        # Any KL regression is a strict KILL (never falls through to UNRESOLVED).
        if not all(kl_checks.values()):
            v = "KILL"
        elif all(float(g) >= rel_margin for g in gains.values() if g is not None):
            v = "PASS"
        elif all(float(g) > 0.0 for g in gains.values() if g is not None):
            v = "UNRESOLVED"
        else:
            v = "KILL"
        return {"verdict": v, "candidate": cand_name, "gains": gains, "kl_ok": kl_checks}

    # Hypothesis A: 3D Contact & Interface Sparsity
    ha_12 = _judge(
        "h_a_3d_contact_12A",
        ("pos_ctrl_nvfp4_all", "baseline_diag_only", "h_a_ctrl_random_match", "h_a_ctrl_inverted_distant"),
    )
    ha_8 = _judge(
        "h_a_3d_contact_8A",
        ("pos_ctrl_nvfp4_all", "baseline_diag_only", "h_a_ctrl_random_match", "h_a_ctrl_inverted_distant"),
    )
    err_ha8 = _finite_float(scope_arms["h_a_3d_contact_8A"].get("pair_rel_rmse")) if "h_a_3d_contact_8A" in scope_arms else None
    err_ha12 = _finite_float(scope_arms["h_a_3d_contact_12A"].get("pair_rel_rmse")) if "h_a_3d_contact_12A" in scope_arms else None
    if ha_8["verdict"] == "PASS" and (
        ha_12["verdict"] != "PASS"
        or (err_ha8 is not None and (err_ha12 is None or err_ha8 <= err_ha12))
    ):
        ha_best = ha_8
    else:
        ha_best = ha_12
    ha_best["interface_subcheck"] = "UNDERPOWERED" if composition.get("interface_underpowered") else "POWERED"

    # Hypothesis B: Low-Rank Global Geometry & Non-Zero Means (filter non-finite RMSE before min)
    hb_present = [n for n in ("h_b_mean_centered", "h_b_lowrank_r16", "h_b_lowrank_r32") if n in scope_arms]
    hb_finite = [n for n in hb_present if _finite_float(scope_arms[n].get("pair_rel_rmse")) is not None]
    if hb_finite:
        best_hb_name = min(hb_finite, key=lambda n: float(scope_arms[n]["pair_rel_rmse"]))
        hb_res = _judge(best_hb_name, ("pos_ctrl_nvfp4_all", "baseline_diag_only"))
    elif hb_present:
        hb_res = {
            "verdict": "KILL",
            "candidate": hb_present[0],
            "reason": "all_hb_candidates_nonfinite",
            "gains": {},
            "kl_ok": {},
        }
    else:
        hb_res = {"verdict": "UNRESOLVED", "candidate": None, "gains": {}}

    # Hypothesis C: C1 (Structured Core vs Disorder) + C2 (Late 20% vs Early 20% Blocks)
    c1_res = _judge(
        "h_c_structured_core",
        ("pos_ctrl_nvfp4_all", "baseline_diag_only", "h_c_ctrl_inverted_disorder"),
        underpowered=bool(composition.get("disorder_underpowered", False)),
    )
    c2_res = _judge(
        "h_c_late_blocks_20pct",
        ("pos_ctrl_nvfp4_all", "baseline_diag_only", "h_c_ctrl_early_blocks_20pct"),
    )
    if c1_res["verdict"] == "PASS" or c2_res["verdict"] == "PASS":
        hc_verdict = "PASS"
    elif c1_res["verdict"] == "UNDERPOWERED":
        hc_verdict = "UNDERPOWERED"
    elif c1_res["verdict"] == "UNRESOLVED" or c2_res["verdict"] == "UNRESOLVED":
        hc_verdict = "UNRESOLVED"
    else:
        hc_verdict = "KILL"
    hc_res = {
        "verdict": hc_verdict,
        "c1_spatial_core": c1_res,
        "c2_late_blocks": c2_res,
    }

    # Hypothesis D: Triangle-Relay Contact Hubs deg(k) top-20%
    hd_res = _judge(
        "h_d_relay_hubs_k20",
        ("pos_ctrl_nvfp4_all", "baseline_diag_only", "h_d_ctrl_random_k20", "h_d_ctrl_inverted_k20"),
    )

    # Synergy arm H_AB: must ALSO not regress vs BOTH h_a_3d_contact_12A and h_b_lowrank_r16 individually.
    hab_res = _judge(
        "h_ab_contact12A_plus_mean_r16",
        ("pos_ctrl_nvfp4_all", "baseline_diag_only", "h_a_ctrl_random_match", "h_a_ctrl_inverted_distant"),
    )
    comp_ctrls = ("h_a_3d_contact_12A", "h_b_lowrank_r16")
    comp_gains: dict[str, float | None] = {}
    comp_kl_ok: dict[str, bool] = {}
    for cn in comp_ctrls:
        g = _rel_gain("h_ab_contact12A_plus_mean_r16", cn)
        comp_gains[cn] = None if g is None else (g if not math.isfinite(g) else round(g, 4))
        comp_kl_ok[cn] = _kl_ok("h_ab_contact12A_plus_mean_r16", cn)
    hab_res["component_gains"] = comp_gains
    hab_res["component_kl_ok"] = comp_kl_ok
    if hab_res["verdict"] == "PASS":
        if any(g is None for g in comp_gains.values()):
            hab_res["verdict"] = "UNRESOLVED"
            hab_res["reason"] = "missing_synergy_component"
        elif any(float(g) < 0.0 for g in comp_gains.values() if g is not None) or not all(comp_kl_ok.values()):
            hab_res["verdict"] = "KILL"
            hab_res["reason"] = "regressed_vs_individual_component"
    elif hab_res["verdict"] == "UNRESOLVED" and all(g is not None for g in comp_gains.values()):
        if any(float(g) < 0.0 for g in comp_gains.values() if g is not None) or not all(comp_kl_ok.values()):
            hab_res["verdict"] = "KILL"
            hab_res["reason"] = "regressed_vs_individual_component"

    # Select winner & matched control for Stage 2b L3 (finite RMSE only)
    candidate_pool = [
        ("h_ab_contact12A_plus_mean_r16", hab_res["verdict"], "h_a_ctrl_random_match"),
        ("h_a_3d_contact_12A", ha_12["verdict"], "h_a_ctrl_random_match"),
        ("h_a_3d_contact_8A", ha_8["verdict"], "h_a_ctrl_random_match"),
        (str(hb_res.get("candidate") or ""), hb_res["verdict"], "baseline_diag_only"),
        ("h_c_structured_core", c1_res["verdict"], "h_c_ctrl_inverted_disorder"),
        ("h_c_late_blocks_20pct", c2_res["verdict"], "h_c_ctrl_early_blocks_20pct"),
        ("h_d_relay_hubs_k20", hd_res["verdict"], "h_d_ctrl_random_k20"),
    ]
    passing = [
        item
        for item in candidate_pool
        if item[0] in scope_arms
        and item[1] == "PASS"
        and _finite_float(scope_arms[item[0]].get("pair_rel_rmse")) is not None
    ]
    if passing:
        win_arm, _, win_rand = min(passing, key=lambda x: float(scope_arms[x[0]]["pair_rel_rmse"]))
        win_src = "best_passing_hypothesis_arm"
    else:
        avail = [
            item
            for item in candidate_pool
            if item[0] in scope_arms and _finite_float(scope_arms[item[0]].get("pair_rel_rmse")) is not None
        ]
        if avail:
            win_arm, _, win_rand = min(avail, key=lambda x: float(scope_arms[x[0]]["pair_rel_rmse"]))
            win_src = "lowest_rmse_fallback_no_pass"
        else:
            win_arm, win_rand, win_src = "baseline_diag_only", "pos_ctrl_nvfp4_all", "default_fallback"

    return {
        "margin_origin": "gate_chosen_not_measured_floor",
        "rel_margin": rel_margin,
        "controls": {
            "ctrl_bf16_ok": ctrl_ok,
            "ctrl_bf16_lt_1e6": ctrl_strict_1e6,
            "pos_ctrl_degraded": pos_degraded,
            "baseline_diag_pair_rel_rmse": None if diag is None else diag["pair_rel_rmse"],
        },
        "hypothesis_a": ha_best,
        "hypothesis_b": hb_res,
        "hypothesis_c": hc_res,
        "hypothesis_d": hd_res,
        "synergy_ab": hab_res,
        "recommended_l3_winner": win_arm,
        "recommended_l3_winner_random": win_rand,
        "winner_source": win_src,
    }


evaluate_gate76_causal_verdict = evaluate_gate76_verdicts


# ------------------------------------------------------------------ Plain-English Markdown Report


def render_gate76_report(summary: Mapping[str, Any]) -> str:
    """Render concise plain-English Markdown report (no em dashes)."""

    def _f(v: Any, spec: str = ".4f") -> str:
        return "n/a" if v is None else format(float(v), spec)

    lines = [
        "# Gate 76: AF3-Native Biological and Geometric 4-Bit Error Anatomy Report",
        "",
        f"- Commit: `{summary.get('commit', 'unknown')}`",
        f"- Host: `{summary.get('hostname', 'unknown')}` | GPU: `{summary.get('gpu_name', 'unknown')}`",
        f"- Stage: `{summary.get('stage')}` | Models: `{','.join(summary.get('models', []))}` | Seed: `{summary.get('seed')}`",
        "- Margin origin: `gate_chosen_not_measured_floor` (relative gain >= 5.0% over all required controls with no KL regression).",
        "",
    ]

    anatomy = summary.get("anatomy") or {}
    if anatomy:
        lines.append("## Stage 1: Biological Composition and Error Anatomy")
        lines.append("")
        for key, doc in sorted(anatomy.items()):
            comp = doc["composition"]
            cr = doc["cross_recycle_stability"]
            lines.append(f"### `{key}` (N_valid={comp['N_valid']}, chains={comp['num_chains']})")
            lines.append(
                f"- Distance source: `{comp['distance_source']}` | pLDDT source: `{comp['plddt_source']}` | Top sample: `{comp['top_sample_index']}`"
            )
            lines.append(
                f"- Contacts (<8A / <12A): `{100*comp['contact_8A_frac']:.2f}%` / `{100*comp['contact_12A_frac']:.2f}%` | "
                f"Inter-chain (<8A / <12A): `{100*comp['inter_contact_8A_frac']:.3f}%` / `{100*comp['inter_contact_12A_frac']:.3f}%` "
                f"(interface_underpowered=`{comp['interface_underpowered']}`)"
            )
            lines.append(
                f"- pLDDT core (>=70) / mid (50-70) / disorder (<50): "
                f"`{100*comp['plddt_core_ge70_frac']:.1f}%` / `{100*comp['plddt_mid_50_70_frac']:.1f}%` / `{100*comp['plddt_disorder_lt50_frac']:.1f}%` "
                f"(disorder_underpowered=`{comp['disorder_underpowered']}`)"
            )
            lines.append(
                f"- Cross-recycle Jaccard (r0 vs final): TriAttn top-20% 64x64 tiles=`{_f(cr['r0_vs_final_triattn_top20_tile64_jaccard'])}`, "
                f"Distogram top-20% contacts=`{_f(cr['r0_vs_final_dgram_top20_contact_jaccard'])}`, "
                f"J50 all/inter=`{_f(cr['r0_vs_final_dgram_j50_all'])}` / `{_f(cr['r0_vs_final_dgram_j50_inter'])}`"
            )
            lines.append("")

            # Aggregate sampled blocks for Module A table
            blk_map = doc.get("sampled_block_anatomy") or {}
            if blk_map:
                lines.append("| Bucket | Area % | Z rel-RMSE (med) | TriMul Y rel-RMSE (med) | TriAttn mass % (med) | TriAttn O rel-RMSE (med) |")
                lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
                for bk in BUCKET_NAMES:
                    rows_bk = [b["module_a_3d_buckets"][bk] for b in blk_map.values() if bk in b["module_a_3d_buckets"]]
                    z_vals = [r["z"]["rel_rmse"] for r in rows_bk if r["z"]["rel_rmse"] is not None]
                    y_vals = [r["trimul"]["y"]["rel_rmse"] for r in rows_bk if r["trimul"]["y"]["rel_rmse"] is not None]
                    m_vals = [r["triattn"]["attn_mass_share"] for r in rows_bk if r["triattn"]["attn_mass_share"] is not None]
                    o_vals = [r["triattn"]["rel_rmse"] for r in rows_bk if r["triattn"]["rel_rmse"] is not None]
                    area_p = 100.0 * float(comp["bucket_area_fracs"].get(bk, 0.0))
                    lines.append(
                        f"| `{bk}` | {area_p:.2f}% | "
                        f"{_f(statistics.median(z_vals) if z_vals else None)} | "
                        f"{_f(statistics.median(y_vals) if y_vals else None)} | "
                        f"{_f(100.0 * statistics.median(m_vals) if m_vals else None, '.2f')}% | "
                        f"{_f(statistics.median(o_vals) if o_vals else None)} |"
                    )
                lines.append("")

                # Module B summary across sampled blocks
                z_erank = [b["module_b_lowrank_and_mean"]["svd"]["Z"]["effective_rank"] for b in blk_map.values()]
                rz_erank = [b["module_b_lowrank_and_mean"]["svd"]["R_Z"]["effective_rank"] for b in blk_map.values()]
                z_r16 = [b["module_b_lowrank_and_mean"]["svd"]["Z"]["cum_energy"]["r16"] for b in blk_map.values()]
                z_gam = [b["module_b_lowrank_and_mean"]["gamma_and_anova"]["Z"]["gamma_median"] for b in blk_map.values()]
                z_rc = [b["module_b_lowrank_and_mean"]["gamma_and_anova"]["Z"]["row_col_mean_energy_share"] for b in blk_map.values()]
                r0_red = [
                    v
                    for b in blk_map.values()
                    if (v := b["module_b_lowrank_and_mean"]["peeling_nvfp4_reduction"]["Z"]["r0_mean_centered"]["reduction_pct"]) is not None
                ]
                r16_red = [
                    v
                    for b in blk_map.values()
                    if (v := b["module_b_lowrank_and_mean"]["peeling_nvfp4_reduction"]["Z"]["r16_peeled"]["reduction_pct"]) is not None
                ]
                lines.append(
                    f"- Module B median over {len(blk_map)} blocks: Z erank=`{statistics.median(z_erank):.1f}`, "
                    f"R_Z erank=`{statistics.median(rz_erank):.1f}`, Z top-16 energy=`{100*statistics.median(z_r16):.1f}%`, "
                    f"Z gamma_med=`{statistics.median(z_gam):.3f}`, 2D row+col mean share=`{100*statistics.median(z_rc):.1f}%`, "
                    f"NVFP4 error reduction r=0 / r=16: `{_f(statistics.median(r0_red) if r0_red else None, '.1f')}%` / "
                    f"`{_f(statistics.median(r16_red) if r16_red else None, '.1f')}%`."
                )
                # Pure biochemical indicators summary across sampled blocks
                bio_blocks = [b.get("biochemical_indicators") for b in blk_map.values() if b.get("biochemical_indicators")]
                if bio_blocks:
                    asym_vals = [bb["z_asymmetry"]["frobenius_asym_ratio"] for bb in bio_blocks]
                    ha_vals = [bb["relay_contact_hubs_k20"]["trimul_a_hub20_err_energy_share"] for bb in bio_blocks]
                    hb_vals = [bb["relay_contact_hubs_k20"]["trimul_b_hub20_err_energy_share"] for bb in bio_blocks]
                    lt5_errs = [
                        v
                        for bb in bio_blocks
                        if bb["clash_and_overflow_z_nvfp4"]["lt5A"] is not None
                        and (v := bb["clash_and_overflow_z_nvfp4"]["lt5A"].get("mean_pair_err_rms")) is not None
                    ]
                    ovf_errs = [
                        v
                        for bb in bio_blocks
                        if bb["clash_and_overflow_z_nvfp4"].get("overflow_bin63") is not None
                        and (v := bb["clash_and_overflow_z_nvfp4"]["overflow_bin63"].get("mean_pair_err_rms")) is not None
                    ]
                    lines.append(
                        f"- Biochemical indicators (med over {len(bio_blocks)} blocks): "
                        f"clash <5A frac=`{100*comp.get('clash_wall_lt5A_frac', 0.0):.2f}%`, "
                        f"Z mean NVFP4 err <5A / bin-63=`{_f(statistics.median(lt5_errs) if lt5_errs else None)}` / "
                        f"`{_f(statistics.median(ovf_errs) if ovf_errs else None)}`, "
                        f"Z asym `||Z-Z^T||_F/||Z||_F`=`{statistics.median(asym_vals):.4f}`, "
                        f"top-20% hub k share of TriMul a/b residual energy=`{100*statistics.median(ha_vals):.1f}%` / `{100*statistics.median(hb_vals):.1f}%`."
                    )
                lines.append("")

    causal = summary.get("causal") or {}
    verdicts = summary.get("verdicts") or {}
    if causal:
        lines.append("## Stage 2a: Causal Perturbation Replay and Verdicts")
        lines.append("")
        for key, scope_map in sorted(causal.items()):
            for scope, arm_map in scope_map.items():
                vd = (verdicts.get(key) or {}).get(scope) or {}
                lines.append(f"### `{key}` / `{scope}`")
                if vd:
                    hd_v = (vd.get("hypothesis_d") or {}).get("verdict", "n/a")
                    lines.append(
                        f"- Verdicts: Hyp A=`{vd['hypothesis_a']['verdict']}` | "
                        f"Hyp B=`{vd['hypothesis_b']['verdict']}` ({vd['hypothesis_b'].get('candidate')}) | "
                        f"Hyp C=`{vd['hypothesis_c']['verdict']}` "
                        f"(C1 core=`{vd['hypothesis_c']['c1_spatial_core']['verdict']}`, "
                        f"C2 late20=`{vd['hypothesis_c']['c2_late_blocks']['verdict']}`) | "
                        f"Hyp D=`{hd_v}` | "
                        f"Synergy AB=`{vd['synergy_ab']['verdict']}`"
                    )
                    lines.append(
                        f"- Recommended L3 winner: `{vd['recommended_l3_winner']}` "
                        f"(matched control: `{vd['recommended_l3_winner_random']}`, source: `{vd['winner_source']}`)"
                    )
                lines.append("")
                lines.append("| Arm | Prot % | Pair RMSE | Contact<8A | Inter<8A | Bulk>=16A | Single RMSE | J50 all | J50 inter | dgram KL | Wall s |")
                lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
                for arm in CAUSAL_ARMS:
                    r = arm_map.get(arm.name)
                    if r is None:
                        continue
                    bb = r["bucket_pair_rel_rmse"]
                    lines.append(
                        f"| `{r['arm']}` | {100*r['protected_frac']:.2f}% | {_f(r['pair_rel_rmse'], '.5f')} | "
                        f"{_f(bb.get('contact_8A'), '.5f')} | {_f(bb.get('interface_8A'), '.5f')} | "
                        f"{_f(bb.get('distant_bulk'), '.5f')} | {_f(r['single_rel_rmse'], '.5f')} | "
                        f"{_f(r['j50_all'])} | {_f(r['j50_inter'])} | {_f(r['dgram_kl'], '.5f')} | {_f(r['wall_s'], '.1f')} |"
                    )
                lines.append("")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ Stage 2b (L3) Subprocess Worker & Scoring


def _is_negative_contrast_arm(
    arm_name: str,
    row: Mapping[str, Any] | None = None,
    negative_contrast_arms: set[str] | None = None,
) -> bool:
    """Whether an L3 arm is a negative contrast (random/inverted/matched control) rather than a candidate."""
    if arm_name in ("control_bf16", "ctrl_bf16"):
        return False
    if row is not None and bool(row.get("is_positive_control")):
        return False
    if arm_name in CAUSAL_ARM_MAP and CAUSAL_ARM_MAP[arm_name].is_positive_control:
        return False
    if "pos_ctrl" in arm_name:
        return False
    if row is not None and bool(row.get("is_negative_contrast")):
        return True
    if negative_contrast_arms is not None and arm_name in negative_contrast_arms:
        return True
    return any(tok in arm_name for tok in ("_random", "_inverted", "_ctrl_", "winner_random"))


def _resolve_l3_arms(
    raw_arms: Sequence[str],
    summary_path: Path,
    model_name: str,
    case_name: str,
    l3_scope: str,
    *,
    allow_fallback: bool = False,
) -> list[tuple[str, str]]:
    """Resolve ``winner``/``winner_random`` aliases to ``(cli_label, actual_arm_name)`` pairs.

    Refuses with ``ValueError`` when Stage 2a produced ``winner_source == 'lowest_rmse_fallback_no_pass'``
    unless ``allow_fallback=True`` (``--allow-fallback-l3``) is passed.
    """
    winner_name = "h_ab_contact12A_plus_mean_r16"
    winner_rand = "h_a_ctrl_random_match"
    if summary_path.is_file():
        doc = json.loads(summary_path.read_text(encoding="utf-8"))
        vd = ((doc.get("verdicts") or {}).get(f"{model_name}/{case_name}") or {}).get(l3_scope)
        if vd is None:
            for scope_v in ((doc.get("verdicts") or {}).get(f"{model_name}/{case_name}") or {}).values():
                vd = scope_v
                break
        if vd is not None:
            win_src = str(vd.get("winner_source") or "")
            winner_name = str(vd.get("recommended_l3_winner") or winner_name)
            winner_rand = str(vd.get("recommended_l3_winner_random") or winner_rand)
            if (
                win_src != "best_passing_hypothesis_arm"
                and not allow_fallback
                and any(n in ("winner", "winner_random") for n in raw_arms)
            ):
                raise ValueError(
                    f"Stage 2a found no passing hypothesis arm for {model_name}/{case_name}/{l3_scope} "
                    f"(winner_source={win_src!r}, fallback={winner_name!r}); refusing to run a killed arm "
                    f"as 'winner' in Stage 2b L3 unless --allow-fallback-l3 is passed"
                )

    resolved: list[tuple[str, str]] = []
    seen: set[str] = set()
    for name in raw_arms:
        if name == "winner":
            actual = winner_name
        elif name == "winner_random":
            actual = winner_rand
        else:
            actual = name
        if actual not in CAUSAL_ARM_MAP:
            raise ValueError(f"unsupported L3 arm {actual!r} (from {name!r})")
        dir_label = "control_bf16" if actual == "ctrl_bf16" else actual
        if dir_label not in seen:
            seen.add(dir_label)
            resolved.append((dir_label, actual))
    return resolved


def _run_l3_worker(args: argparse.Namespace) -> int:
    """Execute one isolated L3 E2E fold with ``patch_gate76_trunk`` and write mmCIF + record.json."""
    model_name = args.worker_model
    actual_arm = CAUSAL_ARM_MAP[args.worker_arm]
    dir_arm = "control_bf16" if actual_arm.name == "ctrl_bf16" else actual_arm.name
    scope = args.worker_scope
    args.model = model_name
    args.seed = int(args.worker_seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested without available CUDA GPU")

    cell_dir = Path(args.worker_cell_dir)
    cell_dir.mkdir(parents=True, exist_ok=True)
    record_path = cell_dir / "record.json"
    status_path = cell_dir / "status.json"
    sig = {
        "gate": "gate76_l3",
        "model": model_name,
        "arm": actual_arm.name,
        "scope": scope,
        "case": args.worker_case,
        "tokens": int(args.worker_tokens),
        "seed": int(args.seed),
        "recycles": int(args.recycles),
        "steps": int(args.steps),
        "samples": int(args.samples),
        "backend": args.backend,
    }
    if args.resume and status_path.is_file() and record_path.is_file():
        st = json.loads(status_path.read_text(encoding="utf-8"))
        if st.get("status") == "fit" and st.get("config_signature") == sig:
            return 0

    bio_path = Path(args.worker_bio_labels) if args.worker_bio_labels else None
    bio = BioLabels.load(bio_path) if (bio_path is not None and bio_path.is_file()) else None
    prot_v = None
    prot_k_v = None
    mask_seed = None
    if actual_arm.mask_kind != "none":
        if bio is None:
            raise FileNotFoundError(f"arm {actual_arm.name} requires saved bio_labels at {bio_path}")
        prot_v, prot_k_v, mask_seed = build_arm_protect_masks(actual_arm.name, bio, seed=int(args.seed))

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    base_record: dict[str, Any] = {
        "schema_version": bench_driver.SCHEMA_VERSION,
        "program": f"resfold-gate76-{actual_arm.name}",
        "resfold_commit": e2e_driver._git_commit(),
        "model": model_name,
        "arm": dir_arm,
        "gate76_arm": actual_arm.name,
        "gate76_scope": scope,
        "mask_seed": mask_seed,
        "is_positive_control": bool(actual_arm.is_positive_control),
        "is_negative_contrast": bool(_is_negative_contrast_arm(actual_arm.name)),
        "emulated_precision_only": True,
        "backend": args.backend,
        "case": args.worker_case,
        "pdb_id": args.worker_pdb_id or None,
        "tokens": int(args.worker_tokens),
        "seed": int(args.seed),
        "device": str(device),
        "gpu_name": gpu_name,
        "allocator": allocator_in_effect(),
        "memory_counter": "torch.cuda.max_memory_allocated" if device.type == "cuda" else "cpu",
        "workload": {
            "recycles": int(args.recycles),
            "trunk_passes": int(args.recycles) + 1,
            "steps": int(args.steps),
            "samples": int(args.samples),
            "warmup": 0,
            "repeats": 1,
            "band_rows": int(args.band_rows),
            "trimul_band": int(args.trimul_band),
        },
        "config_signature": sig,
        "reference_cif": args.worker_ref_cif or None,
        "fold_input": args.worker_fold_input or None,
    }

    try:
        wpath = e2e_driver._resolve_weights_path(model_name, args.weights)
        if wpath is None:
            raise FileNotFoundError(f"missing weights env var for {model_name}")
        params, config = e2e_driver._load_model_params(args, device, wpath)
        batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, Path(args.worker_batch), device)
        base_record["tokens"] = int(tokens_actual)

        tracker = e2e_driver._PhaseTracker(device)
        counts: dict[str, int] = {}
        t0 = time.perf_counter()
        tracker.start_run()

        with patch_gate76_trunk(
            actual_arm,
            scope,
            prot_v=prot_v,
            prot_k_v=prot_k_v,
            bio=bio,
            counts=counts,
            chunk_rows=int(args.chunk_rows),
            seed=int(args.seed),
        ):
            out = _run_fold_forward(
                model_name,
                params,
                config,
                batch,
                args,
                recycles=int(args.recycles),
                steps=int(args.steps),
                samples=int(args.samples),
                tracker=tracker,
            )

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall = tracker.wall_seconds() if device.type == "cuda" else round(time.perf_counter() - t0, 6)
        coords = e2e_driver._extract_coords(model_name, out)
        if not bool(coords.isfinite().all().item()):
            raise ValueError("nonfinite coordinates produced in Gate 76 L3 forward")

        if actual_arm.name == "ctrl_bf16" and bio_path is not None and not bio_path.is_file():
            extract_bio_labels(model_name, batch, out).save(bio_path)

        struct_info = bench_driver.write_predicted_structures(
            model_name=model_name,
            case_name=args.worker_case,
            seed=int(args.seed),
            batch=batch,
            out=out,
            structures_dir=cell_dir / "structures",
            fold_input_path=Path(args.worker_fold_input) if args.worker_fold_input else None,
            top_coords_path=cell_dir / "top_coords.npz",
        )
        norm_phases = {bench_driver._normalize_phase_name(k): v for k, v in tracker.phases.items()}
        all_alloc = [float(v["peak_allocated_gib"]) for v in norm_phases.values() if v.get("peak_allocated_gib") is not None]
        all_resv = [float(v["peak_reserved_gib"]) for v in norm_phases.values() if v.get("peak_reserved_gib") is not None]
        record = {
            **base_record,
            "status": "fit",
            "failure_class": None,
            "first_error_line": None,
            "atoms": struct_info.get("real_atoms"),
            "timing": timing_summary([wall], warmup=False),
            "memory": {
                "peak_allocated_gib": round(max(all_alloc), 6) if all_alloc else None,
                "peak_reserved_gib": round(max(all_resv), 6) if all_resv else None,
            },
            "host_peak_rss_gib": bench_driver._host_peak_rss_gib(),
            "gate76_call_counts": counts,
            "coords_finite": True,
            "structures": struct_info,
        }
        bench_driver._write_json_atomic(record_path, record)
        bench_driver._write_json_atomic(
            status_path,
            {"schema_version": bench_driver.SCHEMA_VERSION, "status": "fit", "config_signature": sig, "record_path": str(record_path)},
        )
        return 0
    except BaseException as exc:
        fclass, fline = bench_driver.classify_failure(exc)
        status = fclass if fclass in ("oom", "host_oom", "timeout", "nonfinite", "setup") else "error"
        bench_driver._write_json_atomic(
            record_path,
            {**base_record, "status": status, "failure_class": fclass, "first_error_line": fline, "coords_finite": False},
        )
        bench_driver._write_json_atomic(
            status_path,
            {"schema_version": bench_driver.SCHEMA_VERSION, "status": status, "failure_class": fclass, "first_error_line": fline, "config_signature": sig},
        )
        print(f"GATE76_L3_WORKER_FAILED [{status}] {model_name}/{actual_arm.name}: {fline}", file=sys.stderr)
        return 3 if fclass == "oom" else 1


def evaluate_gate76_l3_verdict(
    rows: Sequence[Mapping[str, Any]],
    *,
    negative_contrast_arms: Sequence[str] | set[str] | None = None,
    tm_tol: float = 0.015,
    lddt_tol: float = 0.015,
    dockq_tol: float = 0.030,
    bond_margin: int = 5,
    angle_margin: int = 10,
    clash_ratio: float = 1.25,
    clash_margin: int = 10,
) -> dict[str, Any]:
    """Evaluate Gate 76 Stage 2b Level-3 verdict with explicit positive-control and negative-contrast roles.

    - ``control_bf16``: reference control (must fit with valid CCP4 geometry).
    - ``positive_failure_control`` (e.g. ``pos_ctrl_nvfp4_all``): MUST fail the L3 accuracy/geometry bar.
    - ``candidate`` (e.g. ``winner``): MUST pass TM-score, lDDT, CCP4 geometry, and DockQ (when present).
    - ``negative_contrast`` (``winner_random`` and any ``*_random*`` / ``*_inverted*`` / ``*_ctrl_*`` arm):
      evaluated as a contrast against the passing candidate, NEVER required to pass the L3 bar.
    """
    if not rows:
        return {
            "gate": "gate76_l3",
            "go": False,
            "verdict": "NO-GO",
            "reason": "no rows found",
            "margin_origin": "gate_chosen_not_measured_floor",
            "cells": {},
        }

    neg_set = set(negative_contrast_arms) if negative_contrast_arms is not None else set()
    grouped: dict[tuple[str, str], dict[str, Mapping[str, Any]]] = {}
    for r in rows:
        grouped.setdefault((str(r["model"]), str(r["case"])), {})[str(r["arm"])] = r

    cells_out: dict[str, Any] = {}
    all_candidate_ok = True
    all_pos_ctrl_ok = True
    any_candidate = False
    any_pos_ctrl = False
    any_neg_contrast = False

    for (model_name, case_name), arm_map in sorted(grouped.items()):
        cell_key = f"{model_name}/{case_name}"
        ctrl = arm_map.get("control_bf16") or arm_map.get("ctrl_bf16")
        if ctrl is None or ctrl.get("status") != "fit" or ctrl.get("geometry_status") != "ok":
            cells_out[cell_key] = {
                "pass": False,
                "reason": "missing or failed control_bf16",
                "arms": {},
            }
            all_candidate_ok = False
            continue

        ctrl_tm = ctrl.get("tm_score")
        ctrl_lddt = ctrl.get("lddt")
        ctrl_dq = ctrl.get("dockq_global")
        ctrl_clashes = ctrl.get("clashes_top")
        ctrl_bonds = ctrl.get("bond_outliers_top")
        ctrl_angles = ctrl.get("angle_outliers_top")

        arm_verdicts: dict[str, Any] = {}
        cell_ok = True
        cand_rows: list[tuple[str, Mapping[str, Any], dict[str, Any]]] = []
        neg_rows: list[tuple[str, Mapping[str, Any], dict[str, Any]]] = []

        for arm_name, cand in sorted(arm_map.items()):
            if arm_name in ("control_bf16", "ctrl_bf16"):
                continue
            is_pos = bool(
                cand.get(
                    "is_positive_control",
                    CAUSAL_ARM_MAP.get(arm_name, Gate76Arm("")).is_positive_control or ("pos_ctrl" in arm_name),
                )
            )
            is_neg = (not is_pos) and _is_negative_contrast_arm(arm_name, cand, neg_set)
            coords_ok = bool(cand.get("coords_finite", cand.get("status") == "fit"))
            fit_ok = cand.get("status") == "fit" and coords_ok and cand.get("geometry_status") == "ok"
            tm_ok = (
                fit_ok
                and ctrl_tm is not None
                and cand.get("tm_score") is not None
                and float(cand["tm_score"]) >= float(ctrl_tm) - tm_tol
            )
            lddt_ok = (
                fit_ok
                and ctrl_lddt is not None
                and cand.get("lddt") is not None
                and float(cand["lddt"]) >= float(ctrl_lddt) - lddt_tol
            )
            geom_ok = False
            if (
                fit_ok
                and None not in (ctrl_clashes, ctrl_bonds, ctrl_angles)
                and None not in (cand.get("clashes_top"), cand.get("bond_outliers_top"), cand.get("angle_outliers_top"))
            ):
                clash_cap = float(ctrl_clashes) * clash_ratio + clash_margin
                bond_cap = int(ctrl_bonds) + bond_margin
                angle_cap = int(ctrl_angles) + angle_margin
                geom_ok = (
                    float(cand["clashes_top"]) <= clash_cap
                    and int(cand["bond_outliers_top"]) <= bond_cap
                    and int(cand["angle_outliers_top"]) <= angle_cap
                )

            dockq_ok: bool | None = None
            if (
                ctrl.get("dockq_status") == "ok"
                and ctrl_dq is not None
                and cand.get("dockq_status") == "ok"
                and cand.get("dockq_global") is not None
            ):
                dockq_ok = bool(fit_ok and float(cand["dockq_global"]) >= float(ctrl_dq) - dockq_tol)
            elif ctrl.get("dockq_status") == "ok" and cand.get("dockq_status") not in ("not_requested", None):
                dockq_ok = False

            passes_bar = bool(fit_ok and tm_ok and lddt_ok and geom_ok and (dockq_ok is not False))

            common_fields = {
                "fit_ok": fit_ok,
                "tm_ok": tm_ok,
                "lddt_ok": lddt_ok,
                "dockq_ok": dockq_ok,
                "geom_ok": geom_ok,
                "tm_score": cand.get("tm_score"),
                "lddt": cand.get("lddt"),
                "dockq_global": cand.get("dockq_global"),
                "clashes_top": cand.get("clashes_top"),
                "bond_outliers_top": cand.get("bond_outliers_top"),
                "angle_outliers_top": cand.get("angle_outliers_top"),
                "gate76_call_counts": cand.get("gate76_call_counts"),
            }

            if is_pos:
                any_pos_ctrl = True
                guard_caught = not passes_bar
                if not guard_caught:
                    all_pos_ctrl_ok = False
                    cell_ok = False
                arm_verdicts[arm_name] = {
                    "role": "positive_failure_control",
                    "guard_triggered": guard_caught,
                    "pass": guard_caught,
                    **common_fields,
                }
            elif is_neg:
                any_neg_contrast = True
                entry = {
                    "role": "negative_contrast",
                    "passes_l3_bar": passes_bar,
                    "tm_delta": cand.get("tm_delta_vs_control"),
                    "lddt_delta": cand.get("lddt_delta_vs_control"),
                    "dockq_delta": cand.get("dockq_delta_vs_control"),
                    **common_fields,
                }
                arm_verdicts[arm_name] = entry
                neg_rows.append((arm_name, cand, entry))
            else:
                any_candidate = True
                if not passes_bar:
                    all_candidate_ok = False
                    cell_ok = False
                entry = {
                    "role": "candidate",
                    "pass": passes_bar,
                    "ctrl_tm_score": ctrl_tm,
                    "tm_delta": cand.get("tm_delta_vs_control"),
                    "ctrl_lddt": ctrl_lddt,
                    "lddt_delta": cand.get("lddt_delta_vs_control"),
                    "ctrl_dockq_global": ctrl_dq,
                    "dockq_delta": cand.get("dockq_delta_vs_control"),
                    "coord_rmsd_vs_control": cand.get("coord_rmsd_vs_control"),
                    **common_fields,
                }
                arm_verdicts[arm_name] = entry
                cand_rows.append((arm_name, cand, entry))

        # Annotate each negative contrast relative to the cell's primary candidate.
        best_cand = None
        if cand_rows:
            best_cand = max(
                cand_rows,
                key=lambda x: (1 if x[2]["pass"] else 0, float(x[1].get("tm_score") or -1.0)),
            )
        if best_cand is not None:
            bc_name, bc_row, _ = best_cand
            bc_tm = _finite_float(bc_row.get("tm_score"))
            bc_lddt = _finite_float(bc_row.get("lddt"))
            for _, nc_row, nc_entry in neg_rows:
                nc_tm = _finite_float(nc_row.get("tm_score"))
                nc_lddt = _finite_float(nc_row.get("lddt"))
                tm_adv = round(bc_tm - nc_tm, 5) if (bc_tm is not None and nc_tm is not None) else None
                lddt_adv = round(bc_lddt - nc_lddt, 5) if (bc_lddt is not None and nc_lddt is not None) else None
                underperforms = bool(
                    (not nc_entry["passes_l3_bar"])
                    or (tm_adv is not None and tm_adv > 0.0)
                    or (lddt_adv is not None and lddt_adv > 0.0)
                )
                nc_entry["compared_to_candidate"] = bc_name
                nc_entry["candidate_tm_advantage"] = tm_adv
                nc_entry["candidate_lddt_advantage"] = lddt_adv
                nc_entry["underperforms_candidate"] = underperforms

        cells_out[cell_key] = {
            "pass": cell_ok,
            "control": {
                "tm_score": ctrl_tm,
                "lddt": ctrl_lddt,
                "dockq_global": ctrl_dq,
                "clashes_top": ctrl_clashes,
                "bond_outliers_top": ctrl_bonds,
                "angle_outliers_top": ctrl_angles,
            },
            "arms": arm_verdicts,
        }

    go = bool(any_candidate and all_candidate_ok and all_pos_ctrl_ok)
    return {
        "gate": "gate76_l3",
        "go": go,
        "verdict": "GO" if go else "NO-GO",
        "margin_origin": "gate_chosen_not_measured_floor",
        "margins": {
            "tm_tol": tm_tol,
            "lddt_tol": lddt_tol,
            "dockq_tol": dockq_tol,
            "bond_margin": bond_margin,
            "angle_margin": angle_margin,
            "clash_ratio": clash_ratio,
            "clash_margin": clash_margin,
        },
        "positive_control_present": any_pos_ctrl,
        "positive_control_guard_ok": all_pos_ctrl_ok if any_pos_ctrl else None,
        "negative_contrast_present": any_neg_contrast,
        "cells": cells_out,
    }


def _score_l3_folds(args: argparse.Namespace, models: Sequence[str], cases: Sequence[bench_driver.CaseSpec], dir_arms: Sequence[str]) -> dict[str, Any]:
    folds_dir = args.out / "l3_folds"
    payload = bench_driver._score_and_aggregate(
        out_dir=folds_dir,
        models=list(models),
        arms=list(dir_arms),
        cases=cases,
        seeds=(int(args.seed),),
        usalign_bin=args.usalign,
        monlib_dir=args.monlib,
        ceilings=None,
        score_workers=1,
    )
    enriched = gate70.augment_rows_with_records_and_dockq(
        payload["rows"], dockq_bin=args.dockq_bin, dockq_n_cpu=args.dockq_n_cpu
    )
    # Preserve Gate 76 record telemetry (gate76_call_counts, arm/scope metadata, contrast flags).
    for row in enriched:
        rec_path = Path(str(row.get("record_path") or ""))
        if rec_path.is_file():
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            row["gate76_call_counts"] = rec.get("gate76_call_counts")
            row["gate76_arm"] = rec.get("gate76_arm", row.get("arm"))
            row["gate76_scope"] = rec.get("gate76_scope")
            row["mask_seed"] = rec.get("mask_seed")
            row["is_positive_control"] = bool(rec.get("is_positive_control", row.get("is_positive_control", False)))
            row["is_negative_contrast"] = bool(
                rec.get("is_negative_contrast", _is_negative_contrast_arm(str(row.get("arm", "")), rec))
            )

    neg_arms: set[str] = set()
    summary_path = args.out / "gate76_summary.json"
    if summary_path.is_file():
        sdoc = json.loads(summary_path.read_text(encoding="utf-8"))
        for scope_map in (sdoc.get("verdicts") or {}).values():
            for vd in (scope_map or {}).values():
                wr = vd.get("recommended_l3_winner_random")
                if wr:
                    neg_arms.add(str(wr))

    verdict = evaluate_gate76_l3_verdict(enriched, negative_contrast_arms=neg_arms)
    doc = {**verdict, "gate": "gate76_l3", "rows": enriched}
    bench_driver._write_json_atomic(args.out / "gate76_l3_verdict.json", doc)
    return doc


def run_stage_l3(args: argparse.Namespace, models: Sequence[str], cases: Sequence[bench_driver.CaseSpec], scopes: Sequence[str]) -> dict[str, Any]:
    """Run Stage 2b full E2E diffusion folds in isolated subprocesses and score with bioir/USalign/DockQ/CCP4."""
    raw_l3 = bench_driver.parse_csv_strings(args.l3_arms, flag_name="--l3-arms")
    l3_scope = scopes[0]
    folds_dir = args.out / "l3_folds"
    all_dir_arms: list[str] = []

    for model_name in models:
        wl = bench_driver._effective_workload(args, model_name)
        for case in cases:
            resolved = _resolve_l3_arms(
                raw_l3,
                args.out / "gate76_summary.json",
                model_name,
                case.name,
                l3_scope,
                allow_fallback=bool(args.allow_fallback_l3),
            )
            # Ensure control_bf16 runs first if bio_labels does not yet exist.
            resolved.sort(key=lambda pair: 0 if pair[0] == "control_bf16" else 1)
            bio_path = args.out / "bio_labels" / f"{model_name}_{case.name}.pt"
            bpath = case.batch_for(model_name)
            for dir_arm, actual_arm in resolved:
                if dir_arm not in all_dir_arms:
                    all_dir_arms.append(dir_arm)
                cell_dir = folds_dir / model_name / dir_arm / case.name / f"seed-{int(args.seed)}"
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    "--worker-model", model_name,
                    "--worker-arm", actual_arm,
                    "--worker-scope", l3_scope,
                    "--worker-seed", str(int(args.seed)),
                    "--worker-case", case.name,
                    "--worker-pdb-id", case.pdb_id or "",
                    "--worker-tokens", str(case.tokens),
                    "--worker-batch", "" if bpath is None else str(bpath),
                    "--worker-fold-input", "" if case.fold_input is None else str(case.fold_input),
                    "--worker-ref-cif", "" if case.reference_cif is None else str(case.reference_cif),
                    "--worker-bio-labels", str(bio_path),
                    "--worker-cell-dir", str(cell_dir),
                    "--recycles", str(wl["recycles"]),
                    "--steps", str(wl["steps"]),
                    "--samples", str(wl["samples"]),
                    "--band-rows", str(args.band_rows),
                    "--trimul-band", str(args.trimul_band),
                    "--chunk-rows", str(args.chunk_rows),
                    "--device", args.device,
                    "--backend", args.backend,
                    "--out", str(args.out),
                ]
                if args.weights is not None:
                    cmd.extend(["--weights", str(args.weights)])
                if args.resume:
                    cmd.append("--resume")
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                cell_dir.mkdir(parents=True, exist_ok=True)
                (cell_dir / "stdout.log").write_text(proc.stdout or "", encoding="utf-8")
                (cell_dir / "stderr.log").write_text(proc.stderr or "", encoding="utf-8")
                print(f"[gate76-l3] {model_name}/{actual_arm}/{case.name}: rc={proc.returncode}", flush=True)

    if args.score_python is not None and Path(args.score_python).is_file() and os.access(args.score_python, os.X_OK):
        cmd = [
            str(args.score_python),
            str(Path(__file__).resolve()),
            "--score-only",
            "--score-dir-arms", ",".join(all_dir_arms),
            "--prepared-dir", str(args.prepared_dir),
            "--causal-cases", ",".join(c.name for c in cases),
            "--models", ",".join(models),
            "--seed", str(int(args.seed)),
            "--usalign", str(args.usalign),
            "--device", "cpu",
            "--out", str(args.out),
        ]
        if args.monlib is not None:
            cmd.extend(["--monlib", str(args.monlib)])
        if args.dockq_bin is not None:
            cmd.extend(["--dockq-bin", str(args.dockq_bin)])
        if args.dockq_n_cpu is not None:
            cmd.extend(["--dockq-n-cpu", str(int(args.dockq_n_cpu))])
        py_path = f"{REPO_ROOT}:{os.environ['PYTHONPATH']}" if os.environ.get("PYTHONPATH") else str(REPO_ROOT)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu", "PYTHONPATH": py_path, "OMP_NUM_THREADS": "1"}
        proc = subprocess.run(cmd, env=env, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Gate 76 L3 scoring subprocess failed (rc={proc.returncode})")
        return json.loads((args.out / "gate76_l3_verdict.json").read_text(encoding="utf-8"))

    return _score_l3_folds(args, models, cases, all_dir_arms)


# ------------------------------------------------------------------ CPU Dry Self-Check


def run_dry_self_check(args: argparse.Namespace) -> dict[str, Any]:
    """Fast CPU self-check validating patches, biological bucketing, SVD/mean math, masks, and verdicts."""
    gen = torch.Generator(device="cpu").manual_seed(int(args.seed))
    n_v = 32
    coords = torch.randn((n_v, 3), generator=gen) * 14.0
    # Create two chains with an explicit inter-chain contact and a ligand token
    coords[16:19] = coords[0:3] + 4.5
    coords[31] = coords[5] + 4.0
    d3d = torch.cdist(coords, coords)
    asym = torch.cat([torch.zeros(16, dtype=torch.long), torch.ones(15, dtype=torch.long), torch.tensor([2], dtype=torch.long)])
    plddt = torch.cat([torch.full((22,), 85.0), torch.full((6,), 60.0), torch.full((4,), 35.0)])
    is_lig = torch.zeros(n_v, dtype=torch.bool)
    is_lig[31] = True
    is_nuc = torch.zeros(n_v, dtype=torch.bool)

    bio = build_bio_labels_from_tensors(
        model="af3",
        n_full=n_v,
        valid_idx=torch.arange(n_v),
        asym_v=asym,
        d3d=d3d,
        plddt_v=plddt,
        is_ligand=is_lig,
        is_nucleic=is_nuc,
        distance_source="synthetic_dry",
        plddt_source="synthetic_dry",
    )
    bucket_sum = sum(bio.composition["bucket_area_fracs"].values())

    # Synthetic shifted low-rank tensor check for Module B
    u = torch.randn((n_v, 4), generator=gen)
    v = torch.randn((4, n_v * 32), generator=gen)
    x_lr = (u @ v).reshape(n_v, n_v, 32) + 8.0 + 0.05 * torch.randn((n_v, n_v, 32), generator=gen)
    gamma_stats, _ = compute_channel_gamma_and_anova_2d(x_lr)
    svd_stats, _ = spatial_gram_svd_3d(x_lr, ranks=(4, 8, 16))
    peel_stats = measure_peeling_nvfp4_reduction(x_lr, ranks=(8, 16))

    # Verify monkeypatch install and clean restore across all scopes
    orig_refs = (
        trunk_gpu.pairformer_stack,
        trunk_gpu._pairformer_iteration,
        trunk_gpu.pair_updates,
        trunk_gpu.triangle_multiplication,
        trunk_gpu.triangle_attention,
    )
    patch_checks: dict[str, bool] = {}
    prot_12, _ = build_arm_protect_mask("h_a_3d_contact_12A", bio, seed=int(args.seed))
    for sc in VALID_SCOPES:
        counts: dict[str, int] = {}
        with patch_gate76_trunk(CAUSAL_ARM_MAP["h_ab_contact12A_plus_mean_r16"], sc, prot_v=prot_12, bio=bio, counts=counts):
            inside_ok = trunk_gpu.pairformer_stack is not orig_refs[0]
            if sc in ("z_storage", "joint"):
                inside_ok = inside_ok and (trunk_gpu.pair_updates is not orig_refs[2])
            if sc in ("compute_nvfp4", "joint"):
                inside_ok = inside_ok and (trunk_gpu.triangle_multiplication is not orig_refs[3]) and (trunk_gpu.triangle_attention is not orig_refs[4])
        restored_ok = (
            trunk_gpu.pairformer_stack is orig_refs[0]
            and trunk_gpu._pairformer_iteration is orig_refs[1]
            and trunk_gpu.pair_updates is orig_refs[2]
            and trunk_gpu.triangle_multiplication is orig_refs[3]
            and trunk_gpu.triangle_attention is orig_refs[4]
        )
        patch_checks[sc] = bool(inside_ok and restored_ok)

    # Verify random match exact count, symmetry, inverted disjointness, and Hypothesis D hub masks
    m12, _ = build_arm_protect_mask("h_a_3d_contact_12A", bio, seed=int(args.seed))
    mrand, mseed = build_arm_protect_mask("h_a_ctrl_random_match", bio, seed=int(args.seed))
    minv, _ = build_arm_protect_mask("h_a_ctrl_inverted_distant", bio, seed=int(args.seed))
    assert m12 is not None and mrand is not None and minv is not None
    counts_match = int(m12.sum()) == int(mrand.sum()) == int(minv.sum())
    random_sym = bool(torch.equal(mrand, mrand.t()))

    _, hd_k, _ = build_arm_protect_masks("h_d_relay_hubs_k20", bio, seed=int(args.seed))
    _, hd_rand_k, _ = build_arm_protect_masks("h_d_ctrl_random_k20", bio, seed=int(args.seed))
    _, hd_inv_k, _ = build_arm_protect_masks("h_d_ctrl_inverted_k20", bio, seed=int(args.seed))
    assert hd_k is not None and hd_rand_k is not None and hd_inv_k is not None
    hub_k_match = int(hd_k.sum()) == int(hd_rand_k.sum()) == int(hd_inv_k.sum()) > 0

    # White-noise peeling non-degeneracy check along K (P0-1)
    wn = torch.randn((256, 32, 16), generator=gen)
    wn_peel = measure_peeling_nvfp4_reduction(wn, ranks=(32,), col_chunk=32, quant_axis=0)
    wn_non_degen = float(wn_peel["r32_peeled"]["reduction_pct"]) < 50.0

    passed = bool(
        abs(bucket_sum - 1.0) < 1e-4
        and all(patch_checks.values())
        and counts_match
        and random_sym
        and hub_k_match
        and wn_non_degen
        and gamma_stats["gamma_median"] > 1.0
        and peel_stats["r0_mean_centered"]["reduction_pct"] > 0.0
        and peel_stats["r8_peeled"]["reduction_pct"] > peel_stats["r0_mean_centered"]["reduction_pct"]
    )
    dry_doc = {
        "gate": "gate76",
        "mode": "dry",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "passed": passed,
        "num_causal_arms": len(CAUSAL_ARMS),
        "bucket_area_sum": round(bucket_sum, 6),
        "composition": bio.composition,
        "gamma_stats": gamma_stats,
        "svd_stats": svd_stats,
        "peel_stats": peel_stats,
        "white_noise_peel_r32_pct": wn_peel["r32_peeled"]["reduction_pct"],
        "patch_checks": patch_checks,
        "random_mask_seed": mseed,
        "mask_counts_match": counts_match,
        "random_mask_symmetric": random_sym,
        "hub_k_counts_match": hub_k_match,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    bench_driver._write_json_atomic(args.out / "dry_summary.json", dry_doc)
    return dry_doc


# ------------------------------------------------------------------ CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Gate 76: AF3-Native Biological & Geometric 4-Bit Error Anatomy + Causal Perturbation Study",
        allow_abbrev=False,
    )
    p.add_argument("--dry", action="store_true", help="Run fast CPU self-check and exit 0")
    p.add_argument("--stage", default="all", choices=VALID_STAGES)
    p.add_argument("--models", default="af3", help="Comma-separated models (af3, boltz2)")
    p.add_argument("--cases", default="2k_30gd,4k_10fd", help="Comma-separated cases for Stage 1 anatomy")
    p.add_argument("--causal-cases", default="2k_30gd", help="Comma-separated cases for Stage 2a causal / Stage 2b l3")
    p.add_argument("--scopes", default="z_storage,compute_nvfp4", help="Comma-separated scopes (z_storage,compute_nvfp4,joint)")
    p.add_argument("--prepared-dir", type=Path, default=bench_driver.DEFAULT_PREPARED_DIR)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--recycles", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--chunk-rows", type=int, default=128)
    p.add_argument("--backend", default="triton", choices=("triton", "torch"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--usalign", type=str, default=bench_driver.DEFAULT_USALIGN)
    p.add_argument("--monlib", type=Path, default=None)
    p.add_argument("--dockq-bin", type=str, default=None)
    p.add_argument("--dockq-n-cpu", type=int, default=None)
    p.add_argument("--score-python", type=Path, default=None)
    p.add_argument("--l3-arms", default="ctrl_bf16,pos_ctrl_nvfp4_all,winner,winner_random")
    p.add_argument(
        "--allow-fallback-l3",
        action="store_true",
        help="Allow Stage 2b L3 to run a fallback winner when no Stage 2a hypothesis arm passed",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    # Hidden worker / score subprocess flags
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--worker-model", default="af3", choices=SUPPORTED_MODELS, help=argparse.SUPPRESS)
    p.add_argument("--worker-arm", default="ctrl_bf16", choices=tuple(CAUSAL_ARM_MAP), help=argparse.SUPPRESS)
    p.add_argument("--worker-scope", default="z_storage", choices=VALID_SCOPES, help=argparse.SUPPRESS)
    p.add_argument("--worker-seed", type=int, default=1, help=argparse.SUPPRESS)
    p.add_argument("--worker-case", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-pdb-id", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-tokens", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--worker-batch", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-fold-input", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-ref-cif", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-bio-labels", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-cell-dir", default="", help=argparse.SUPPRESS)
    p.add_argument("--score-only", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--score-dir-arms", default="", help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.worker:
        return _run_l3_worker(args)
    if args.score_only:
        models = bench_driver.parse_csv_strings(args.models, flag_name="--models")
        cc_names = bench_driver.parse_csv_strings(args.causal_cases, flag_name="--causal-cases")
        cc_specs = bench_driver.discover_cases(prepared_dir=args.prepared_dir, cases_filter=cc_names)
        d_arms = bench_driver.parse_csv_strings(args.score_dir_arms, flag_name="--score-dir-arms")
        _score_l3_folds(args, models, cc_specs, d_arms)
        return 0

    models = bench_driver.parse_csv_strings(args.models, flag_name="--models")
    bad_m = [m for m in models if m not in SUPPORTED_MODELS]
    if bad_m:
        raise ValueError(f"unsupported --models {bad_m}; expected subset of {SUPPORTED_MODELS}")
    scopes = bench_driver.parse_csv_strings(args.scopes, flag_name="--scopes")
    bad_s = [s for s in scopes if s not in VALID_SCOPES]
    if bad_s:
        raise ValueError(f"unsupported --scopes {bad_s}; expected subset of {VALID_SCOPES}")

    if args.dry:
        doc = run_dry_self_check(args)
        print(f"wrote {args.out / 'dry_summary.json'} (passed={doc['passed']})")
        return 0 if doc["passed"] else 1

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested without available CUDA GPU")
    args.out.mkdir(parents=True, exist_ok=True)

    anatomy_names = bench_driver.parse_csv_strings(args.cases, flag_name="--cases")
    causal_names = bench_driver.parse_csv_strings(args.causal_cases, flag_name="--causal-cases")

    if args.stage == "l3":
        l3_cases = bench_driver.discover_cases(prepared_dir=args.prepared_dir, cases_filter=causal_names)
        run_stage_l3(args, models, l3_cases, scopes)
        return 0

    summary_path = args.out / "gate76_summary.json"
    summary: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if (args.resume and summary_path.is_file())
        else {
            "gate": "gate76",
            "stage": args.stage,
            "commit": _git_head(),
            "hostname": socket.gethostname(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
            "sf_card_bus": os.environ.get("SF_CARD_BUS", ""),
            "models": models,
            "scopes": scopes,
            "seed": int(args.seed),
            "anatomy": {},
            "causal": {},
            "verdicts": {},
        }
    )
    summary["stage"] = args.stage
    summary.update(_query_gpu_stats(device))

    if args.stage == "check":
        chk_cases = bench_driver.discover_cases(prepared_dir=args.prepared_dir, cases_filter=(causal_names[0],))
        ref = run_reference_fold_and_capture(models[0], chk_cases[0], args, device, smoke=True)
        key = f"{models[0]}/{chk_cases[0].name}"
        summary["anatomy"][key] = run_stage_anatomy(ref, args, device)
        chk_arms = (CAUSAL_ARM_MAP["ctrl_bf16"], CAUSAL_ARM_MAP["pos_ctrl_nvfp4_all"])
        summary["causal"][key] = run_stage_causal(ref, (scopes[0],), args, device, arms=chk_arms)
        bench_driver._write_json_atomic(summary_path, summary)
        (args.out / "gate76_report.md").write_text(render_gate76_report(summary), encoding="utf-8")
        print(f"[gate76-check] complete -> {summary_path}", flush=True)
        return 0

    need_anatomy = args.stage in ("anatomy", "all")
    need_causal = args.stage in ("causal", "all")
    wanted_names = list(dict.fromkeys((anatomy_names if need_anatomy else []) + (causal_names if need_causal else [])))
    case_specs = bench_driver.discover_cases(prepared_dir=args.prepared_dir, cases_filter=wanted_names)
    causal_set = set(causal_names)
    anatomy_set = set(anatomy_names)

    for model_name in models:
        for case in case_specs:
            key = f"{model_name}/{case.name}"
            do_a = need_anatomy and (case.name in anatomy_set) and not (args.resume and key in summary["anatomy"])
            do_c = need_causal and (case.name in causal_set) and not (
                args.resume and key in summary["causal"] and all(sc in summary["causal"][key] for sc in scopes)
            )
            if not (do_a or do_c):
                print(f"[gate76] skipping completed {key} (--resume)", flush=True)
                continue

            print(f"[gate76] running reference fold for {key}...", flush=True)
            ref = run_reference_fold_and_capture(model_name, case, args, device, smoke=False)
            if do_a:
                print(f"[gate76] running Stage 1 anatomy for {key}...", flush=True)
                summary["anatomy"][key] = run_stage_anatomy(ref, args, device)
                bench_driver._write_json_atomic(summary_path, summary)
            if do_c:
                missing_scopes = [sc for sc in scopes if not (args.resume and sc in summary["causal"].get(key, {}))]
                print(f"[gate76] running Stage 2a causal for {key} across {missing_scopes}...", flush=True)
                c_res = run_stage_causal(ref, missing_scopes, args, device)
                summary["causal"].setdefault(key, {}).update(c_res)
                summary["verdicts"].setdefault(key, {})
                for sc, arm_map in summary["causal"][key].items():
                    summary["verdicts"][key][sc] = evaluate_gate76_verdicts(arm_map, ref.bio.composition)
                bench_driver._write_json_atomic(summary_path, summary)

            del ref
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    summary.update(_query_gpu_stats(device))
    bench_driver._write_json_atomic(summary_path, summary)
    (args.out / "gate76_report.md").write_text(render_gate76_report(summary), encoding="utf-8")
    print(f"[gate76] complete -> {summary_path} & {args.out / 'gate76_report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
