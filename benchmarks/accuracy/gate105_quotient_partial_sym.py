"""Gate 105: Unified Quotient-Block 2D Pair Runtime for Partial Symmetry ``A_m + B_1`` and Zero-Overhead ``M = 1``.

Standalone verification and runtime prototype strictly outside ``src/`` implementing:

  - **Unified ``QuotientBlockLayout`` + One-Shot CPU Entry Guard (``inspect_quotient_layout``):**
      Covers all three co-folding regimes under one descriptor:
        1. Regime 1 (``pure_am``): ``M >= 2, L_A > 0, L_B = 0`` (exact homomer / ``M_gcd`` cyclic shell).
        2. Regime 2a (``partial_am_b1``): ``M >= 2, L_A > 0, L_B > 0`` with symmetric core ``B_1``
           passing the optimal divisor selector (Pairformer FLOP cut ``>= 1.25x`` and pair VRAM cut
           ``>= 1.15x``) and CPU bond/template/MSA copy-invariance checks.
        3. Regime 3 (``dense_m1``): ``M = 1, L_A = 0, L_B = N`` — zero hooks, zero auxiliary GPU
           allocations, direct bypass to unmodified dense execution. Case 2b (asymmetric partner ``B_1``)
           is detected statically and routed strictly to exact ``dense_m1`` by default.

  - **Case 2a Exact ``2 x 2`` Block-Partitioned Operators (unmodified AF3 and Boltz-2 weights):**
      * ``quotient_trimul_2a`` (outgoing & incoming): ``M - 1`` non-DC modes run decoupled via pure-real
        cyclic DFT (reusing Gate 103); only the ``k = 0`` DC mode couples to ``B`` via the exact 4 sub-GEMMs.
      * ``quotient_triattn_2a`` (starting & ending, both ``bias_from_untransposed=True`` AF3 and
        ``bias_from_untransposed=False`` Boltz-2 conventions): ``A``-slices attend over all ``N`` keys;
        ``B``-slices collapse from ``N`` down to ``L_A + L_B`` via exact ``logsumexp`` + ``ln M`` bias.
      * ``quotient_single_attn_2a``: exact LSE-collapsed ``(L_A + L_B) x (L_A + L_B)`` single-track attention.
      * ``quotient_pairformer_block_2a`` / ``quotient_pairformer_stack_2a``: full Pairformer block/stack.

  - **Honest Case 2b Non-Closure Diagnostic (``probe_case2b_drift``):**
      Verifies exact rank ``<= L_B`` of ``Delta_AA^out`` in FP64 SVD, measures single-op ``TriMul``
      non-circulant Frobenius drift against the exact bilinear product law
      ``sqrt(2*p - p^2) * sqrt(L_B / (M*L_A + L_B)) * sqrt(1 - 1/M)`` with ``p = alpha_asym^2``,
      and quantifies copy-0 vs copy-1 epitope smear across multi-block Pairformer without claiming exactness.

  - **``2 x 2`` Diffusion Token Attention (``quotient_diffusion_bias_attn_ref`` / CuTe dispatcher):**
      Supports both Case 2a (``K_AB = K_BA = 1``) and Case 2b (``K_AB = K_BA = M``) plus ``L_B = 0``.

  - **CLI Stages:** ``--stage check`` (Gate A CPU verification) and ``--stage gate_a_gpu`` (Gate A GPU suite).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES, allocator_in_effect  # noqa: E402

if __name__ == "__main__" and not any(name in os.environ for name in VARIABLES):
    os.environ[VARIABLES[0]] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy import gate102_symmetry_factored_l3_gate as gate102  # noqa: E402
from benchmarks.accuracy import gate103_symfold_e2e_bench as gate103  # noqa: E402
from benchmarks.kernels import _gate105_quotient_l_orb_cute as cute_quotient  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head, _query_gpu_telemetry  # noqa: E402
from src.kernels import constants  # noqa: E402
from src.kernels.constants import ADDITIVE_MASK_VALUE  # noqa: E402
from src.kernels.flash_attention import flash_attention  # noqa: E402
from src.kernels.fused_linear import gated_projection, layer_norm_linear  # noqa: E402
from src.kernels.primitives import layer_norm, linear  # noqa: E402
from src.models.af3 import features as af3_features  # noqa: E402
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS  # noqa: E402
from src.models.boltz2 import trunk as boltz2_trunk  # noqa: E402
from src.ops import attention as attention_ops  # noqa: E402
from src.ops import triangle as triangle_ops  # noqa: E402
from src.ops.weights import PairBiasAttentionWeights, PairLogitsWeights  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402
from src.stacks.conventions import TrunkConventions  # noqa: E402
from src.stacks.weights import (  # noqa: E402
    PairformerBlockWeights,
    TriangleAttentionWeights,
    TriangleMultiplicationWeights,
)

# ------------------------------------------------------------------ Constants

VALID_STAGES: tuple[str, ...] = ("check", "gate_a_gpu")
FLOP_CUT_THRESHOLD: float = 1.25
VRAM_CUT_THRESHOLD: float = 1.15
DEFAULT_TRIMUL_CHANNEL_CHUNK: int = 32
_INV_SQRT2: float = math.sqrt(0.5)
_REF_VECTORIZED_MAX_ELEMS: int = 4_000_000


def _split_int_list(text: str) -> list[int]:
    return [int(tok) for tok in re.split(r"[,+\s]+", str(text).strip()) if tok]


def _split_float_list(text: str) -> list[float]:
    return [float(tok) for tok in re.split(r"[,+\s]+", str(text).strip()) if tok]


def _rel_rmse(got: torch.Tensor, ref: torch.Tensor) -> float:
    g = got.float()
    r = ref.float()
    num = float(torch.linalg.vector_norm(g - r).item())
    den = float(torch.linalg.vector_norm(r).item())
    return num / max(den, 1e-12)


def _max_abs(got: torch.Tensor, ref: torch.Tensor) -> float:
    return float((got.float() - ref.float()).abs().max().item())


# ------------------------------------------------------------------ Exact Analytical Cost Model


def trimul_gemm_flops_per_channel(m: int, l_a: int, l_b: int) -> int:
    """Exact Case 2a ``TriMul`` contraction GEMM FLOPs per channel for ``N = M * L_A + L_B``."""
    n = int(m) * int(l_a) + int(l_b)
    if m <= 1 or l_a <= 0:
        return 2 * (n ** 3)
    la3 = int(l_a) ** 3
    lab3 = (int(l_a) + int(l_b)) ** 3
    if m == 2:
        return 2 * (la3 + lab3)
    if m % 2 == 0:
        return 2 * ((2 * int(m) - 3) * la3 + lab3)
    return 2 * ((2 * int(m) - 2) * la3 + lab3)


def triattn_flops_unit(m: int, l_a: int, l_b: int) -> int:
    """Exact Case 2a ``TriAttn`` cubic FLOP unit (dense = ``N^3``) for ``N = M * L_A + L_B``."""
    n = int(m) * int(l_a) + int(l_b)
    if m <= 1 or l_a <= 0:
        return n ** 3
    return int(l_a) * (n ** 2) + int(l_b) * ((int(l_a) + int(l_b)) ** 2)


def pairformer_cubic_flops_per_channel(m: int, l_a: int, l_b: int) -> int:
    """Exact Case 2a Pairformer block cubic FLOPs per channel (2 TriMuls + 2 TriAttns; dense = ``12 * N^3``)."""
    return 2 * trimul_gemm_flops_per_channel(m, l_a, l_b) + 8 * triattn_flops_unit(m, l_a, l_b)


def pair_vram_elements_per_channel(m: int, l_a: int, l_b: int) -> int:
    """Exact Case 2a pair-grid element count per channel (dense = ``N^2``)."""
    n = int(m) * int(l_a) + int(l_b)
    if m <= 1 or l_a <= 0:
        return n ** 2
    return int(m) * (int(l_a) ** 2) + 2 * int(l_a) * int(l_b) + (int(l_b) ** 2)


def estimate_quotient_savings(m: int, l_a: int, l_b: int) -> dict[str, float]:
    """Return exact Case 2a pair VRAM cut and TriMul / TriAttn / SingleAttn / Pairformer FLOP cuts."""
    n = int(m) * int(l_a) + int(l_b)
    if n <= 0:
        return {
            "vram_cut": 1.0,
            "trimul_cut": 1.0,
            "triattn_cut": 1.0,
            "single_attn_cut": 1.0,
            "pairformer_flop_cut": 1.0,
        }
    dense_vram = float(n ** 2)
    fact_vram = float(pair_vram_elements_per_channel(m, l_a, l_b))
    dense_tm = float(2 * (n ** 3))
    fact_tm = float(trimul_gemm_flops_per_channel(m, l_a, l_b))
    dense_ta = float(n ** 3)
    fact_ta = float(triattn_flops_unit(m, l_a, l_b))
    dense_pf = float(12 * (n ** 3))
    fact_pf = float(pairformer_cubic_flops_per_channel(m, l_a, l_b))
    fact_sa = float((int(l_a) + int(l_b)) ** 2) if (m >= 2 and l_a > 0) else dense_vram
    return {
        "vram_cut": dense_vram / max(fact_vram, 1.0),
        "trimul_cut": dense_tm / max(fact_tm, 1.0),
        "triattn_cut": dense_ta / max(fact_ta, 1.0),
        "single_attn_cut": dense_vram / max(fact_sa, 1.0),
        "pairformer_flop_cut": dense_pf / max(fact_pf, 1.0),
    }


def _positive_divisors_ge_2(n: int) -> list[int]:
    """Return sorted divisors ``d >= 2`` of positive integer ``n``."""
    out: list[int] = []
    if n < 2:
        return out
    r = math.isqrt(n)
    for d in range(2, r + 1):
        if n % d == 0:
            out.append(d)
            q = n // d
            if q != d:
                out.append(q)
    out.append(n)
    return sorted(set(out))


def select_quotient_divisor(
    entity_copy_counts: Mapping[int, int],
    entity_lengths: Mapping[int, int],
    uniform_by_entity: Mapping[int, bool],
    *,
    entity_total_tokens: Mapping[int, int] | None = None,
    flop_cut_min: float = FLOP_CUT_THRESHOLD,
    vram_cut_min: float = VRAM_CUT_THRESHOLD,
) -> dict[str, Any] | None:
    """Select optimal shell order ``d* >= 2`` minimizing Case 2a Pairformer FLOPs subject to FLOP/VRAM guards."""
    cand_divs: set[int] = set()
    for eid, cnt in entity_copy_counts.items():
        if uniform_by_entity.get(eid, False) and int(cnt) >= 2:
            cand_divs.update(_positive_divisors_ge_2(int(cnt)))
    if not cand_divs:
        return None

    best: dict[str, Any] | None = None
    best_key: tuple[int, float, int] | None = None
    for d in sorted(cand_divs):
        shell_ents = tuple(
            sorted(
                eid for eid, cnt in entity_copy_counts.items()
                if uniform_by_entity.get(eid, False) and (int(cnt) % d == 0)
            )
        )
        core_ents = tuple(sorted(eid for eid in entity_copy_counts if eid not in shell_ents))
        l_a = sum((int(entity_copy_counts[eid]) // d) * int(entity_lengths[eid]) for eid in shell_ents)
        l_b = sum(
            int(entity_total_tokens[eid])
            if entity_total_tokens is not None
            else int(entity_copy_counts[eid]) * int(entity_lengths[eid])
            for eid in core_ents
        )
        if l_a <= 0:
            continue
        savings = estimate_quotient_savings(d, l_a, l_b)
        if savings["pairformer_flop_cut"] < float(flop_cut_min) or savings["vram_cut"] < float(vram_cut_min):
            continue
        pf_flops = pairformer_cubic_flops_per_channel(d, l_a, l_b)
        # Minimize Pairformer FLOPs; tie-break by larger VRAM cut, then larger d.
        cand_key = (pf_flops, -savings["vram_cut"], -d)
        if best_key is None or cand_key < best_key:
            best_key = cand_key
            best = {
                "m": int(d),
                "l_a": int(l_a),
                "l_b": int(l_b),
                "shell_entities": shell_ents,
                "core_entities": core_ents,
                "pairformer_flops_per_ch": int(pf_flops),
                **savings,
            }
    return best


# ------------------------------------------------------------------ Unified QuotientBlockLayout & CPU Entry Guard


@dataclass(frozen=True)
class QuotientBlockLayout:
    """Unified descriptor covering Regime 1 (``pure_am``), Regime 2 (``partial_am_b1``), and Regime 3 (``dense_m1``)."""

    regime: str  # "pure_am" | "partial_am_b1" | "dense_m1"
    sub_regime: str  # "pure_am" | "case2a" | "dense_m1"
    m: int
    l_a: int
    l_b: int
    n_val: int
    n_pad: int
    k_aa: int
    k_ab: int
    k_ba: int
    group_type: str  # "cyclic" | "toeplitz_exact" | "dense"
    unit_idx: torch.Tensor | None  # [M, L_A] long, None for dense_m1
    core_idx: torch.Tensor | None  # [L_B] long, None for dense_m1 or L_B == 0
    lut_aa: torch.Tensor | None  # [M, M] int32, None for dense_m1
    lut_ab: torch.Tensor | None  # [M] int32, None for dense_m1 or L_B == 0
    lut_ba: torch.Tensor | None  # [M] int32, None for dense_m1 or L_B == 0
    tok_region: torch.Tensor | None  # [N_pad] int8 (0=A, 1=B, -1=pad), None for dense_m1
    tok_to_copy: torch.Tensor | None  # [N_pad] long (0..M-1 for A, -1 otherwise), None for dense_m1
    tok_to_local: torch.Tensor | None  # [N_pad] long (0..L_A-1 for A, 0..L_B-1 for B), None for dense_m1
    entity_copy_counts: dict[int, int]
    entity_lengths: dict[int, int]
    shell_entities: tuple[int, ...]
    core_entities: tuple[int, ...]
    estimated_flop_cut: float
    estimated_vram_cut: float
    detected_case2b: bool = False
    fallback_reason: str | None = None

    @property
    def install_hooks(self) -> bool:
        """Strictly False for Regime 3 ``dense_m1`` (zero hooks, zero GPU allocs)."""
        return self.regime != "dense_m1"

    @property
    def is_dense_m1(self) -> bool:
        return self.regime == "dense_m1"


def _make_dense_m1_layout(
    n_val: int,
    n_pad: int,
    entity_copy_counts: dict[int, int],
    entity_lengths: dict[int, int],
    *,
    detected_case2b: bool = False,
    fallback_reason: str | None = None,
) -> QuotientBlockLayout:
    """Emit Regime 3 ``dense_m1`` with zero auxiliary tensors and zero hook installation."""
    return QuotientBlockLayout(
        regime="dense_m1",
        sub_regime="dense_m1",
        m=1,
        l_a=0,
        l_b=int(n_val),
        n_val=int(n_val),
        n_pad=int(n_pad),
        k_aa=0,
        k_ab=0,
        k_ba=0,
        group_type="dense",
        unit_idx=None,
        core_idx=None,
        lut_aa=None,
        lut_ab=None,
        lut_ba=None,
        tok_region=None,
        tok_to_copy=None,
        tok_to_local=None,
        entity_copy_counts=dict(entity_copy_counts),
        entity_lengths=dict(entity_lengths),
        shell_entities=(),
        core_entities=tuple(sorted(entity_copy_counts.keys())),
        estimated_flop_cut=1.0,
        estimated_vram_cut=1.0,
        detected_case2b=bool(detected_case2b),
        fallback_reason=fallback_reason,
    )


def _extract_entity_chains_fast(
    asym_id: torch.Tensor,
    entity_id: torch.Tensor,
    sym_id: torch.Tensor,
) -> list[dict[str, Any]]:
    """O(N) chain extraction on CPU metadata (fast run-length path with fragmented-chain fallback)."""
    a = asym_id.detach().cpu().long()
    e = entity_id.detach().cpu().long()
    s = sym_id.detach().cpu().long()
    n = int(a.numel())
    if n == 0:
        return []
    if n == 1:
        return [{
            "asym_id": int(a[0].item()),
            "entity_id": int(e[0].item()),
            "sym_id": int(s[0].item()),
            "length": 1,
            "start": 0,
            "stop": 1,
            "indices": None,
        }]

    changes = torch.nonzero(a[1:] != a[:-1], as_tuple=False).squeeze(-1) + 1
    starts = [0] + changes.tolist()
    stops = changes.tolist() + [n]
    run_aids = [int(a[st].item()) for st in starts]

    if len(set(run_aids)) == len(run_aids):
        chains: list[dict[str, Any]] = []
        for aid, st, sp in zip(run_aids, starts, stops, strict=True):
            chains.append({
                "asym_id": aid,
                "entity_id": int(e[st].item()),
                "sym_id": int(s[st].item()),
                "length": int(sp - st),
                "start": int(st),
                "stop": int(sp),
                "indices": None,
            })
        return chains

    # Rare fragmented-chain fallback (non-contiguous tokens sharing one asym_id)
    chains_frag: list[dict[str, Any]] = []
    for aid in torch.unique(a, sorted=True).tolist():
        idx = torch.nonzero(a == aid, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue
        first = int(idx[0].item())
        chains_frag.append({
            "asym_id": int(aid),
            "entity_id": int(e[first].item()),
            "sym_id": int(s[first].item()),
            "length": int(idx.numel()),
            "start": None,
            "stop": None,
            "indices": idx,
        })
    return chains_frag


def _chain_indices(ch: Mapping[str, Any]) -> torch.Tensor:
    idx = ch["indices"]
    if idx is not None:
        return idx
    return torch.arange(int(ch["start"]), int(ch["stop"]), dtype=torch.long)


def _summarize_chains(
    chains: Sequence[Mapping[str, Any]],
) -> tuple[
    dict[int, list[Mapping[str, Any]]],
    dict[int, int],
    dict[int, int],
    dict[int, bool],
    dict[int, int],
]:
    by_entity: dict[int, list[Mapping[str, Any]]] = {}
    for ch in chains:
        by_entity.setdefault(int(ch["entity_id"]), []).append(ch)
    counts: dict[int, int] = {}
    ent_lens: dict[int, int] = {}
    uniform_by_ent: dict[int, bool] = {}
    ent_totals: dict[int, int] = {}
    for eid, chs in sorted(by_entity.items()):
        counts[eid] = len(chs)
        lens = {int(c["length"]) for c in chs}
        uniform_by_ent[eid] = len(lens) == 1
        ent_lens[eid] = int(chs[0]["length"]) if uniform_by_ent[eid] else int(max(lens))
        ent_totals[eid] = sum(int(c["length"]) for c in chs)
    return by_entity, counts, ent_lens, uniform_by_ent, ent_totals


def _build_candidate_partition_cpu(
    by_entity: Mapping[int, Sequence[Mapping[str, Any]]],
    valid_idx_cpu: torch.Tensor,
    n_pad: int,
    sel: Mapping[str, Any],
    *,
    group_type: str = "cyclic",
) -> tuple[
    torch.Tensor,  # unit_idx [M, L_A]
    torch.Tensor | None,  # core_idx [L_B]
    torch.Tensor,  # lut_aa [M, M]
    torch.Tensor | None,  # lut_ab [M]
    torch.Tensor | None,  # lut_ba [M]
    torch.Tensor,  # tok_region [N_pad]
    torch.Tensor,  # tok_to_copy [N_pad]
    torch.Tensor,  # tok_to_local [N_pad]
    int,  # k_aa
]:
    m = int(sel["m"])
    shell_ents: tuple[int, ...] = tuple(sel["shell_entities"])
    core_ents: tuple[int, ...] = tuple(sel["core_entities"])

    unit_rows: list[torch.Tensor] = []
    sorted_shell: dict[int, list[Mapping[str, Any]]] = {
        eid: sorted(by_entity[eid], key=lambda c: (int(c["sym_id"]), int(c["asym_id"])))
        for eid in shell_ents
    }
    for u in range(m):
        parts: list[torch.Tensor] = []
        for eid in shell_ents:
            chs = sorted_shell[eid]
            k_e = len(chs) // m
            for r in range(k_e):
                parts.append(valid_idx_cpu[_chain_indices(chs[u * k_e + r])])
        unit_rows.append(torch.cat(parts, dim=0))
    unit_idx = torch.stack(unit_rows, dim=0).long().contiguous()  # [M, L_A]
    l_a = int(unit_idx.shape[1])

    core_parts: list[torch.Tensor] = []
    for eid in core_ents:
        for ch in sorted(by_entity[eid], key=lambda c: (int(c["sym_id"]), int(c["asym_id"]))):
            core_parts.append(valid_idx_cpu[_chain_indices(ch)])
    core_idx = torch.cat(core_parts, dim=0).long().contiguous() if core_parts else None
    l_b = 0 if core_idx is None else int(core_idx.numel())

    u_grid = torch.arange(m, dtype=torch.int32)[:, None]
    v_grid = torch.arange(m, dtype=torch.int32)[None, :]
    if group_type == "cyclic":
        k_aa = m
        lut_aa = ((v_grid - u_grid) % m).to(torch.int32).contiguous()
    elif group_type == "toeplitz_exact":
        k_aa = 2 * m - 1
        lut_aa = ((v_grid - u_grid) + (m - 1)).to(torch.int32).contiguous()
    else:
        raise ValueError(f"unsupported group_type {group_type!r}; expected 'cyclic' or 'toeplitz_exact'")

    lut_ab = torch.zeros((m,), dtype=torch.int32) if l_b > 0 else None
    lut_ba = torch.zeros((m,), dtype=torch.int32) if l_b > 0 else None

    tok_region = torch.full((int(n_pad),), -1, dtype=torch.int8)
    tok_to_copy = torch.full((int(n_pad),), -1, dtype=torch.long)
    tok_to_local = torch.zeros((int(n_pad),), dtype=torch.long)
    la_arange = torch.arange(l_a, dtype=torch.long)
    for u in range(m):
        tok_region[unit_idx[u]] = 0
        tok_to_copy[unit_idx[u]] = u
        tok_to_local[unit_idx[u]] = la_arange
    if core_idx is not None and l_b > 0:
        tok_region[core_idx] = 1
        tok_to_local[core_idx] = torch.arange(l_b, dtype=torch.long)

    return unit_idx, core_idx, lut_aa, lut_ab, lut_ba, tok_region, tok_to_copy, tok_to_local, k_aa


def build_quotient_layout(
    asym_id: torch.Tensor,
    entity_id: torch.Tensor,
    sym_id: torch.Tensor,
    valid_idx: torch.Tensor | None = None,
    n_pad: int | None = None,
    *,
    device: torch.device | str = "cpu",
    group_type: str = "cyclic",
    flop_cut_min: float = FLOP_CUT_THRESHOLD,
    vram_cut_min: float = VRAM_CUT_THRESHOLD,
) -> QuotientBlockLayout:
    """Build unified ``QuotientBlockLayout`` from stoichiometry metadata (no bond/template/MSA guard)."""
    n_val = int(asym_id.numel())
    eff_n_pad = n_val if n_pad is None else int(n_pad)
    if n_val == 0:
        return _make_dense_m1_layout(0, eff_n_pad, {}, {}, fallback_reason="empty_tokens")

    chains = _extract_entity_chains_fast(asym_id, entity_id, sym_id)
    by_entity, counts, ent_lens, uniform_by_ent, ent_totals = _summarize_chains(chains)

    if max(counts.values(), default=0) < 2:
        return _make_dense_m1_layout(n_val, eff_n_pad, counts, ent_lens, fallback_reason="m1_no_repeated_entity")

    sel = select_quotient_divisor(
        counts,
        ent_lens,
        uniform_by_ent,
        entity_total_tokens=ent_totals,
        flop_cut_min=flop_cut_min,
        vram_cut_min=vram_cut_min,
    )
    if sel is None:
        return _make_dense_m1_layout(n_val, eff_n_pad, counts, ent_lens, fallback_reason="below_cost_threshold")

    v_cpu = torch.arange(n_val, dtype=torch.long) if valid_idx is None else valid_idx.detach().cpu().long()
    unit_idx, core_idx, lut_aa, lut_ab, lut_ba, tok_region, tok_to_copy, tok_to_local, k_aa = (
        _build_candidate_partition_cpu(by_entity, v_cpu, eff_n_pad, sel, group_type=group_type)
    )
    dev = torch.device(device)
    m = int(sel["m"])
    l_a = int(unit_idx.shape[1])
    l_b = 0 if core_idx is None else int(core_idx.numel())
    assert m * l_a + l_b == n_val, f"quotient partition mismatch: M={m}, L_A={l_a}, L_B={l_b}, n_val={n_val}"
    regime = "pure_am" if l_b == 0 else "partial_am_b1"
    sub_regime = "pure_am" if l_b == 0 else "case2a"
    return QuotientBlockLayout(
        regime=regime,
        sub_regime=sub_regime,
        m=m,
        l_a=l_a,
        l_b=l_b,
        n_val=n_val,
        n_pad=eff_n_pad,
        k_aa=k_aa,
        k_ab=1 if l_b > 0 else 0,
        k_ba=1 if l_b > 0 else 0,
        group_type=group_type,
        unit_idx=unit_idx.to(device=dev),
        core_idx=None if core_idx is None else core_idx.to(device=dev),
        lut_aa=lut_aa.to(device=dev),
        lut_ab=None if lut_ab is None else lut_ab.to(device=dev),
        lut_ba=None if lut_ba is None else lut_ba.to(device=dev),
        tok_region=tok_region.to(device=dev),
        tok_to_copy=tok_to_copy.to(device=dev),
        tok_to_local=tok_to_local.to(device=dev),
        entity_copy_counts=counts,
        entity_lengths=ent_lens,
        shell_entities=tuple(sel["shell_entities"]),
        core_entities=tuple(sel["core_entities"]),
        estimated_flop_cut=float(sel["pairformer_flop_cut"]),
        estimated_vram_cut=float(sel["vram_cut"]),
        detected_case2b=False,
        fallback_reason=None,
    )


def _check_edges_copy_invariant(
    edges: torch.Tensor,  # [E, 2] or [E, 3] (or [1, E, 2] / [1, E, 3]) on CPU
    m: int,
    tok_region: torch.Tensor,
    tok_to_copy: torch.Tensor,
    tok_to_local: torch.Tensor,
) -> tuple[bool, int]:
    """O(E) check that AA edges are cyclically invariant and AB/BA edges are copy-invariant across ``0..M-1``."""
    e_cpu = edges.detach().cpu().long()
    if e_cpu.ndim == 3:
        if int(e_cpu.shape[0]) != 1:
            raise ValueError(f"expected leading batch dim 1 for 3D edge list, got shape {tuple(e_cpu.shape)}")
        e_cpu = e_cpu[0]
    if e_cpu.ndim != 2 or int(e_cpu.shape[1]) not in (2, 3):
        raise ValueError(f"expected edge list with shape [E, 2] or [E, 3], got {tuple(e_cpu.shape)}")
    if int(e_cpu.shape[0]) == 0:
        return True, 0

    has_type = int(e_cpu.shape[1]) == 3
    n_pad = int(tok_region.numel())
    aa_by_u: list[set[tuple[int, int, int, int]]] = [set() for _ in range(m)]
    ab_by_u: list[set[tuple[int, int, int]]] = [set() for _ in range(m)]
    ba_by_v: list[set[tuple[int, int, int]]] = [set() for _ in range(m)]
    n_valid = 0
    for row in e_cpu.tolist():
        p = int(row[0])
        q = int(row[1])
        btype = int(row[2]) if has_type else 1
        if p < 0 or q < 0 or p >= n_pad or q >= n_pad:
            continue
        rp = int(tok_region[p].item())
        rq = int(tok_region[q].item())
        if rp < 0 or rq < 0:
            continue
        n_valid += 1
        lp = int(tok_to_local[p].item())
        lq = int(tok_to_local[q].item())
        if rp == 0 and rq == 0:
            up = int(tok_to_copy[p].item())
            uq = int(tok_to_copy[q].item())
            aa_by_u[up].add(((uq - up) % m, lp, lq, btype))
        elif rp == 0 and rq == 1:
            up = int(tok_to_copy[p].item())
            ab_by_u[up].add((lp, lq, btype))
        elif rp == 1 and rq == 0:
            uq = int(tok_to_copy[q].item())
            ba_by_v[uq].add((lp, lq, btype))
    aa_ok = all(aa_by_u[u] == aa_by_u[0] for u in range(1, m))
    ab_ok = all(ab_by_u[u] == ab_by_u[0] for u in range(1, m))
    ba_ok = all(ba_by_v[u] == ba_by_v[0] for u in range(1, m))
    return bool(aa_ok and ab_ok and ba_ok), n_valid


def _check_dense_pair_copy_invariant(
    mat: torch.Tensor,  # [N_pad, N_pad, ...] on CPU
    m: int,
    unit_idx: torch.Tensor,
    core_idx: torch.Tensor | None,
) -> bool:
    """Verify dense pairwise matrix ``mat`` is block-circulant on ``AA`` and copy-invariant on ``AB``/``BA``."""
    is_float = mat.is_floating_point()
    for h in range(m):
        ref_aa = mat[unit_idx[0]][:, unit_idx[h]]
        for u in range(1, m):
            cand_aa = mat[unit_idx[u]][:, unit_idx[(u + h) % m]]
            if is_float:
                if not torch.allclose(ref_aa.float(), cand_aa.float(), atol=1e-5, rtol=1e-5):
                    return False
            elif not torch.equal(ref_aa, cand_aa):
                return False
    if core_idx is not None and core_idx.numel() > 0:
        ref_ab = mat[unit_idx[0]][:, core_idx]
        ref_ba = mat[core_idx][:, unit_idx[0]]
        for u in range(1, m):
            cand_ab = mat[unit_idx[u]][:, core_idx]
            cand_ba = mat[core_idx][:, unit_idx[u]]
            if is_float:
                if not torch.allclose(ref_ab.float(), cand_ab.float(), atol=1e-5, rtol=1e-5):
                    return False
                if not torch.allclose(ref_ba.float(), cand_ba.float(), atol=1e-5, rtol=1e-5):
                    return False
            else:
                if not torch.equal(ref_ab, cand_ab) or not torch.equal(ref_ba, cand_ba):
                    return False
    return True


def _squeeze_dense_pair_2d(val: torch.Tensor, n_pad: int) -> torch.Tensor:
    """Normalize ``[B, N, N, 1]``, ``[B, N, N]``, ``[N, N, 1]``, or ``[N, N]`` pair tensor to ``[N, N, ...]``."""
    t = val.detach().cpu()
    if t.ndim == 4:
        t = t[0]
    elif t.ndim == 3 and int(t.shape[0]) == 1 and int(t.shape[1]) == n_pad and int(t.shape[2]) == n_pad:
        t = t[0]
    if t.ndim == 3 and int(t.shape[-1]) == 1:
        t = t.squeeze(-1)
    return t


def _check_bonds_copy_invariant(
    batch: Mapping[str, torch.Tensor],
    model_name: str,
    n_pad: int,
    m: int,
    unit_idx: torch.Tensor,
    core_idx: torch.Tensor | None,
    tok_region: torch.Tensor,
    tok_to_copy: torch.Tensor,
    tok_to_local: torch.Tensor,
) -> tuple[bool, dict[str, Any]]:
    """Verify covalent-bond ``C_M`` invariance across ``AA``, ``AB``, and ``BA`` (including Boltz-2 ``type_bonds``)."""
    info: dict[str, Any] = {"bond_source": None, "bond_entries": 0}
    if "bond_edges" in batch:
        ok, cnt = _check_edges_copy_invariant(batch["bond_edges"], m, tok_region, tok_to_copy, tok_to_local)
        info.update({"bond_source": "bond_edges", "bond_entries": cnt})
        return ok, info

    if model_name == "boltz2" and "token_bond_edges" in batch and "token_bonds" not in batch:
        ok, cnt = _check_edges_copy_invariant(batch["token_bond_edges"], m, tok_region, tok_to_copy, tok_to_local)
        info.update({"bond_source": "token_bond_edges", "bond_entries": cnt})
        return ok, info

    if model_name == "af3" and (
        "tokens_to_polymer_ligand_bonds:gather_idxs" in batch
        and "tokens_to_ligand_ligand_bonds:gather_idxs" in batch
    ):
        cm = af3_features.contact_matrix(batch, n_pad).cpu() > 0
        info["bond_source"] = "af3_contact_matrix"
        info["bond_entries"] = int(cm.sum().item())
        if info["bond_entries"] == 0:
            return True, info
        return _check_dense_pair_copy_invariant(cm, m, unit_idx, core_idx), info

    if "token_bonds" in batch or "type_bonds" in batch:
        sources: list[str] = []
        total_entries = 0
        if "token_bonds" in batch:
            tb = _squeeze_dense_pair_2d(batch["token_bonds"], n_pad)
            sources.append("token_bonds")
            tb_entries = int((tb != 0).sum().item())
            total_entries += tb_entries
            if tb_entries > 0 and not _check_dense_pair_copy_invariant(tb, m, unit_idx, core_idx):
                info.update({"bond_source": "+".join(sources), "bond_entries": total_entries})
                return False, info
        if "type_bonds" in batch:
            ty = _squeeze_dense_pair_2d(batch["type_bonds"], n_pad)
            sources.append("type_bonds")
            ty_entries = int((ty != 0).sum().item())
            info["type_bond_entries"] = ty_entries
            if ty_entries > 0 and not _check_dense_pair_copy_invariant(ty, m, unit_idx, core_idx):
                info.update({"bond_source": "+".join(sources), "bond_entries": max(total_entries, ty_entries)})
                return False, info
        info.update({"bond_source": "+".join(sources), "bond_entries": total_entries})
        return True, info

    if "bond_matrix" in batch:
        cm = batch["bond_matrix"].detach().cpu()
        info["bond_source"] = "bond_matrix"
        info["bond_entries"] = int((cm != 0).sum().item())
        if info["bond_entries"] == 0:
            return True, info
        return _check_dense_pair_copy_invariant(cm, m, unit_idx, core_idx), info

    return True, info


_BOLTZ2_TEMPLATE_KEYS: tuple[str, ...] = (
    "template_mask",
    "template_restype",
    "template_mask_cb",
    "template_mask_frame",
    "visibility_ids",
    "template_cb",
    "template_ca",
    "template_frame_rot",
    "template_frame_t",
)


def _check_templates_copy_invariant(
    batch: Mapping[str, torch.Tensor],
    model_name: str,
    n_pad: int,
    m: int,
    unit_idx: torch.Tensor,
    core_idx: torch.Tensor | None,
) -> tuple[bool, dict[str, Any]]:
    """Verify template features (and inter-chain ``(A_u, B)`` geometry when active) are copy-invariant."""
    info: dict[str, Any] = {"template_active": False}
    if model_name == "af3":
        if "template_atom_mask" not in batch:
            return True, info
        tmask = batch["template_atom_mask"].detach().cpu().to(torch.bool)  # [T, N_pad, ...]
        if not bool(tmask.any()):
            return True, info
        info["template_active"] = True
        for u in range(1, m):
            if not torch.equal(tmask[:, unit_idx[0]], tmask[:, unit_idx[u]]):
                return False, info
        if "template_aatype" in batch:
            taa = batch["template_aatype"].detach().cpu()
            for u in range(1, m):
                if not torch.equal(taa[:, unit_idx[0]], taa[:, unit_idx[u]]):
                    return False, info
        if "template_atom_positions" in batch:
            tpos = batch["template_atom_positions"].detach().cpu().float() * tmask[..., None].float()
            for u in range(1, m):
                if not torch.allclose(tpos[:, unit_idx[0]], tpos[:, unit_idx[u]], atol=1e-4, rtol=1e-4):
                    return False, info
        if "template_pair_feat" in batch:
            tpf = batch["template_pair_feat"].detach().cpu().float()
            for h in range(m):
                ref_aa = tpf[:, unit_idx[0]][:, :, unit_idx[h]]
                for u in range(1, m):
                    if not torch.allclose(ref_aa, tpf[:, unit_idx[u]][:, :, unit_idx[(u + h) % m]], atol=1e-4, rtol=1e-4):
                        return False, info
            if core_idx is not None and core_idx.numel() > 0:
                ref_ab = tpf[:, unit_idx[0]][:, :, core_idx]
                ref_ba = tpf[:, core_idx][:, :, unit_idx[0]]
                for u in range(1, m):
                    if not torch.allclose(ref_ab, tpf[:, unit_idx[u]][:, :, core_idx], atol=1e-4, rtol=1e-4):
                        return False, info
                    if not torch.allclose(ref_ba, tpf[:, core_idx][:, :, unit_idx[u]], atol=1e-4, rtol=1e-4):
                        return False, info
        return True, info

    # Boltz-2 template keys (src/models/boltz2/embedders.py:270-310)
    if "template_mask" in batch:
        tm = batch["template_mask"].detach().cpu()
        if not bool((tm > 0).any()):
            return True, info
        info["template_active"] = True
        has_batch_dim = tm.ndim == 3 and int(tm.shape[0]) == 1 and int(tm.shape[2]) == n_pad
        checked_keys: list[str] = []
        for key in _BOLTZ2_TEMPLATE_KEYS:
            if key not in batch:
                continue
            val = batch[key].detach().cpu()
            tval = val[0] if (has_batch_dim and val.ndim >= 3 and int(val.shape[0]) == 1 and int(val.shape[2]) == n_pad) else val
            if tval.ndim < 2 or int(tval.shape[1]) != n_pad:
                info["failed_key"] = key
                return False, info
            checked_keys.append(key)
            a0 = tval[:, unit_idx[0]]
            for u in range(1, m):
                au = tval[:, unit_idx[u]]
                if a0.is_floating_point():
                    if not torch.allclose(a0.float(), au.float(), atol=1e-4, rtol=1e-4):
                        info["failed_key"] = key
                        info["checked_keys"] = checked_keys
                        return False, info
                elif not torch.equal(a0, au):
                    info["failed_key"] = key
                    info["checked_keys"] = checked_keys
                    return False, info
        info["checked_keys"] = checked_keys
    return True, info


def _check_msa_copy_invariant(
    batch: Mapping[str, torch.Tensor],
    model_name: str,
    m: int,
    unit_idx: torch.Tensor,
    core_idx: torch.Tensor | None,
) -> tuple[bool, dict[str, Any]]:
    """Verify MSA rows preserve ``C_M`` invariance (rejects paired ``B``-to-copy-0 MSA or unequal copy MSAs)."""
    info: dict[str, Any] = {"msa_checked": False, "msa_rows_active": 0}
    if "msa" not in batch or "msa_mask" not in batch:
        return True, info

    msa_raw = batch["msa"].detach().cpu()
    mask_raw = batch["msa_mask"].detach().cpu()
    if model_name == "boltz2" and msa_raw.ndim >= 3:
        msa_raw = msa_raw[0]
        mask_raw = mask_raw[0]
    msa_mask = mask_raw > 0  # [S, N_pad]
    active_rows = msa_mask.any(dim=-1)
    n_active = int(active_rows.sum().item())
    info.update({"msa_checked": True, "msa_rows_active": n_active})
    if n_active == 0:
        return True, info

    msa_act = msa_raw[active_rows]
    mask_act = msa_mask[active_rows]

    aux_keys: tuple[str, ...] = ("deletion_matrix", "has_deletion", "deletion_value")
    if model_name == "boltz2":
        aux_keys = (*aux_keys, "msa_paired")
    del_tensors: list[torch.Tensor] = []
    for dk in aux_keys:
        if dk in batch:
            dt = batch[dk].detach().cpu()
            if model_name == "boltz2" and dt.ndim >= 3:
                dt = dt[0]
            if dt.shape[:2] == mask_raw.shape[:2]:
                del_tensors.append(dt[active_rows])

    # Extract per-copy slices [S_act, L_A, ...]
    masks_u = [mask_act[:, unit_idx[u]] for u in range(m)]
    msas_u = [
        torch.where(masks_u[u].unsqueeze(-1) if msa_act.ndim == 3 else masks_u[u], msa_act[:, unit_idx[u]], torch.zeros_like(msa_act[:, unit_idx[u]]))
        for u in range(m)
    ]

    # Fast check: row-wise identical across copies u = 0..M-1 (covers identical copy MSA + unpaired B rows).
    row_equal = all(
        torch.equal(masks_u[u], masks_u[0]) and torch.equal(msas_u[u], msas_u[0])
        for u in range(1, m)
    )
    if row_equal and del_tensors:
        for dt in del_tensors:
            d0 = dt[:, unit_idx[0]].float()
            for u in range(1, m):
                du = dt[:, unit_idx[u]].float()
                if not torch.allclose(d0, du, atol=1e-5, rtol=1e-5):
                    row_equal = False
                    break
            if not row_equal:
                break
    if row_equal:
        return True, info

    # If B is present, ANY row active on B MUST be copy-invariant across all A copies (rejects species-paired B-A_0).
    if core_idx is not None and core_idx.numel() > 0:
        b_rows = mask_act[:, core_idx].any(dim=-1)
        if bool(b_rows.any()):
            for u in range(1, m):
                if not torch.equal(masks_u[u][b_rows], masks_u[0][b_rows]):
                    return False, info
                if not torch.equal(msas_u[u][b_rows], msas_u[0][b_rows]):
                    return False, info
            for dt in del_tensors:
                dt_b = dt[b_rows]
                d0_b = dt_b[:, unit_idx[0]].float()
                for u in range(1, m):
                    if not torch.allclose(d0_b, dt_b[:, unit_idx[u]].float(), atol=1e-5, rtol=1e-5):
                        return False, info
            a_only = ~b_rows
        else:
            a_only = torch.ones((mask_act.shape[0],), dtype=torch.bool)
    else:
        a_only = torch.ones((mask_act.shape[0],), dtype=torch.bool)

    if not bool(a_only.any()):
        return True, info

    # Allow strictly disjoint block-diagonal unpaired per-copy A rows if each copy carries identical row slices.
    per_copy_active = torch.stack([masks_u[u][a_only].any(dim=-1) for u in range(m)], dim=0)  # [M, S_a]
    copies_per_row = per_copy_active.sum(dim=0)
    if bool((copies_per_row > 1).any()):
        # Rows active on multiple copies that already failed row_equal break symmetry.
        return False, info
    zero_copy_rows = copies_per_row == 0
    if bool(zero_copy_rows.any()) and del_tensors:
        for dt in del_tensors:
            dt_z = dt[a_only][zero_copy_rows]
            d0_z = dt_z[:, unit_idx[0]].float()
            for u in range(1, m):
                if not torch.allclose(d0_z, dt_z[:, unit_idx[u]].float(), atol=1e-5, rtol=1e-5):
                    return False, info
    ref_sel = per_copy_active[0]
    ref_mask_sub = masks_u[0][a_only][ref_sel]
    ref_msa_sub = msas_u[0][a_only][ref_sel]
    for u in range(1, m):
        sel_u = per_copy_active[u]
        if int(sel_u.sum().item()) != int(ref_sel.sum().item()):
            return False, info
        if not torch.equal(masks_u[u][a_only][sel_u], ref_mask_sub):
            return False, info
        if not torch.equal(msas_u[u][a_only][sel_u], ref_msa_sub):
            return False, info
    for dt in del_tensors:
        dt_a = dt[a_only]
        ref_del_sub = dt_a[ref_sel][:, unit_idx[0]].float()
        for u in range(1, m):
            sel_u = per_copy_active[u]
            if not torch.allclose(dt_a[sel_u][:, unit_idx[u]].float(), ref_del_sub, atol=1e-5, rtol=1e-5):
                return False, info
            for h in range(1, m):
                ref_off = dt_a[ref_sel][:, unit_idx[h]].float()
                u_off = dt_a[sel_u][:, unit_idx[(u + h) % m]].float()
                if not torch.allclose(u_off, ref_off, atol=1e-5, rtol=1e-5):
                    return False, info
    return True, info


def inspect_quotient_layout(
    batch: Mapping[str, torch.Tensor],
    *,
    model_name: str = "af3",
    device: torch.device | str = "cpu",
    group_type: str = "cyclic",
    flop_cut_min: float = FLOP_CUT_THRESHOLD,
    vram_cut_min: float = VRAM_CUT_THRESHOLD,
) -> tuple[QuotientBlockLayout, dict[str, Any]]:
    """One-shot CPU Entry Guard deciding Regime 1 / Regime 2a / Regime 3 (routing Case 2b strictly to ``dense_m1``)."""
    t0 = time.perf_counter()
    if model_name == "af3":
        seq_mask = batch["seq_mask"].detach().cpu().to(torch.bool)
        n_pad = int(seq_mask.shape[0])
        if bool(seq_mask.all()):
            valid_idx = torch.arange(n_pad, dtype=torch.long)
            asym = batch["asym_id"].detach().cpu()
            ent = batch["entity_id"].detach().cpu()
            sym = batch["sym_id"].detach().cpu()
        else:
            valid_idx = torch.nonzero(seq_mask, as_tuple=False).squeeze(-1)
            asym = batch["asym_id"].detach().cpu()[valid_idx]
            ent = batch["entity_id"].detach().cpu()[valid_idx]
            sym = batch["sym_id"].detach().cpu()[valid_idx]
    elif model_name == "boltz2":
        tok_mask = batch["token_pad_mask"][0].detach().cpu().to(torch.bool)
        n_pad = int(tok_mask.shape[0])
        if bool(tok_mask.all()):
            valid_idx = torch.arange(n_pad, dtype=torch.long)
            asym = batch["asym_id"][0].detach().cpu()
            ent = batch["entity_id"][0].detach().cpu()
            sym = batch["sym_id"][0].detach().cpu()
        else:
            valid_idx = torch.nonzero(tok_mask, as_tuple=False).squeeze(-1)
            asym = batch["asym_id"][0].detach().cpu()[valid_idx]
            ent = batch["entity_id"][0].detach().cpu()[valid_idx]
            sym = batch["sym_id"][0].detach().cpu()[valid_idx]
    else:
        raise ValueError(f"unsupported model_name {model_name!r}; expected 'af3' or 'boltz2'")

    n_val = int(valid_idx.numel())
    chains = _extract_entity_chains_fast(asym, ent, sym)
    by_entity, counts, ent_lens, uniform_by_ent, ent_totals = _summarize_chains(chains)

    report: dict[str, Any] = {
        "model": model_name,
        "n_val": n_val,
        "n_pad": n_pad,
        "entity_copy_counts": counts,
        "entity_lengths": ent_lens,
        "entity_total_tokens": ent_totals,
        "uniform_by_entity": uniform_by_ent,
        "bonds_copy_invariant": None,
        "templates_copy_invariant": None,
        "msa_copy_invariant": None,
        "detected_case2b": False,
        "fallback_reason": None,
    }

    # Fast M=1 exit: zero auxiliary tensors, zero bond/template/MSA scans, zero GPU memory.
    if max(counts.values(), default=0) < 2:
        layout = _make_dense_m1_layout(n_val, n_pad, counts, ent_lens, fallback_reason="m1_no_repeated_entity")
        report["regime"] = layout.regime
        report["install_hooks"] = layout.install_hooks
        report["fallback_reason"] = layout.fallback_reason
        report["guard_ms"] = (time.perf_counter() - t0) * 1e3
        return layout, report

    sel = select_quotient_divisor(
        counts,
        ent_lens,
        uniform_by_ent,
        entity_total_tokens=ent_totals,
        flop_cut_min=flop_cut_min,
        vram_cut_min=vram_cut_min,
    )
    if sel is None:
        layout = _make_dense_m1_layout(n_val, n_pad, counts, ent_lens, fallback_reason="below_cost_threshold")
        report["regime"] = layout.regime
        report["install_hooks"] = layout.install_hooks
        report["fallback_reason"] = layout.fallback_reason
        report["guard_ms"] = (time.perf_counter() - t0) * 1e3
        return layout, report

    unit_idx, core_idx, lut_aa, lut_ab, lut_ba, tok_region, tok_to_copy, tok_to_local, k_aa = (
        _build_candidate_partition_cpu(by_entity, valid_idx, n_pad, sel, group_type=group_type)
    )
    m = int(sel["m"])
    l_a = int(unit_idx.shape[1])
    l_b = 0 if core_idx is None else int(core_idx.numel())
    assert m * l_a + l_b == n_val, f"quotient partition mismatch: M={m}, L_A={l_a}, L_B={l_b}, n_val={n_val}"

    report["candidate_m"] = m
    report["candidate_l_a"] = l_a
    report["candidate_l_b"] = l_b
    report["candidate_flop_cut"] = float(sel["pairformer_flop_cut"])
    report["candidate_vram_cut"] = float(sel["vram_cut"])

    bonds_ok, bond_info = _check_bonds_copy_invariant(
        batch, model_name, n_pad, m, unit_idx, core_idx, tok_region, tok_to_copy, tok_to_local,
    )
    tmpl_ok, tmpl_info = _check_templates_copy_invariant(batch, model_name, n_pad, m, unit_idx, core_idx)
    msa_ok, msa_info = _check_msa_copy_invariant(batch, model_name, m, unit_idx, core_idx)
    report["bonds_copy_invariant"] = bonds_ok
    report["templates_copy_invariant"] = tmpl_ok
    report["msa_copy_invariant"] = msa_ok
    report["bond_info"] = bond_info
    report["template_info"] = tmpl_info
    report["msa_info"] = msa_info

    failures: list[str] = []
    if not bonds_ok:
        failures.append("asymmetric_bonds")
    if not tmpl_ok:
        failures.append("asymmetric_templates")
    if not msa_ok:
        failures.append("asymmetric_msa")

    if failures:
        reason = "case2b_" + "+".join(failures)
        layout = _make_dense_m1_layout(
            n_val, n_pad, counts, ent_lens, detected_case2b=True, fallback_reason=reason,
        )
        report["regime"] = layout.regime
        report["install_hooks"] = layout.install_hooks
        report["detected_case2b"] = True
        report["fallback_reason"] = reason
        report["guard_ms"] = (time.perf_counter() - t0) * 1e3
        return layout, report

    dev = torch.device(device)
    regime = "pure_am" if l_b == 0 else "partial_am_b1"
    sub_regime = "pure_am" if l_b == 0 else "case2a"
    layout = QuotientBlockLayout(
        regime=regime,
        sub_regime=sub_regime,
        m=m,
        l_a=l_a,
        l_b=l_b,
        n_val=n_val,
        n_pad=n_pad,
        k_aa=k_aa,
        k_ab=1 if l_b > 0 else 0,
        k_ba=1 if l_b > 0 else 0,
        group_type=group_type,
        unit_idx=unit_idx.to(device=dev),
        core_idx=None if core_idx is None else core_idx.to(device=dev),
        lut_aa=lut_aa.to(device=dev),
        lut_ab=None if lut_ab is None else lut_ab.to(device=dev),
        lut_ba=None if lut_ba is None else lut_ba.to(device=dev),
        tok_region=tok_region.to(device=dev),
        tok_to_copy=tok_to_copy.to(device=dev),
        tok_to_local=tok_to_local.to(device=dev),
        entity_copy_counts=counts,
        entity_lengths=ent_lens,
        shell_entities=tuple(sel["shell_entities"]),
        core_entities=tuple(sel["core_entities"]),
        estimated_flop_cut=float(sel["pairformer_flop_cut"]),
        estimated_vram_cut=float(sel["vram_cut"]),
        detected_case2b=False,
        fallback_reason=None,
    )
    report["regime"] = layout.regime
    report["sub_regime"] = layout.sub_regime
    report["install_hooks"] = layout.install_hooks
    report["guard_ms"] = (time.perf_counter() - t0) * 1e3
    return layout, report


# ------------------------------------------------------------------ QuotientPairState & Projection/Expansion


@dataclass
class QuotientPairState:
    """Compact Case 2a / Regime 1 pair storage: ``Z_AA [M, L_A, L_A, C]`` + optional ``Z_AB, Z_BA, Z_BB``."""

    z_aa: torch.Tensor  # [M, L_A, L_A, C]
    z_ab: torch.Tensor | None  # [1, L_A, L_B, C] or None when L_B == 0
    z_ba: torch.Tensor | None  # [1, L_B, L_A, C] or None when L_B == 0
    z_bb: torch.Tensor | None  # [L_B, L_B, C] or None when L_B == 0
    layout: QuotientBlockLayout

    def clone(self) -> QuotientPairState:
        return QuotientPairState(
            z_aa=self.z_aa.clone(),
            z_ab=None if self.z_ab is None else self.z_ab.clone(),
            z_ba=None if self.z_ba is None else self.z_ba.clone(),
            z_bb=None if self.z_bb is None else self.z_bb.clone(),
            layout=self.layout,
        )

    def to(self, *, dtype: torch.dtype) -> QuotientPairState:
        return QuotientPairState(
            z_aa=self.z_aa.to(dtype=dtype).contiguous(),
            z_ab=None if self.z_ab is None else self.z_ab.to(dtype=dtype).contiguous(),
            z_ba=None if self.z_ba is None else self.z_ba.to(dtype=dtype).contiguous(),
            z_bb=None if self.z_bb is None else self.z_bb.to(dtype=dtype).contiguous(),
            layout=self.layout,
        )


@dataclass
class QuotientSingleState:
    """Compact single-track storage: ``s_a [L_A, C_s]`` + optional ``s_b [L_B, C_s]``."""

    s_a: torch.Tensor  # [L_A, C_s]
    s_b: torch.Tensor | None  # [L_B, C_s] or None when L_B == 0
    layout: QuotientBlockLayout

    def clone(self) -> QuotientSingleState:
        return QuotientSingleState(
            s_a=self.s_a.clone(),
            s_b=None if self.s_b is None else self.s_b.clone(),
            layout=self.layout,
        )

    def to(self, *, dtype: torch.dtype) -> QuotientSingleState:
        return QuotientSingleState(
            s_a=self.s_a.to(dtype=dtype).contiguous(),
            s_b=None if self.s_b is None else self.s_b.to(dtype=dtype).contiguous(),
            layout=self.layout,
        )


@torch.no_grad()
def project_dense_to_quotient(pair_dense: torch.Tensor, layout: QuotientBlockLayout) -> QuotientPairState:
    """Project dense ``[N_pad, N_pad, C]`` onto Case 2a / Regime 1 ``QuotientPairState`` (exact on ``V^{C_M}``)."""
    if layout.is_dense_m1 or layout.unit_idx is None:
        raise ValueError("cannot project dense_m1 layout to QuotientPairState")
    if layout.group_type != "cyclic":
        raise NotImplementedError(f"Case 2a QuotientPairState requires group_type='cyclic', got {layout.group_type!r}")

    dev = pair_dense.device
    dt = pair_dense.dtype
    m, l_a, l_b = layout.m, layout.l_a, layout.l_b
    c = int(pair_dense.shape[-1])
    u_idx = layout.unit_idx.to(device=dev)

    z_aa = torch.zeros((m, l_a, l_a, c), device=dev, dtype=torch.float32)
    for u in range(m):
        rows_u = pair_dense.index_select(0, u_idx[u]).float()
        for h in range(m):
            v = (u + h) % m
            z_aa[h].add_(rows_u.index_select(1, u_idx[v]))
        del rows_u
    z_aa.div_(float(m))

    if l_b > 0:
        assert layout.core_idx is not None
        b_idx = layout.core_idx.to(device=dev)
        z_ab = torch.zeros((1, l_a, l_b, c), device=dev, dtype=torch.float32)
        z_ba = torch.zeros((1, l_b, l_a, c), device=dev, dtype=torch.float32)
        rows_b = pair_dense.index_select(0, b_idx).float()
        for u in range(m):
            z_ab[0].add_(pair_dense.index_select(0, u_idx[u]).index_select(1, b_idx).float())
            z_ba[0].add_(rows_b.index_select(1, u_idx[u]))
        z_ab.div_(float(m))
        z_ba.div_(float(m))
        z_bb = rows_b.index_select(1, b_idx).to(dtype=dt).contiguous()
        del rows_b
        return QuotientPairState(
            z_aa=z_aa.to(dtype=dt).contiguous(),
            z_ab=z_ab.to(dtype=dt).contiguous(),
            z_ba=z_ba.to(dtype=dt).contiguous(),
            z_bb=z_bb,
            layout=layout,
        )

    return QuotientPairState(
        z_aa=z_aa.to(dtype=dt).contiguous(),
        z_ab=None,
        z_ba=None,
        z_bb=None,
        layout=layout,
    )


@torch.no_grad()
def expand_quotient_to_dense(
    state: QuotientPairState,
    dst_pair: torch.Tensor | None = None,
) -> torch.Tensor:
    """Expand ``QuotientPairState`` into dense ``[N_pad, N_pad, C]``, preserving trailing padding slots."""
    layout = state.layout
    if layout.is_dense_m1 or layout.unit_idx is None:
        raise ValueError("cannot expand dense_m1 QuotientPairState")
    dev = state.z_aa.device if dst_pair is None else dst_pair.device
    dt = state.z_aa.dtype if dst_pair is None else dst_pair.dtype
    c = int(state.z_aa.shape[-1])
    if dst_pair is None:
        dst_pair = torch.zeros((layout.n_pad, layout.n_pad, c), device=dev, dtype=dt)

    m = layout.m
    u_idx = layout.unit_idx.to(device=dev)
    for u in range(m):
        for h in range(m):
            v = (u + h) % m
            dst_pair[u_idx[u][:, None], u_idx[v][None, :]] = state.z_aa[h].to(device=dev, dtype=dt)
    if layout.l_b > 0:
        assert layout.core_idx is not None and state.z_ab is not None and state.z_ba is not None and state.z_bb is not None
        b_idx = layout.core_idx.to(device=dev)
        zab = state.z_ab[0].to(device=dev, dtype=dt)
        zba = state.z_ba[0].to(device=dev, dtype=dt)
        for u in range(m):
            dst_pair[u_idx[u][:, None], b_idx[None, :]] = zab
            dst_pair[b_idx[:, None], u_idx[u][None, :]] = zba
        dst_pair[b_idx[:, None], b_idx[None, :]] = state.z_bb.to(device=dev, dtype=dt)
    return dst_pair


@torch.no_grad()
def project_single_to_quotient(single_dense: torch.Tensor, layout: QuotientBlockLayout) -> QuotientSingleState:
    """Project dense ``[N_pad, C_s]`` onto ``QuotientSingleState(s_a [L_A, C_s], s_b [L_B, C_s])``."""
    if layout.is_dense_m1 or layout.unit_idx is None:
        raise ValueError("cannot project dense_m1 layout to QuotientSingleState")
    dev = single_dense.device
    dt = single_dense.dtype
    u_idx = layout.unit_idx.to(device=dev)
    s_a = torch.zeros((layout.l_a, int(single_dense.shape[-1])), device=dev, dtype=torch.float32)
    for u in range(layout.m):
        s_a.add_(single_dense.index_select(0, u_idx[u]).float())
    s_a.div_(float(layout.m))
    s_b = (
        single_dense.index_select(0, layout.core_idx.to(device=dev)).to(dtype=dt).contiguous()
        if (layout.l_b > 0 and layout.core_idx is not None)
        else None
    )
    return QuotientSingleState(s_a=s_a.to(dtype=dt).contiguous(), s_b=s_b, layout=layout)


@torch.no_grad()
def expand_quotient_to_single(
    state: QuotientSingleState,
    dst_single: torch.Tensor | None = None,
) -> torch.Tensor:
    """Expand ``QuotientSingleState`` into dense ``[N_pad, C_s]``, preserving trailing padding slots."""
    layout = state.layout
    if layout.is_dense_m1 or layout.unit_idx is None:
        raise ValueError("cannot expand dense_m1 QuotientSingleState")
    dev = state.s_a.device if dst_single is None else dst_single.device
    dt = state.s_a.dtype if dst_single is None else dst_single.dtype
    if dst_single is None:
        dst_single = torch.zeros((layout.n_pad, int(state.s_a.shape[-1])), device=dev, dtype=dt)
    u_idx = layout.unit_idx.to(device=dev)
    sa = state.s_a.to(device=dev, dtype=dt)
    for u in range(layout.m):
        dst_single.index_copy_(0, u_idx[u], sa)
    if layout.l_b > 0 and layout.core_idx is not None and state.s_b is not None:
        dst_single.index_copy_(0, layout.core_idx.to(device=dev), state.s_b.to(device=dev, dtype=dt))
    return dst_single


# ------------------------------------------------------------------ Case 2a Exact Operators


@torch.no_grad()
def _contract_quotient_chunk_2a(
    lhs_aa: torch.Tensor,  # [cc, M, L_A, L_A]
    rhs_aa: torch.Tensor,  # [cc, M, L_A, L_A]
    lhs_ab: torch.Tensor | None,  # [cc, L_A, L_B]
    rhs_ab: torch.Tensor | None,  # [cc, L_A, L_B]
    lhs_ba: torch.Tensor | None,  # [cc, L_B, L_A]
    rhs_ba: torch.Tensor | None,  # [cc, L_B, L_A]
    lhs_bb: torch.Tensor | None,  # [cc, L_B, L_B]
    rhs_bb: torch.Tensor | None,  # [cc, L_B, L_B]
    *,
    outgoing: bool,
    gemm_dt: torch.dtype,
    out_dt: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Exact Case 2a ``TriMul`` contraction on one channel chunk using explicit 4-sub-GEMM DC coupling.

    All ``M - 1`` non-DC modes run decoupled identically to Gate 103's pure-real cyclic DFT contraction.
    Only the ``k = 0`` DC mode couples to ``B`` via the exact 4 sub-GEMMs of Theorem 1.
    """
    has_b = lhs_ab is not None
    if not has_b:
        out_aa = gate103._contract_orbit_chunk_real(
            lhs_aa, rhs_aa, outgoing=outgoing, gemm_dt=gemm_dt, out_dt=out_dt,
        )
        return out_aa, None, None, None

    assert rhs_ab is not None and lhs_ba is not None and rhs_ba is not None
    assert lhs_bb is not None and rhs_bb is not None
    cc, m, l_a, _ = lhs_aa.shape
    dev = lhs_aa.device
    sqrt_m = math.sqrt(float(m))

    lab_g = lhs_ab.to(dtype=gemm_dt)
    rab_g = rhs_ab.to(dtype=gemm_dt)
    lba_g = lhs_ba.to(dtype=gemm_dt)
    rba_g = rhs_ba.to(dtype=gemm_dt)
    lbb_g = lhs_bb.to(dtype=gemm_dt)
    rbb_g = rhs_bb.to(dtype=gemm_dt)

    if m == 2:
        # C_2 Hadamard fast path: DC mode is ap = (a0 + a1) / sqrt(2), Nyquist mode is am = (a0 - a1) / sqrt(2).
        lhs_dc = (lhs_aa[:, 0] + lhs_aa[:, 1]).mul_(_INV_SQRT2).to(dtype=gemm_dt)
        rhs_dc = (rhs_aa[:, 0] + rhs_aa[:, 1]).mul_(_INV_SQRT2).to(dtype=gemm_dt)
        if outgoing:
            o_dc = torch.bmm(lhs_dc, rhs_dc.transpose(1, 2)).float() + torch.bmm(lab_g, rab_g.transpose(1, 2)).float()
            o_ab = sqrt_m * torch.bmm(lhs_dc, rba_g.transpose(1, 2)).float() + torch.bmm(lab_g, rbb_g.transpose(1, 2)).float()
            o_ba = sqrt_m * torch.bmm(lba_g, rhs_dc.transpose(1, 2)).float() + torch.bmm(lbb_g, rab_g.transpose(1, 2)).float()
            o_bb = float(m) * torch.bmm(lba_g, rba_g.transpose(1, 2)).float() + torch.bmm(lbb_g, rbb_g.transpose(1, 2)).float()
        else:
            o_dc = torch.bmm(rhs_dc.transpose(1, 2), lhs_dc).float() + torch.bmm(rba_g.transpose(1, 2), lba_g).float()
            o_ab = sqrt_m * torch.bmm(rhs_dc.transpose(1, 2), lab_g).float() + torch.bmm(rba_g.transpose(1, 2), lbb_g).float()
            o_ba = sqrt_m * torch.bmm(rab_g.transpose(1, 2), lhs_dc).float() + torch.bmm(rbb_g.transpose(1, 2), lba_g).float()
            o_bb = float(m) * torch.bmm(rab_g.transpose(1, 2), lab_g).float() + torch.bmm(rbb_g.transpose(1, 2), lbb_g).float()
        del lhs_dc, rhs_dc

        am = (lhs_aa[:, 0] - lhs_aa[:, 1]).mul_(_INV_SQRT2).to(dtype=gemm_dt)
        bm = (rhs_aa[:, 0] - rhs_aa[:, 1]).mul_(_INV_SQRT2).to(dtype=gemm_dt)
        o_nyq = (torch.bmm(am, bm.transpose(1, 2)) if outgoing else torch.bmm(bm.transpose(1, 2), am)).float()
        del am, bm

        out_aa = torch.empty((cc, 2, l_a, l_a), device=dev, dtype=out_dt)
        out_aa[:, 0] = (o_dc + o_nyq).to(dtype=out_dt)
        out_aa[:, 1] = (o_dc - o_nyq).to(dtype=out_dt)
        return (
            out_aa,
            o_ab if out_dt == torch.float32 else o_ab.to(dtype=out_dt),
            o_ba if out_dt == torch.float32 else o_ba.to(dtype=out_dt),
            o_bb if out_dt == torch.float32 else o_bb.to(dtype=out_dt),
        )

    q_f32, s_inv_f32 = gate103._real_cyclic_dft_matrices(m, dev)
    q_g = q_f32.to(dtype=gemm_dt)
    lhs_hat = torch.matmul(q_g, lhs_aa.to(dtype=gemm_dt).reshape(cc, m, -1)).view(cc, m, l_a, l_a)
    rhs_hat = torch.matmul(q_g, rhs_aa.to(dtype=gemm_dt).reshape(cc, m, -1)).view(cc, m, l_a, l_a)

    o_hat = torch.empty((cc, m, l_a, l_a), device=dev, dtype=torch.float32)

    # k = 0 DC mode coupled to B via exact 4 sub-GEMMs (Theorem 1).
    lhs_dc, rhs_dc = lhs_hat[:, 0], rhs_hat[:, 0]
    if outgoing:
        o_hat[:, 0] = torch.bmm(lhs_dc, rhs_dc.transpose(1, 2)).float() + torch.bmm(lab_g, rab_g.transpose(1, 2)).float()
        o_ab = sqrt_m * torch.bmm(lhs_dc, rba_g.transpose(1, 2)).float() + torch.bmm(lab_g, rbb_g.transpose(1, 2)).float()
        o_ba = sqrt_m * torch.bmm(lba_g, rhs_dc.transpose(1, 2)).float() + torch.bmm(lbb_g, rab_g.transpose(1, 2)).float()
        o_bb = float(m) * torch.bmm(lba_g, rba_g.transpose(1, 2)).float() + torch.bmm(lbb_g, rbb_g.transpose(1, 2)).float()
    else:
        o_hat[:, 0] = torch.bmm(rhs_dc.transpose(1, 2), lhs_dc).float() + torch.bmm(rba_g.transpose(1, 2), lba_g).float()
        o_ab = sqrt_m * torch.bmm(rhs_dc.transpose(1, 2), lab_g).float() + torch.bmm(rba_g.transpose(1, 2), lbb_g).float()
        o_ba = sqrt_m * torch.bmm(rab_g.transpose(1, 2), lhs_dc).float() + torch.bmm(rbb_g.transpose(1, 2), lba_g).float()
        o_bb = float(m) * torch.bmm(rab_g.transpose(1, 2), lab_g).float() + torch.bmm(rbb_g.transpose(1, 2), lbb_g).float()

    # Interior non-DC conjugate frequency pairs: 100% decoupled from B.
    n_pairs = (m - 1) // 2
    for f in range(1, n_pairs + 1):
        r_idx = 2 * f - 1
        i_idx = 2 * f
        ar, ai = lhs_hat[:, r_idx], lhs_hat[:, i_idx]
        br, bi = rhs_hat[:, r_idx], rhs_hat[:, i_idx]
        if outgoing:
            o_hat[:, r_idx] = torch.bmm(ar, br.transpose(1, 2)).float() + torch.bmm(ai, bi.transpose(1, 2)).float()
            o_hat[:, i_idx] = torch.bmm(ai, br.transpose(1, 2)).float() - torch.bmm(ar, bi.transpose(1, 2)).float()
        else:
            o_hat[:, r_idx] = torch.bmm(br.transpose(1, 2), ar).float() + torch.bmm(bi.transpose(1, 2), ai).float()
            o_hat[:, i_idx] = torch.bmm(br.transpose(1, 2), ai).float() - torch.bmm(bi.transpose(1, 2), ar).float()

    # Even Nyquist mode: 100% decoupled from B.
    if m % 2 == 0:
        an, bn = lhs_hat[:, m - 1], rhs_hat[:, m - 1]
        o_hat[:, m - 1] = (torch.bmm(an, bn.transpose(1, 2)) if outgoing else torch.bmm(bn.transpose(1, 2), an)).float()

    del lhs_hat, rhs_hat
    out_aa_f32 = torch.matmul(s_inv_f32, o_hat.reshape(cc, m, -1)).view(cc, m, l_a, l_a)
    del o_hat
    return (
        out_aa_f32 if out_dt == torch.float32 else out_aa_f32.to(dtype=out_dt),
        o_ab if out_dt == torch.float32 else o_ab.to(dtype=out_dt),
        o_ba if out_dt == torch.float32 else o_ba.to(dtype=out_dt),
        o_bb if out_dt == torch.float32 else o_bb.to(dtype=out_dt),
    )


@torch.no_grad()
def quotient_trimul_2a(
    w: TriangleMultiplicationWeights,
    state: QuotientPairState,
    *,
    outgoing: bool,
    fast_variance: bool,
    bmm_dtype: torch.dtype | None = None,
    channel_chunk: int = DEFAULT_TRIMUL_CHANNEL_CHUNK,
    backend: str = "torch",
) -> QuotientPairState:
    """Exact Case 2a Triangle Multiplication (outgoing & incoming), updating ``state`` in place."""
    del backend  # Pure-real DFT + explicit 4-sub-GEMM DC path runs natively on both CPU and GPU via cuBLAS bmm.
    m, l_a, _, c = state.z_aa.shape
    l_b = state.layout.l_b
    has_b = l_b > 0 and state.z_ab is not None
    dev = state.z_aa.device
    dt = state.z_aa.dtype
    gemm_dt = dt if bmm_dtype is None else bmm_dtype
    chunk = max(1, int(channel_chunk))

    ln_s = w.ln_scale.to(device=dev)
    ln_o = w.ln_offset.to(device=dev)
    x_aa = layer_norm(state.z_aa, ln_s, ln_o, fast_variance=fast_variance)
    x_ab = layer_norm(state.z_ab[0], ln_s, ln_o, fast_variance=fast_variance) if has_b else None
    x_ba = layer_norm(state.z_ba[0], ln_s, ln_o, fast_variance=fast_variance) if has_b else None
    x_bb = layer_norm(state.z_bb, ln_s, ln_o, fast_variance=fast_variance) if has_b else None

    w_ga_all = w.w_gate[:, 0::2].to(device=dev, dtype=dt).contiguous()
    w_pa_all = w.w_projection[:, 0::2].to(device=dev, dtype=dt).contiguous()
    w_gb_all = w.w_gate[:, 1::2].to(device=dev, dtype=dt).contiguous()
    w_pb_all = w.w_projection[:, 1::2].to(device=dev, dtype=dt).contiguous()

    raw_aa = torch.empty((m, l_a, l_a, c), device=dev, dtype=torch.float32)
    raw_ab = torch.empty((l_a, l_b, c), device=dev, dtype=torch.float32) if has_b else None
    raw_ba = torch.empty((l_b, l_a, c), device=dev, dtype=torch.float32) if has_b else None
    raw_bb = torch.empty((l_b, l_b, c), device=dev, dtype=torch.float32) if has_b else None

    for c0 in range(0, c, chunk):
        c1 = min(c0 + chunk, c)
        wga, wpa = w_ga_all[:, c0:c1], w_pa_all[:, c0:c1]
        wgb, wpb = w_gb_all[:, c0:c1], w_pb_all[:, c0:c1]

        lhs_aa = (torch.sigmoid(linear(x_aa, wga).float()) * linear(x_aa, wpa).float()).permute(3, 0, 1, 2).contiguous()
        rhs_aa = (torch.sigmoid(linear(x_aa, wgb).float()) * linear(x_aa, wpb).float()).permute(3, 0, 1, 2).contiguous()

        if has_b:
            assert x_ab is not None and x_ba is not None and x_bb is not None
            lhs_ab = (torch.sigmoid(linear(x_ab, wga).float()) * linear(x_ab, wpa).float()).permute(2, 0, 1).contiguous()
            rhs_ab = (torch.sigmoid(linear(x_ab, wgb).float()) * linear(x_ab, wpb).float()).permute(2, 0, 1).contiguous()
            lhs_ba = (torch.sigmoid(linear(x_ba, wga).float()) * linear(x_ba, wpa).float()).permute(2, 0, 1).contiguous()
            rhs_ba = (torch.sigmoid(linear(x_ba, wgb).float()) * linear(x_ba, wpb).float()).permute(2, 0, 1).contiguous()
            lhs_bb = (torch.sigmoid(linear(x_bb, wga).float()) * linear(x_bb, wpa).float()).permute(2, 0, 1).contiguous()
            rhs_bb = (torch.sigmoid(linear(x_bb, wgb).float()) * linear(x_bb, wpb).float()).permute(2, 0, 1).contiguous()
        else:
            lhs_ab = rhs_ab = lhs_ba = rhs_ba = lhs_bb = rhs_bb = None

        o_aa, o_ab, o_ba, o_bb = _contract_quotient_chunk_2a(
            lhs_aa, rhs_aa, lhs_ab, rhs_ab, lhs_ba, rhs_ba, lhs_bb, rhs_bb,
            outgoing=outgoing, gemm_dt=gemm_dt, out_dt=torch.float32,
        )
        del lhs_aa, rhs_aa, lhs_ab, rhs_ab, lhs_ba, rhs_ba, lhs_bb, rhs_bb
        raw_aa[:, :, :, c0:c1] = o_aa.permute(1, 2, 3, 0)
        if has_b:
            assert raw_ab is not None and raw_ba is not None and raw_bb is not None
            assert o_ab is not None and o_ba is not None and o_bb is not None
            raw_ab[:, :, c0:c1] = o_ab.permute(1, 2, 0)
            raw_ba[:, :, c0:c1] = o_ba.permute(1, 2, 0)
            raw_bb[:, :, c0:c1] = o_bb.permute(1, 2, 0)
        del o_aa, o_ab, o_ba, o_bb

    cs = w.center_scale.to(device=dev, dtype=torch.float32)
    co = w.center_offset.to(device=dev, dtype=torch.float32)
    w_out = w.w_output.to(device=dev, dtype=dt)
    w_gate = w.w_gating.to(device=dev, dtype=dt)

    def _finish_block(raw_blk: torch.Tensor, x_blk: torch.Tensor, dst_blk: torch.Tensor) -> None:
        normed = layer_norm(raw_blk, cs, co, fast_variance=fast_variance).to(dtype=dt)
        dst_blk.add_(linear(normed, w_out) * torch.sigmoid(linear(x_blk, w_gate)))

    _finish_block(raw_aa, x_aa, state.z_aa)
    del raw_aa, x_aa
    if has_b:
        assert raw_ab is not None and raw_ba is not None and raw_bb is not None
        assert x_ab is not None and x_ba is not None and x_bb is not None
        assert state.z_ab is not None and state.z_ba is not None and state.z_bb is not None
        _finish_block(raw_ab, x_ab, state.z_ab[0])
        _finish_block(raw_ba, x_ba, state.z_ba[0])
        _finish_block(raw_bb, x_bb, state.z_bb)
    return state


def _run_triattn_slices(
    rows: torch.Tensor,  # [num_slices, seq_len, C]
    bias: torch.Tensor,  # [H, seq_len, seq_len]
    w: TriangleAttentionWeights,
    w_qkvg: torch.Tensor,
    w_out: torch.Tensor,
    *,
    policy: FastPolicy,
    conventions: TrunkConventions,
    pad_align: int,
) -> torch.Tensor:
    """Run banded TriangleAttention on ``rows [R, S, C]`` with shared bias ``[H, S, S]`` (updating ``rows`` in place)."""
    num_slices, seq_len, c = rows.shape
    dev = rows.device
    dt = rows.dtype
    fv = bool(conventions.triangle_attention_fast_variance)
    heads = int(w.num_heads)
    hd = int(w.q.shape[1])
    dim = hd // heads

    s_pad = ((seq_len + pad_align - 1) // pad_align) * pad_align
    if s_pad != seq_len:
        b_use = torch.zeros((heads, s_pad, s_pad), device=dev, dtype=dt)
        b_use[:, :seq_len, :seq_len].copy_(bias)
        r_use = torch.zeros((num_slices, s_pad, c), device=dev, dtype=dt)
        r_use[:, :seq_len, :].copy_(rows)
    else:
        b_use = bias.contiguous()
        if policy.backend == "cute" and dt in (torch.bfloat16, torch.float16):
            b_use = triangle_ops._align_bias_last_dim(b_use)
        r_use = rows

    if policy.backend == "torch":
        km_all = torch.zeros((num_slices, s_pad), device=dev, dtype=torch.bool)
        km_all[:, :seq_len] = True
    else:
        km_all = torch.zeros((num_slices, s_pad), device=dev, dtype=torch.uint8)
        km_all[:, :seq_len] = 1
        km_all = triangle_ops._pad_mask_16(km_all)

    band_rows = max(1, int(policy.band_rows))
    batch_group = triangle_ops.attention_batch_group
    tile_kw = triangle_ops.attention_tile_keywords(triangle_ops.attention_tile, dt)

    def _by_head(t: torch.Tensor) -> torch.Tensor:
        return t.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3)

    for r0 in range(0, num_slices, band_rows):
        r1 = min(r0 + band_rows, num_slices)
        band = r1 - r0
        r_slice = r_use[r0:r1]
        proj = layer_norm_linear(
            r_slice, w.norm_scale, w.norm_offset, w_qkvg, fast_variance=fv, backend=policy.backend,
        )
        q, k, v, gate = proj.split(hd, dim=-1)
        out = torch.empty((band, s_pad, hd), device=dev, dtype=dt)
        flash_attention(
            _by_head(q), _by_head(k), _by_head(v),
            bias=b_use[None].expand(band, heads, s_pad, s_pad),
            key_mask=km_all[r0:r1],
            mask_mode=conventions.triangle_mask_mode,
            mask_value=ADDITIVE_MASK_VALUE,
            backend=policy.backend,
            out=_by_head(out),
            batch_group=batch_group,
            **tile_kw,
        )
        gated_projection(out, gate, w_out, residual=r_slice, out=r_slice, backend=policy.backend)
        del proj, q, k, v, gate, out

    if s_pad != seq_len:
        rows.copy_(r_use[:, :seq_len, :])
    return rows


@torch.no_grad()
def quotient_triattn_2a(
    w: TriangleAttentionWeights,
    state: QuotientPairState,
    *,
    transpose: bool,
    policy: FastPolicy,
    conventions: TrunkConventions,
    pad_align: int | None = None,
) -> QuotientPairState:
    """Exact Case 2a Triangle Attention (starting & ending) with LSE-collapsed ``(L_A + L_B)`` ``B``-slices.

    Supports both ``bias_from_untransposed=True`` (AF3) and ``bias_from_untransposed=False`` (Boltz-2).
    """
    m, l_a, _, c = state.z_aa.shape
    l_b = state.layout.l_b
    has_b = l_b > 0 and state.z_ab is not None
    n_tot = m * l_a + l_b
    dev = state.z_aa.device
    dt = state.z_aa.dtype
    fv = bool(conventions.triangle_attention_fast_variance)
    heads = int(w.num_heads)
    align = (16 if policy.backend in ("triton", "cute") else 1) if pad_align is None else max(1, int(pad_align))

    w_bias = w.pair_bias.to(device=dev, dtype=dt)
    w_qkvg = torch.cat([w.q, w.k, w.v, w.gate], dim=1).to(device=dev, dtype=dt).contiguous()
    w_out = w.output.to(device=dev, dtype=dt)

    # 1. Project pair bias on the compact quotient buffers (M-fold cheaper than dense).
    b_aa_flat = torch.empty((m * l_a, l_a, heads), device=dev, dtype=dt)
    layer_norm_linear(
        state.z_aa.reshape(m * l_a, l_a, c), w.norm_scale, w.norm_offset, w_bias,
        out=b_aa_flat, fast_variance=fv, backend=policy.backend,
    )
    b_aa = b_aa_flat.reshape(m, l_a, l_a, heads).permute(3, 0, 1, 2)  # [H, M, L_A, L_A]
    del b_aa_flat

    if has_b:
        assert state.z_ab is not None and state.z_ba is not None and state.z_bb is not None
        b_ab_raw = torch.empty((l_a, l_b, heads), device=dev, dtype=dt)
        b_ba_raw = torch.empty((l_b, l_a, heads), device=dev, dtype=dt)
        b_bb_raw = torch.empty((l_b, l_b, heads), device=dev, dtype=dt)
        layer_norm_linear(state.z_ab[0], w.norm_scale, w.norm_offset, w_bias, out=b_ab_raw, fast_variance=fv, backend=policy.backend)
        layer_norm_linear(state.z_ba[0], w.norm_scale, w.norm_offset, w_bias, out=b_ba_raw, fast_variance=fv, backend=policy.backend)
        layer_norm_linear(state.z_bb, w.norm_scale, w.norm_offset, w_bias, out=b_bb_raw, fast_variance=fv, backend=policy.backend)
        b_ab = b_ab_raw.permute(2, 0, 1)  # [H, L_A, L_B]
        b_ba = b_ba_raw.permute(2, 0, 1)  # [H, L_B, L_A]
        b_bb = b_bb_raw.permute(2, 0, 1)  # [H, L_B, L_B]
        del b_ab_raw, b_ba_raw, b_bb_raw
    else:
        b_ab = b_ba = b_bb = None

    # 2. Apply ending-node bias transpose convention if required (Boltz-2: bias_from_untransposed=False).
    m_arange = torch.arange(m, device=dev, dtype=torch.long)
    u_neg = (-m_arange) % m
    if transpose and not conventions.bias_from_untransposed:
        b_eff_aa = b_aa.index_select(1, u_neg).transpose(-1, -2)
        b_eff_ab = None if b_ba is None else b_ba.transpose(-1, -2)
        b_eff_ba = None if b_ab is None else b_ab.transpose(-1, -2)
        b_eff_bb = None if b_bb is None else b_bb.transpose(-1, -2)
    else:
        b_eff_aa, b_eff_ab, b_eff_ba, b_eff_bb = b_aa, b_ab, b_ba, b_bb

    # 3. Expand effective bias [H, N, N] in canonical [A_0..A_{M-1}, B] order for A-slices.
    circ_idx = (m_arange[None, :] - m_arange[:, None]) % m
    b_aa_full = b_eff_aa[:, circ_idx].permute(0, 1, 3, 2, 4).reshape(heads, m * l_a, m * l_a)
    if has_b:
        assert b_eff_ab is not None and b_eff_ba is not None and b_eff_bb is not None
        b_eff_full = torch.empty((heads, n_tot, n_tot), device=dev, dtype=dt)
        b_eff_full[:, : m * l_a, : m * l_a] = b_aa_full
        b_eff_full[:, : m * l_a, m * l_a :] = b_eff_ab.unsqueeze(1).expand(heads, m, l_a, l_b).reshape(heads, m * l_a, l_b)
        b_eff_full[:, m * l_a :, : m * l_a] = b_eff_ba.unsqueeze(2).expand(heads, l_b, m, l_a).reshape(heads, l_b, m * l_a)
        b_eff_full[:, m * l_a :, m * l_a :] = b_eff_bb
    else:
        b_eff_full = b_aa_full.contiguous()
    del b_aa_full

    # 4. Run A-slices (L_A outer slices over N keys).
    if not transpose:
        a_part = state.z_aa.permute(1, 0, 2, 3).reshape(l_a, m * l_a, c)
        if has_b:
            assert state.z_ab is not None
            rows_a = torch.cat([a_part, state.z_ab[0]], dim=1).contiguous()
        else:
            rows_a = a_part.contiguous()
        _run_triattn_slices(rows_a, b_eff_full, w, w_qkvg, w_out, policy=policy, conventions=conventions, pad_align=align)
        state.z_aa.copy_(rows_a[:, : m * l_a].reshape(l_a, m, l_a, c).permute(1, 0, 2, 3))
        if has_b:
            assert state.z_ab is not None
            state.z_ab[0].copy_(rows_a[:, m * l_a :])
        del rows_a
    else:
        a_part = state.z_aa.index_select(0, u_neg).permute(2, 0, 1, 3).reshape(l_a, m * l_a, c)
        if has_b:
            assert state.z_ba is not None
            cols_a = torch.cat([a_part, state.z_ba[0].transpose(0, 1)], dim=1).contiguous()
        else:
            cols_a = a_part.contiguous()
        _run_triattn_slices(cols_a, b_eff_full, w, w_qkvg, w_out, policy=policy, conventions=conventions, pad_align=align)
        state.z_aa.copy_(cols_a[:, : m * l_a].reshape(l_a, m, l_a, c).permute(1, 2, 0, 3).index_select(0, u_neg))
        if has_b:
            assert state.z_ba is not None
            state.z_ba[0].copy_(cols_a[:, m * l_a :].transpose(0, 1))
        del cols_a
    del b_eff_full

    # 5. Run B-slices (L_B outer slices) collapsed from N down to (L_A + L_B) via exact Theorem 2 LSE bias.
    if has_b:
        assert b_eff_ab is not None and b_eff_ba is not None and b_eff_bb is not None
        assert state.z_ab is not None and state.z_ba is not None and state.z_bb is not None
        l_ab_tot = l_a + l_b
        b_lse = torch.empty((heads, l_ab_tot, l_ab_tot), device=dev, dtype=dt)
        b_lse[:, :l_a, :l_a] = torch.logsumexp(b_eff_aa.float(), dim=1).to(dtype=dt)
        b_lse[:, :l_a, l_a:] = b_eff_ab
        b_lse[:, l_a:, :l_a] = (b_eff_ba.float() + math.log(float(m))).to(dtype=dt)
        b_lse[:, l_a:, l_a:] = b_eff_bb

        if not transpose:
            rows_b = torch.cat([state.z_ba[0], state.z_bb], dim=1).contiguous()  # [L_B, L_A + L_B, C]
            _run_triattn_slices(rows_b, b_lse, w, w_qkvg, w_out, policy=policy, conventions=conventions, pad_align=align)
            state.z_ba[0].copy_(rows_b[:, :l_a])
            state.z_bb.copy_(rows_b[:, l_a:])
            del rows_b
        else:
            cols_b = torch.cat([state.z_ab[0].transpose(0, 1), state.z_bb.transpose(0, 1)], dim=1).contiguous()
            _run_triattn_slices(cols_b, b_lse, w, w_qkvg, w_out, policy=policy, conventions=conventions, pad_align=align)
            state.z_ab[0].copy_(cols_b[:, :l_a].transpose(0, 1))
            state.z_bb.copy_(cols_b[:, l_a:].transpose(0, 1))
            del cols_b
        del b_lse

    return state


@torch.no_grad()
def quotient_single_attn_2a(
    w_logits: PairLogitsWeights,
    w_attn: PairBiasAttentionWeights,
    state: QuotientPairState,
    single_state: QuotientSingleState,
    *,
    policy: FastPolicy,
    conventions: TrunkConventions,
) -> QuotientSingleState:
    """Exact LSE-collapsed ``(L_A + L_B) x (L_A + L_B)`` single-track attention (Theorem 3), updating ``single_state`` in place."""
    m, l_a, _, c = state.z_aa.shape
    l_b = state.layout.l_b
    has_b = l_b > 0 and state.z_ab is not None and single_state.s_b is not None
    dev = single_state.s_a.device
    s_dt = single_state.s_a.dtype
    fv = bool(conventions.single_logits_fast_variance)

    z_aa_in = state.z_aa.reshape(m * l_a, l_a, c)
    if z_aa_in.dtype != s_dt:
        z_aa_in = z_aa_in.to(s_dt)
    logits_aa = attention_ops.project_pair_logits(z_aa_in, w_logits, backend=policy.backend, fast_variance=fv)
    heads = int(logits_aa.shape[0])
    lse_aa = torch.logsumexp(logits_aa.reshape(heads, m, l_a, l_a).float(), dim=1)
    del logits_aa

    if has_b:
        assert state.z_ab is not None and state.z_ba is not None and state.z_bb is not None and single_state.s_b is not None
        zab_in = state.z_ab[0] if state.z_ab.dtype == s_dt else state.z_ab[0].to(s_dt)
        zba_in = state.z_ba[0] if state.z_ba.dtype == s_dt else state.z_ba[0].to(s_dt)
        zbb_in = state.z_bb if state.z_bb.dtype == s_dt else state.z_bb.to(s_dt)
        l_ab = attention_ops.project_pair_logits(zab_in, w_logits, backend=policy.backend, fast_variance=fv)
        l_ba = attention_ops.project_pair_logits(zba_in, w_logits, backend=policy.backend, fast_variance=fv)
        l_bb = attention_ops.project_pair_logits(zbb_in, w_logits, backend=policy.backend, fast_variance=fv)

        l_tot = l_a + l_b
        logits_lse = torch.empty((heads, l_tot, l_tot), device=dev, dtype=s_dt)
        logits_lse[:, :l_a, :l_a] = lse_aa.to(s_dt)
        logits_lse[:, :l_a, l_a:] = l_ab
        logits_lse[:, l_a:, :l_a] = (l_ba.float() + math.log(float(m))).to(s_dt)
        logits_lse[:, l_a:, l_a:] = l_bb
        del l_ab, l_ba, l_bb

        s_cat = torch.cat([single_state.s_a, single_state.s_b], dim=0).contiguous()
        seq_ones = torch.ones((l_tot,), device=dev, dtype=s_dt)
        trunk_gpu.single_attention(w_attn, s_cat, seq_ones, logits_lse, policy, conventions)
        single_state.s_a.copy_(s_cat[:l_a])
        single_state.s_b.copy_(s_cat[l_a:])
        del s_cat, logits_lse
    else:
        logits_lse = lse_aa.to(s_dt).contiguous()
        seq_ones = torch.ones((l_a,), device=dev, dtype=s_dt)
        trunk_gpu.single_attention(w_attn, single_state.s_a, seq_ones, logits_lse, policy, conventions)
        del logits_lse

    return single_state


@torch.no_grad()
def quotient_pairformer_block_2a(
    w: PairformerBlockWeights,
    state: QuotientPairState,
    single_state: QuotientSingleState | None,
    *,
    policy: FastPolicy,
    conventions: TrunkConventions,
    bmm_dtype: torch.dtype | None = None,
    channel_chunk: int = DEFAULT_TRIMUL_CHANNEL_CHUNK,
) -> tuple[QuotientPairState, QuotientSingleState | None]:
    """Run one exact Case 2a Pairformer block on ``QuotientPairState`` (and optional ``QuotientSingleState``)."""
    m, l_a, _, c = state.z_aa.shape
    has_b = state.layout.l_b > 0 and state.z_ab is not None

    quotient_trimul_2a(
        w.pair.triangle_multiplication_outgoing, state,
        outgoing=True, fast_variance=conventions.triangle_multiplication_fast_variance,
        bmm_dtype=bmm_dtype, channel_chunk=channel_chunk, backend=policy.backend,
    )
    quotient_trimul_2a(
        w.pair.triangle_multiplication_incoming, state,
        outgoing=False, fast_variance=conventions.triangle_multiplication_fast_variance,
        bmm_dtype=bmm_dtype, channel_chunk=channel_chunk, backend=policy.backend,
    )
    quotient_triattn_2a(
        w.pair.triangle_attention_starting, state,
        transpose=False, policy=policy, conventions=conventions,
    )
    quotient_triattn_2a(
        w.pair.triangle_attention_ending, state,
        transpose=True, policy=policy, conventions=conventions,
    )
    trunk_gpu.transition(w.pair.pair_transition, state.z_aa.reshape(m * l_a, l_a, c), policy, conventions)
    if has_b:
        assert state.z_ab is not None and state.z_ba is not None and state.z_bb is not None
        trunk_gpu.transition(w.pair.pair_transition, state.z_ab[0], policy, conventions)
        trunk_gpu.transition(w.pair.pair_transition, state.z_ba[0], policy, conventions)
        trunk_gpu.transition(w.pair.pair_transition, state.z_bb, policy, conventions)

    if single_state is not None:
        quotient_single_attn_2a(
            w.single_pair_logits, w.single_attention, state, single_state,
            policy=policy, conventions=conventions,
        )
        trunk_gpu.transition(w.single_transition, single_state.s_a, policy, conventions)
        if has_b and single_state.s_b is not None:
            trunk_gpu.transition(w.single_transition, single_state.s_b, policy, conventions)

    return state, single_state


@torch.no_grad()
def quotient_pairformer_stack_2a(
    blocks: Sequence[PairformerBlockWeights],
    state: QuotientPairState,
    single_state: QuotientSingleState | None,
    *,
    policy: FastPolicy,
    conventions: TrunkConventions,
    bmm_dtype: torch.dtype | None = None,
    channel_chunk: int = DEFAULT_TRIMUL_CHANNEL_CHUNK,
) -> tuple[QuotientPairState, QuotientSingleState | None]:
    """Run a full Case 2a Pairformer stack in compact quotient storage."""
    st = state.to(dtype=policy.dtype)
    ss = None if single_state is None else single_state.to(dtype=policy.single_track_dtype)
    for w in blocks:
        st, ss = quotient_pairformer_block_2a(
            w, st, ss, policy=policy, conventions=conventions,
            bmm_dtype=bmm_dtype, channel_chunk=channel_chunk,
        )
    return st, ss


# ------------------------------------------------------------------ Honest Case 2b Non-Closure Diagnostic Probe


def case2b_analytical_epsilon(m: int, l_a: int, l_b: int, alpha_asym: float) -> float:
    """Exact bilinear-product Case 2b ``TriMul`` non-circulant Frobenius fraction for operand asymmetry ``alpha_asym``."""
    if m <= 1 or l_a <= 0 or l_b <= 0 or alpha_asym <= 0.0:
        return 0.0
    p = min(1.0, max(0.0, float(alpha_asym) ** 2))
    return (
        math.sqrt(max(0.0, 2.0 * p - p * p))
        * math.sqrt(float(l_b) / float(m * l_a + l_b))
        * math.sqrt(1.0 - 1.0 / float(m))
    )


def _project_circulant_aa(mat_aa: torch.Tensor, m: int, l_a: int) -> torch.Tensor:
    """Orthogonal projection ``Pi_circ`` of ``[..., M*L_A, M*L_A]`` onto the block-circulant subspace."""
    lead = mat_aa.shape[:-2]
    blks = mat_aa.reshape(*lead, m, l_a, m, l_a)
    out = torch.empty_like(blks)
    for h in range(m):
        acc = torch.zeros((*lead, l_a, l_a), device=mat_aa.device, dtype=mat_aa.dtype)
        for u in range(m):
            acc = acc + blks[..., u, :, (u + h) % m, :]
        acc = acc / float(m)
        for u in range(m):
            out[..., u, :, (u + h) % m, :] = acc
    return out.reshape(*lead, m * l_a, m * l_a)


@torch.no_grad()
def check_case2b_delta_rank_fp64(m: int, l_a: int, l_b: int, *, seed: int = 105) -> dict[str, Any]:
    """Verify exact FP64 matrix rank ``<= L_B`` of ``Delta_AA^out`` and ``Delta_AA^in`` plus Fourier cross-mode leakage."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + m * 31 + l_a * 7 + l_b)
    a_orb = torch.randn((m, l_a, l_a), generator=gen, dtype=torch.float64)
    b_orb = torch.randn((m, l_a, l_a), generator=gen, dtype=torch.float64)
    a_ab = torch.randn((m, l_a, l_b), generator=gen, dtype=torch.float64)
    b_ab = torch.randn((m, l_a, l_b), generator=gen, dtype=torch.float64)
    a_ba = torch.randn((m, l_b, l_a), generator=gen, dtype=torch.float64)
    b_ba = torch.randn((m, l_b, l_a), generator=gen, dtype=torch.float64)

    n_a = m * l_a
    a_aa = torch.empty((n_a, n_a), dtype=torch.float64)
    b_aa = torch.empty((n_a, n_a), dtype=torch.float64)
    for u in range(m):
        for v in range(m):
            h = (v - u) % m
            a_aa[u * l_a : (u + 1) * l_a, v * l_a : (v + 1) * l_a] = a_orb[h]
            b_aa[u * l_a : (u + 1) * l_a, v * l_a : (v + 1) * l_a] = b_orb[h]

    a_ab_mat = a_ab.reshape(n_a, l_b)
    b_ab_mat = b_ab.reshape(n_a, l_b)
    a_ba_mat = a_ba.permute(1, 0, 2).reshape(l_b, n_a)
    b_ba_mat = b_ba.permute(1, 0, 2).reshape(l_b, n_a)

    # Full outgoing AA block minus pure block-circulant AA contraction
    o_aa_out_full = a_aa @ b_aa.T + a_ab_mat @ b_ab_mat.T
    delta_out = o_aa_out_full - (a_aa @ b_aa.T)
    sv_out = torch.linalg.svdvals(delta_out)

    # Full incoming AA block minus pure block-circulant AA contraction
    o_aa_in_full = b_aa.T @ a_aa + b_ba_mat.T @ a_ba_mat
    delta_in = o_aa_in_full - (b_aa.T @ a_aa)
    sv_in = torch.linalg.svdvals(delta_in)

    # Verify Fourier-basis off-diagonal cross-frequency leakage (r != s)
    q_f32, _ = gate103._real_cyclic_dft_matrices(m, torch.device("cpu"))
    u_dft = torch.kron(q_f32.double(), torch.eye(l_a, dtype=torch.float64))
    delta_freq = u_dft @ delta_out @ u_dft.T
    diag_sq = 0.0
    for r in range(m):
        blk = delta_freq[r * l_a : (r + 1) * l_a, r * l_a : (r + 1) * l_a]
        diag_sq += float(blk.pow(2).sum().item())
    tot_sq = float(delta_freq.pow(2).sum().item())
    offdiag_rel_frob = math.sqrt(max(0.0, tot_sq - diag_sq) / max(tot_sq, 1e-30))

    sv_out_lb = float(sv_out[l_b].item()) if n_a > l_b else 0.0
    sv_in_lb = float(sv_in[l_b].item()) if n_a > l_b else 0.0
    return {
        "m": m,
        "l_a": l_a,
        "l_b": l_b,
        "sv_out_at_lb_minus_1": float(sv_out[l_b - 1].item()),
        "sv_out_at_lb": sv_out_lb,
        "sv_in_at_lb_minus_1": float(sv_in[l_b - 1].item()),
        "sv_in_at_lb": sv_in_lb,
        "fourier_offdiag_rel_frob": offdiag_rel_frob,
        "rank_le_lb_verified": bool(sv_out_lb < 1e-11 and sv_in_lb < 1e-11),
    }


@torch.no_grad()
def measure_case2b_trimul_drift(
    m: int,
    l_a: int,
    l_b: int,
    alpha_asym: float,
    *,
    channels: int = 8,
    seed: int = 105,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Measure single-op Case 2b ``TriMul`` non-circulant Frobenius fraction vs Theorem 4 analytical law."""
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + m * 101 + l_b * 13 + int(round(alpha_asym * 1000)))
    # Unit-variance block-circulant A_AA, B_AA and asymmetric A_AB, B_AB with exact asymmetry ratio alpha_asym.
    a_orb = torch.randn((channels, m, l_a, l_a), generator=gen, dtype=torch.float32).to(dev)
    b_orb = torch.randn((channels, m, l_a, l_a), generator=gen, dtype=torch.float32).to(dev)

    # Direct operand asymmetry parameterization p = alpha_asym^2 (no hidden reparameterization).
    p = min(1.0, max(0.0, float(alpha_asym) ** 2))
    s_sym = math.sqrt(max(0.0, 1.0 - p))
    s_asym = math.sqrt(max(0.0, p))

    a_bar = torch.randn((channels, 1, l_a, l_b), generator=gen, dtype=torch.float32).to(dev)
    b_bar = torch.randn((channels, 1, l_a, l_b), generator=gen, dtype=torch.float32).to(dev)
    ea = torch.randn((channels, m, l_a, l_b), generator=gen, dtype=torch.float32).to(dev)
    eb = torch.randn((channels, m, l_a, l_b), generator=gen, dtype=torch.float32).to(dev)
    a_ab_4d = s_sym * a_bar + s_asym * ea
    b_ab_4d = s_sym * b_bar + s_asym * eb
    delta_a_ab = a_ab_4d - a_ab_4d.mean(dim=1, keepdim=True)
    delta_b_ab = b_ab_4d - b_ab_4d.mean(dim=1, keepdim=True)
    actual_operand_alpha_asym = float(torch.linalg.vector_norm(delta_a_ab).item()) / max(
        float(torch.linalg.vector_norm(a_ab_4d).item()), 1e-12
    )
    actual_operand_b_alpha_asym = float(torch.linalg.vector_norm(delta_b_ab).item()) / max(
        float(torch.linalg.vector_norm(b_ab_4d).item()), 1e-12
    )
    a_ab = a_ab_4d.reshape(channels, m * l_a, l_b)
    b_ab = b_ab_4d.reshape(channels, m * l_a, l_b)

    m_arange = torch.arange(m, device=dev, dtype=torch.long)
    circ_idx = (m_arange[None, :] - m_arange[:, None]) % m
    a_aa = a_orb[:, circ_idx].permute(0, 1, 3, 2, 4).reshape(channels, m * l_a, m * l_a)
    b_aa = b_orb[:, circ_idx].permute(0, 1, 3, 2, 4).reshape(channels, m * l_a, m * l_a)

    o_aa = torch.bmm(a_aa, b_aa.transpose(1, 2)) + torch.bmm(a_ab, b_ab.transpose(1, 2))
    o_circ = _project_circulant_aa(o_aa, m, l_a)
    measured = float(torch.linalg.vector_norm(o_aa - o_circ).item()) / max(
        float(torch.linalg.vector_norm(o_aa).item()), 1e-12
    )
    predicted = case2b_analytical_epsilon(m, l_a, l_b, alpha_asym)
    rel_err = abs(measured - predicted) / max(predicted, 1e-12)
    return {
        "m": m,
        "l_a": l_a,
        "l_b": l_b,
        "alpha_asym": float(alpha_asym),
        "p_operand_asym_var_share": p,
        "actual_operand_alpha_asym": actual_operand_alpha_asym,
        "actual_operand_b_alpha_asym": actual_operand_b_alpha_asym,
        "epsilon_trimul_measured": measured,
        "epsilon_trimul_predicted": predicted,
        "rel_err_vs_law": rel_err,
    }


def _make_synthetic_layout_and_masks(
    m: int,
    l_a: int,
    l_b: int,
    *,
    pad_extra: int = 0,
    device: torch.device | str = "cpu",
    interleaved: bool = False,
) -> tuple[QuotientBlockLayout, torch.Tensor, torch.Tensor]:
    """Construct a synthetic ``QuotientBlockLayout`` plus ``seq_mask`` and ``pair_mask``."""
    n_val = m * l_a + l_b
    n_pad = n_val + int(pad_extra)
    asym_list: list[int] = []
    ent_list: list[int] = []
    sym_list: list[int] = []
    cid = 0
    if interleaved and l_a >= 2:
        e1 = l_a // 2
        e2 = l_a - e1
        for u in range(m):
            asym_list.extend([cid] * e1)
            ent_list.extend([0] * e1)
            sym_list.extend([u + 1] * e1)
            cid += 1
        if l_b > 0:
            asym_list.extend([cid] * l_b)
            ent_list.extend([99] * l_b)
            sym_list.extend([1] * l_b)
            cid += 1
        for u in range(m):
            asym_list.extend([cid] * e2)
            ent_list.extend([1] * e2)
            sym_list.extend([u + 1] * e2)
            cid += 1
    else:
        for u in range(m):
            asym_list.extend([cid] * l_a)
            ent_list.extend([0] * l_a)
            sym_list.extend([u + 1] * l_a)
            cid += 1
        if l_b > 0:
            asym_list.extend([cid] * l_b)
            ent_list.extend([1] * l_b)
            sym_list.extend([1] * l_b)
            cid += 1

    dev = torch.device(device)
    valid_idx = torch.arange(n_val, dtype=torch.long)
    layout = build_quotient_layout(
        torch.tensor(asym_list, dtype=torch.long),
        torch.tensor(ent_list, dtype=torch.long),
        torch.tensor(sym_list, dtype=torch.long),
        valid_idx,
        n_pad,
        device=dev,
        flop_cut_min=1.0,
        vram_cut_min=1.0,
    )
    seq_mask = torch.zeros((n_pad,), device=dev, dtype=torch.float32)
    seq_mask[:n_val] = 1.0
    pair_mask = seq_mask[:, None] * seq_mask[None, :]
    return layout, seq_mask, pair_mask


def _move_block_to_device(block: PairformerBlockWeights, device: torch.device) -> PairformerBlockWeights:
    from src.ops.weights import (
        PairBiasAttentionWeights,
        PairLogitsWeights,
        TransitionWeights,
    )
    from src.stacks.weights import PairUpdateWeights

    def _mv_tm(w: TriangleMultiplicationWeights) -> TriangleMultiplicationWeights:
        return TriangleMultiplicationWeights(
            ln_scale=w.ln_scale.to(device), ln_offset=w.ln_offset.to(device),
            w_projection=w.w_projection.to(device), w_gate=w.w_gate.to(device),
            center_scale=w.center_scale.to(device), center_offset=w.center_offset.to(device),
            w_output=w.w_output.to(device), w_gating=w.w_gating.to(device),
        )

    def _mv_ta(w: TriangleAttentionWeights) -> TriangleAttentionWeights:
        return TriangleAttentionWeights(
            norm_scale=w.norm_scale.to(device), norm_offset=w.norm_offset.to(device),
            pair_bias=w.pair_bias.to(device), q=w.q.to(device), k=w.k.to(device),
            v=w.v.to(device), gate=w.gate.to(device), output=w.output.to(device),
            num_heads=w.num_heads,
        )

    def _mv_tr(w: TransitionWeights) -> TransitionWeights:
        return TransitionWeights(
            norm_scale=w.norm_scale.to(device), norm_offset=w.norm_offset.to(device),
            glu=w.glu.to(device), output=w.output.to(device),
        )

    pair_w = PairUpdateWeights(
        _mv_tm(block.pair.triangle_multiplication_outgoing),
        _mv_tm(block.pair.triangle_multiplication_incoming),
        _mv_ta(block.pair.triangle_attention_starting),
        _mv_ta(block.pair.triangle_attention_ending),
        _mv_tr(block.pair.pair_transition),
    )
    sl = block.single_pair_logits
    sa = block.single_attention
    st = block.single_transition
    return PairformerBlockWeights(
        pair=pair_w,
        single_pair_logits=None if sl is None else PairLogitsWeights(
            sl.norm_scale.to(device), sl.norm_offset.to(device), sl.projection.to(device),
        ),
        single_attention=None if sa is None else PairBiasAttentionWeights(
            norm_scale=sa.norm_scale.to(device), norm_offset=sa.norm_offset.to(device),
            q=sa.q.to(device), q_bias=sa.q_bias.to(device),
            k=sa.k.to(device), v=sa.v.to(device), gate=sa.gate.to(device),
            output=sa.output.to(device), num_heads=sa.num_heads,
        ),
        single_transition=None if st is None else _mv_tr(st),
    )


@torch.no_grad()
def measure_case2b_multiblock_epitope_smear(
    m: int,
    l_a: int,
    l_b: int,
    *,
    num_blocks: int = 4,
    alpha_asym: float = 1.0,
    c_pair: int = 16,
    c_single: int = 16,
    heads: int = 2,
    h_dim: int = 8,
    seed: int = 105,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Quantify multi-block Case 2b non-circulant drift and copy-0 vs copy-1 epitope smear under forced projection."""
    dev = torch.device(device)
    torch.manual_seed(int(seed) + m * 29 + l_b * 7 + num_blocks)
    layout, seq_mask, pair_mask = _make_synthetic_layout_and_masks(m, l_a, l_b, device=dev)
    blocks = [
        _move_block_to_device(gate102._make_random_pairformer_block(c_pair, c_single, heads=heads, h_dim=h_dim), dev)
        for _ in range(num_blocks)
    ]
    policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=max(8, l_a))

    # Start with strictly block-circulant Z_AA + localized binding perturbation exclusively on copy 0 (A_0 <-> B).
    z_aa_init = torch.randn((m, l_a, l_a, c_pair), device=dev, dtype=torch.float32) * 0.3
    z_ab_base = torch.randn((1, l_a, l_b, c_pair), device=dev, dtype=torch.float32) * 0.2
    z_ba_base = torch.randn((1, l_b, l_a, c_pair), device=dev, dtype=torch.float32) * 0.2
    z_bb_init = torch.randn((l_b, l_b, c_pair), device=dev, dtype=torch.float32) * 0.3
    s_a_init = torch.randn((l_a, c_single), device=dev, dtype=torch.float32) * 0.3
    s_b_init = torch.randn((l_b, c_single), device=dev, dtype=torch.float32) * 0.3

    init_state = QuotientPairState(z_aa_init, z_ab_base, z_ba_base, z_bb_init, layout)
    init_single = QuotientSingleState(s_a_init, s_b_init, layout)
    z_dense0 = expand_quotient_to_dense(init_state)
    s_dense0 = expand_quotient_to_single(init_single)

    assert layout.unit_idx is not None and layout.core_idx is not None
    u0 = layout.unit_idx[0]
    u1 = layout.unit_idx[1]
    b_idx = layout.core_idx
    # Localized copy-0 binding epitope signal (absent on copies 1..M-1)
    epitope_ab = torch.randn((l_a, l_b, c_pair), device=dev, dtype=torch.float32) * (0.6 * float(alpha_asym))
    epitope_ba = torch.randn((l_b, l_a, c_pair), device=dev, dtype=torch.float32) * (0.6 * float(alpha_asym))
    z_dense0[u0[:, None], b_idx[None, :]] = z_dense0[u0[:, None], b_idx[None, :]] + epitope_ab
    z_dense0[b_idx[:, None], u0[None, :]] = z_dense0[b_idx[:, None], u0[None, :]] + epitope_ba

    # 1. Ground-truth exact dense Pairformer
    z_ref, _s_ref = trunk_gpu.pairformer_stack(
        blocks, z_dense0, s_dense0, pair_mask, seq_mask, policy=policy, conventions=AF3_TRUNK_CONVENTIONS,
    )

    # 2. Forced Case 2a circulant projection (diagnostic only; NEVER default!)
    st_proj = project_dense_to_quotient(z_dense0, layout)
    ss_proj = project_single_to_quotient(s_dense0, layout)
    st_proj, _ss_proj = quotient_pairformer_stack_2a(
        blocks, st_proj, ss_proj, policy=policy, conventions=AF3_TRUNK_CONVENTIONS,
    )
    z_proj = expand_quotient_to_dense(st_proj)

    # Measure non-circulant fraction of dense Z_AA and copy-0 vs copy-1 epitope smearing
    u_all = layout.unit_idx.reshape(-1)
    z_aa_ref = z_ref.index_select(0, u_all).index_select(1, u_all).permute(2, 0, 1)  # [C, M*L_A, M*L_A]
    z_aa_ref_circ = _project_circulant_aa(z_aa_ref, m, l_a)
    z_aa_noncirc_rel_frob = _rel_rmse(z_aa_ref, z_aa_ref_circ)

    ab0_ref = z_ref[u0[:, None], b_idx[None, :]]
    ab1_ref = z_ref[u1[:, None], b_idx[None, :]]
    ab0_proj = z_proj[u0[:, None], b_idx[None, :]]
    ab1_proj = z_proj[u1[:, None], b_idx[None, :]]
    return {
        "m": m,
        "l_a": l_a,
        "l_b": l_b,
        "num_blocks": num_blocks,
        "alpha_asym": float(alpha_asym),
        "z_aa_noncirc_rel_frob": z_aa_noncirc_rel_frob,
        "copy0_vs_copy1_true_diff": _rel_rmse(ab0_ref, ab1_ref),
        "epitope_copy0_smear_rel_err": _rel_rmse(ab0_proj, ab0_ref),
        "epitope_copy1_leak_rel_err": _rel_rmse(ab1_proj, ab1_ref),
        "case2b_exact": False,
        "default_runtime_policy": "fallback_dense_m1",
    }


@torch.no_grad()
def probe_case2b_drift(
    *,
    m_list: Sequence[int] = (4, 12),
    l_a: int = 64,
    l_b_list: Sequence[int] = (16, 64),
    alpha_list: Sequence[float] = (0.1, 0.5, 1.0),
    rank_cases: Sequence[tuple[int, int, int]] = ((4, 16, 8), (6, 16, 16), (12, 16, 8)),
    block_counts: Sequence[int] = (1, 4),
    seed: int = 105,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Run honest Case 2b non-closure diagnostics: FP64 rank proof, TriMul analytical law, and epitope smear."""
    rank_rows = [check_case2b_delta_rank_fp64(m, la, lb, seed=seed) for (m, la, lb) in rank_cases]
    trimul_rows = [
        measure_case2b_trimul_drift(m, l_a, lb, alpha, seed=seed, device=device)
        for m in m_list
        for lb in l_b_list
        for alpha in alpha_list
    ]
    smear_rows = [
        measure_case2b_multiblock_epitope_smear(
            m=4, l_a=8, l_b=6, num_blocks=nb, alpha_asym=1.0, seed=seed, device=device,
        )
        for nb in block_counts
    ]
    return {
        "case2b_exact": False,
        "default_runtime_policy": "fallback_dense_m1",
        "fp64_rank_checks": rank_rows,
        "trimul_drift_table": trimul_rows,
        "multiblock_epitope_smear": smear_rows,
    }


# ------------------------------------------------------------------ 2x2 Quotient Diffusion Bias Attention


def _pad_last_dim_stride(t: torch.Tensor, align: int = 8) -> torch.Tensor:
    if align <= 1:
        return t.contiguous()
    last = int(t.shape[-1])
    rem = last % int(align)
    if rem == 0:
        return t.contiguous()
    out = torch.zeros((*t.shape[:-1], last + (int(align) - rem)), device=t.device, dtype=t.dtype)
    out[..., :last].copy_(t)
    return out


@torch.no_grad()
def quotient_diffusion_bias_attn_ref(
    q_a: torch.Tensor,  # [B, H, M, L_A, D]
    k_a: torch.Tensor,  # [B, H, M, L_A, D]
    v_a: torch.Tensor,  # [B, H, M, L_A, D]
    l_aa: torch.Tensor,  # [H, K_AA, L_A, L_A_stride]
    lut_aa: torch.Tensor,  # [M, M]
    *,
    q_b: torch.Tensor | None = None,  # [B, H, L_B, D]
    k_b: torch.Tensor | None = None,  # [B, H, L_B, D]
    v_b: torch.Tensor | None = None,  # [B, H, L_B, D]
    l_ab: torch.Tensor | None = None,  # [H, K_AB, L_A, L_B_stride]
    l_ba: torch.Tensor | None = None,  # [H, K_BA, L_B, L_A_stride]
    l_bb: torch.Tensor | None = None,  # [H, L_B, L_B_stride]
    lut_ab: torch.Tensor | None = None,  # [M]
    lut_ba: torch.Tensor | None = None,  # [M]
    mask_a: torch.Tensor | None = None,  # [B, M, L_A]
    mask_b: torch.Tensor | None = None,  # [B, L_B]
    scale: float | None = None,
    mask_value: float = ADDITIVE_MASK_VALUE,
    mask_mode: str = "additive",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact FP32-softmax reference for 2x2 partitioned quotient diffusion attention (Case 2a ``K_AB=1`` & 2b ``K_AB=M``)."""
    if q_a.ndim != 5 or k_a.shape != q_a.shape or v_a.shape != q_a.shape:
        raise ValueError(f"q_a, k_a, v_a must be matching 5D [B, H, M, L_A, D], got {tuple(q_a.shape)}")
    if mask_mode not in ("additive", "where"):
        raise ValueError(f"mask_mode must be 'additive' or 'where', got {mask_mode!r}")

    b, h, m, l_a, d = (int(x) for x in q_a.shape)
    dev = q_a.device
    eff_scale = (float(d) ** -0.5) if scale is None else float(scale)

    l_b = 0 if q_b is None else int(q_b.shape[2])
    has_b = l_b > 0
    if tuple(lut_aa.shape) != (m, m):
        raise ValueError(f"lut_aa must have shape {(m, m)}, got {tuple(lut_aa.shape)}")
    if int(l_aa.shape[0]) != h or int(l_aa.shape[2]) != l_a or int(l_aa.shape[3]) < l_a:
        raise ValueError(f"l_aa shape {tuple(l_aa.shape)} incompatible with H={h}, L_A={l_a}")

    lut_aa_l = lut_aa.to(device=dev, dtype=torch.long)
    l_aa_trim = l_aa[:, :, :, :l_a].float()
    n_a = m * l_a

    k_all_list = [k_a.reshape(b, h, n_a, d).float()]
    v_all_list = [v_a.reshape(b, h, n_a, d).float()]
    if has_b:
        if k_b is None or v_b is None or l_ab is None or l_ba is None or l_bb is None or lut_ab is None or lut_ba is None:
            raise ValueError("L_B > 0 requires q_b, k_b, v_b, l_ab, l_ba, l_bb, lut_ab, lut_ba")
        if tuple(q_b.shape) != (b, h, l_b, d) or k_b.shape != q_b.shape or v_b.shape != q_b.shape:
            raise ValueError(f"q_b, k_b, v_b must have shape {(b, h, l_b, d)}")
        if tuple(lut_ab.shape) != (m,) or tuple(lut_ba.shape) != (m,):
            raise ValueError(f"lut_ab and lut_ba must have shape {(m,)}")
        k_all_list.append(k_b.float())
        v_all_list.append(v_b.float())
        lut_ab_l = lut_ab.to(device=dev, dtype=torch.long)
        lut_ba_l = lut_ba.to(device=dev, dtype=torch.long)
        l_ab_trim = l_ab[:, :, :, :l_b].float()
        l_ba_trim = l_ba[:, :, :, :l_a].float()
        l_bb_trim = l_bb[:, :, :l_b].float()
    else:
        lut_ab_l = lut_ba_l = l_ab_trim = l_ba_trim = l_bb_trim = None

    k_all = torch.cat(k_all_list, dim=2)  # [B, H, N_tot, D]
    v_all = torch.cat(v_all_list, dim=2)

    has_mask = (mask_a is not None) or (has_b and mask_b is not None)
    if has_mask:
        km_a = (
            torch.ones((b, n_a), device=dev, dtype=torch.bool)
            if mask_a is None
            else (mask_a.to(device=dev) != 0).reshape(b, n_a)
        )
        if has_b:
            km_b = (
                torch.ones((b, l_b), device=dev, dtype=torch.bool)
                if mask_b is None
                else (mask_b.to(device=dev) != 0).reshape(b, l_b)
            )
            km_all = torch.cat([km_a, km_b], dim=1)  # [B, N_tot]
        else:
            km_all = km_a
    else:
        km_all = None

    def _apply_mask(scores: torch.Tensor, km: torch.Tensor | None) -> torch.Tensor:
        if km is None:
            return scores
        if mask_mode == "additive":
            return scores - (1.0 - km.float()) * float(mask_value)
        return torch.where(km, scores, torch.full_like(scores, constants.FLOAT32_MIN))

    # Row-chunked per (b, u) and (b, B) so long shapes never materialize [B, H, N, N].
    out_a = torch.empty((b, h, m, l_a, d), device=dev, dtype=v_a.dtype)
    out_b = (
        torch.empty((b, h, l_b, d), device=dev, dtype=v_b.dtype)
        if (has_b and v_b is not None)
        else (torch.empty((b, h, 0, d), device=dev, dtype=v_a.dtype) if q_b is not None else None)
    )

    for bi in range(b):
        kb = k_all[bi]  # [H, N_tot, D]
        vb = v_all[bi]
        kmb = None if km_all is None else km_all[bi][None, None, :]  # [1, 1, N_tot]
        for u in range(m):
            qu = q_a[bi, :, u].float()  # [H, L_A, D]
            b_u_aa = l_aa_trim[:, lut_aa_l[u]].permute(0, 2, 1, 3).reshape(h, l_a, n_a)
            if has_b:
                assert l_ab_trim is not None and lut_ab_l is not None
                b_u_ab = l_ab_trim[:, lut_ab_l[u]]  # [H, L_A, L_B]
                bias_u = torch.cat([b_u_aa, b_u_ab], dim=-1)  # [H, L_A, N_tot]
            else:
                bias_u = b_u_aa
            sc = _apply_mask(torch.bmm(qu, kb.transpose(1, 2)) * eff_scale + bias_u, kmb)
            out_a[bi, :, u] = torch.bmm(torch.softmax(sc, dim=-1), vb).to(dtype=v_a.dtype)

        if has_b:
            assert q_b is not None and out_b is not None
            assert l_ba_trim is not None and l_bb_trim is not None and lut_ba_l is not None
            qb_i = q_b[bi].float()  # [H, L_B, D]
            b_ba_full = l_ba_trim[:, lut_ba_l].permute(0, 2, 1, 3).reshape(h, l_b, n_a)
            bias_b = torch.cat([b_ba_full, l_bb_trim], dim=-1)  # [H, L_B, N_tot]
            sc_b = _apply_mask(torch.bmm(qb_i, kb.transpose(1, 2)) * eff_scale + bias_b, kmb)
            out_b[bi] = torch.bmm(torch.softmax(sc_b, dim=-1), vb).to(dtype=out_b.dtype)

    return out_a, out_b


@torch.no_grad()
def quotient_diffusion_bias_attn(
    q_a: torch.Tensor,
    k_a: torch.Tensor,
    v_a: torch.Tensor,
    l_aa: torch.Tensor,
    lut_aa: torch.Tensor,
    *,
    q_b: torch.Tensor | None = None,
    k_b: torch.Tensor | None = None,
    v_b: torch.Tensor | None = None,
    l_ab: torch.Tensor | None = None,
    l_ba: torch.Tensor | None = None,
    l_bb: torch.Tensor | None = None,
    lut_ab: torch.Tensor | None = None,
    lut_ba: torch.Tensor | None = None,
    mask_a: torch.Tensor | None = None,
    mask_b: torch.Tensor | None = None,
    scale: float | None = None,
    mask_value: float = ADDITIVE_MASK_VALUE,
    mask_mode: str = "additive",
    allow_tf32: bool = False,
    backend: str = "torch",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Dispatch 2x2 quotient diffusion attention to PyTorch reference or fail-closed CuTe DSL kernel."""
    if backend == "torch":
        return quotient_diffusion_bias_attn_ref(
            q_a, k_a, v_a, l_aa, lut_aa,
            q_b=q_b, k_b=k_b, v_b=v_b, l_ab=l_ab, l_ba=l_ba, l_bb=l_bb,
            lut_ab=lut_ab, lut_ba=lut_ba, mask_a=mask_a, mask_b=mask_b,
            scale=scale, mask_value=mask_value, mask_mode=mask_mode,
        )
    if backend == "cute":
        if mask_mode not in ("additive", "where"):
            raise ValueError(f"mask_mode must be 'additive' or 'where', got {mask_mode!r}")
        return cute_quotient.launch(
            q_a, k_a, v_a, l_aa, lut_aa,
            q_b=q_b, k_b=k_b, v_b=v_b, l_ab=l_ab, l_ba=l_ba, l_bb=l_bb,
            lut_ab=lut_ab, lut_ba=lut_ba, mask_a=mask_a, mask_b=mask_b,
            scale=scale, additive=(mask_mode == "additive"), mask_value=mask_value,
            allow_tf32=allow_tf32,
        )
    raise ValueError(f"unsupported backend {backend!r}; expected 'torch' or 'cute'")


# ------------------------------------------------------------------ Entry Guard Latency Benchmark


def measure_m1_entry_guard_latency(
    lengths: Sequence[int] = (1024, 4096, 8192),
    *,
    repeats: int = 11,
) -> list[dict[str, Any]]:
    """Measure one-shot CPU Entry Guard wall time on ``M = 1`` heteromers (zero hooks, zero GPU allocs)."""
    rows: list[dict[str, Any]] = []
    for n_tok in lengths:
        # 4 distinct unique chains (M = 1 heteromer)
        c_lens = [n_tok // 4, n_tok // 4, n_tok // 4, n_tok - 3 * (n_tok // 4)]
        asym = torch.cat([torch.full((ln,), i, dtype=torch.long) for i, ln in enumerate(c_lens)])
        ent = asym.clone()
        sym = torch.ones((n_tok,), dtype=torch.long)
        batch = {
            "seq_mask": torch.ones((n_tok,), dtype=torch.float32),
            "asym_id": asym,
            "entity_id": ent,
            "sym_id": sym,
        }
        # Untimed warm-up
        layout, _ = inspect_quotient_layout(batch, model_name="af3", device="cpu")
        assert layout.regime == "dense_m1" and not layout.install_hooks and layout.unit_idx is None
        times_ms: list[float] = []
        for _ in range(max(1, int(repeats))):
            t0 = time.perf_counter()
            lay, _rep = inspect_quotient_layout(batch, model_name="af3", device="cpu")
            times_ms.append((time.perf_counter() - t0) * 1e3)
            assert lay.regime == "dense_m1" and not lay.install_hooks
        rows.append({
            "n_tokens": int(n_tok),
            "repeats": int(repeats),
            "median_ms": round(statistics.median(times_ms), 4),
            "min_ms": round(min(times_ms), 4),
            "max_ms": round(max(times_ms), 4),
            "regime": layout.regime,
            "install_hooks": layout.install_hooks,
            "gpu_alloc_bytes": 0,
        })
    return rows


# ------------------------------------------------------------------ Gate A CPU Check Stage


@torch.no_grad()
def run_stage_check(out_dir: Path | None = None) -> dict[str, Any]:
    """Run Gate A CPU verification suite: Case 2a FP32 grid, Case 2b drift, 2x2 diffusion ref, M=1 guard latency."""
    torch.manual_seed(105)
    policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=8)
    c_p, c_s, heads, h_dim = 16, 16, 2, 8

    # 1. Case 2a FP32 closure grid across M in {2, 3, 4, 6, 12} x L_B in {0, 5, 16}
    case2a_rows: list[dict[str, Any]] = []
    blocks_ref = [
        gate102._make_random_pairformer_block(c_p, c_s, heads=heads, h_dim=h_dim),
        gate102._make_random_pairformer_block(c_p, c_s, heads=heads, h_dim=h_dim),
    ]
    l_a = 6
    for m in (2, 3, 4, 6, 12):
        for l_b in (0, 5, 16):
            layout, seq_mask, pair_mask = _make_synthetic_layout_and_masks(
                m, l_a, l_b, pad_extra=2, device="cpu", interleaved=(l_b > 0 and m <= 4),
            )
            n_val = layout.n_val
            z_aa0 = torch.randn((m, l_a, l_a, c_p), dtype=torch.float32) * 0.25
            z_ab0 = torch.randn((1, l_a, l_b, c_p), dtype=torch.float32) * 0.25 if l_b > 0 else None
            z_ba0 = torch.randn((1, l_b, l_a, c_p), dtype=torch.float32) * 0.25 if l_b > 0 else None
            z_bb0 = torch.randn((l_b, l_b, c_p), dtype=torch.float32) * 0.25 if l_b > 0 else None
            s_a0 = torch.randn((l_a, c_s), dtype=torch.float32) * 0.25
            s_b0 = torch.randn((l_b, c_s), dtype=torch.float32) * 0.25 if l_b > 0 else None

            st0 = QuotientPairState(z_aa0, z_ab0, z_ba0, z_bb0, layout)
            ss0 = QuotientSingleState(s_a0, s_b0, layout)
            z_dense0 = expand_quotient_to_dense(st0)
            s_dense0 = expand_quotient_to_single(ss0)

            for conv_name, conv in (("af3", AF3_TRUNK_CONVENTIONS), ("boltz2", boltz2_trunk.BOLTZ2_TRUNK_CONVENTIONS)):
                ref_p, ref_s = trunk_gpu.pairformer_stack(
                    blocks_ref, z_dense0, s_dense0, pair_mask, seq_mask, policy=policy, conventions=conv,
                )
                st_in = project_dense_to_quotient(z_dense0, layout)
                ss_in = project_single_to_quotient(s_dense0, layout)
                st_out, ss_out = quotient_pairformer_stack_2a(
                    blocks_ref, st_in, ss_in, policy=policy, conventions=conv,
                )
                got_p = expand_quotient_to_dense(st_out)
                assert ss_out is not None
                got_s = expand_quotient_to_single(ss_out)

                p_rmse = _rel_rmse(got_p[:n_val, :n_val], ref_p[:n_val, :n_val])
                p_max = _max_abs(got_p[:n_val, :n_val], ref_p[:n_val, :n_val])
                s_rmse = _rel_rmse(got_s[:n_val], ref_s[:n_val])
                s_max = _max_abs(got_s[:n_val], ref_s[:n_val])
                assert p_rmse <= 1e-5 and p_max <= 1e-4, f"pair mismatch {conv_name} M={m} L_B={l_b}: rmse={p_rmse} max={p_max}"
                assert s_rmse <= 1e-5 and s_max <= 1e-4, f"single mismatch {conv_name} M={m} L_B={l_b}: rmse={s_rmse} max={s_max}"
                case2a_rows.append({
                    "conventions": conv_name,
                    "m": m,
                    "l_a": l_a,
                    "l_b": l_b,
                    "pair_rel_rmse": p_rmse,
                    "pair_max_abs": p_max,
                    "single_rel_rmse": s_rmse,
                    "single_max_abs": s_max,
                })

    # 2. Honest Case 2b drift table + FP64 rank proof + epitope smear
    case2b_diag = probe_case2b_drift(
        m_list=(4, 12), l_a=64, l_b_list=(16, 64), alpha_list=(0.1, 0.5, 1.0),
        rank_cases=((4, 16, 8), (6, 16, 16), (12, 16, 8)), block_counts=(1, 4), seed=105, device="cpu",
    )
    for r in case2b_diag["fp64_rank_checks"]:
        assert r["rank_le_lb_verified"], f"FP64 rank check failed: {r}"

    # 3. 2x2 diffusion ref check (Case 2a K_AB=1, Case 2b K_AB=M, and L_B=0)
    diff_rows: list[dict[str, Any]] = []
    for tag, m_d, l_a_d, l_b_d, k_ab in (
        ("case2a_m4_lb11", 4, 13, 11, 1),
        ("case2b_m4_lb11", 4, 13, 11, 4),
        ("pure_am_m5_lb0", 5, 13, 0, 0),
    ):
        b_d, h_d, d_d = 2, 4, 48
        q_a = torch.randn((b_d, h_d, m_d, l_a_d, d_d), dtype=torch.float32) * 0.3
        k_a = torch.randn((b_d, h_d, m_d, l_a_d, d_d), dtype=torch.float32) * 0.3
        v_a = torch.randn((b_d, h_d, m_d, l_a_d, d_d), dtype=torch.float32) * 0.3
        u_g = torch.arange(m_d, dtype=torch.int32)[:, None]
        v_g = torch.arange(m_d, dtype=torch.int32)[None, :]
        lut_aa = ((v_g - u_g) % m_d).to(torch.int32)
        l_aa = _pad_last_dim_stride(torch.randn((h_d, m_d, l_a_d, l_a_d), dtype=torch.float32) * 0.4, align=8)
        mask_a = torch.ones((b_d, m_d, l_a_d), dtype=torch.bool)
        mask_a[:, -1, -2:] = False

        if l_b_d > 0:
            q_b = torch.randn((b_d, h_d, l_b_d, d_d), dtype=torch.float32) * 0.3
            k_b = torch.randn((b_d, h_d, l_b_d, d_d), dtype=torch.float32) * 0.3
            v_b = torch.randn((b_d, h_d, l_b_d, d_d), dtype=torch.float32) * 0.3
            l_ab = _pad_last_dim_stride(torch.randn((h_d, k_ab, l_a_d, l_b_d), dtype=torch.float32) * 0.4, align=8)
            l_ba = _pad_last_dim_stride(torch.randn((h_d, k_ab, l_b_d, l_a_d), dtype=torch.float32) * 0.4, align=8)
            l_bb = _pad_last_dim_stride(torch.randn((h_d, l_b_d, l_b_d), dtype=torch.float32) * 0.4, align=8)
            lut_ab = torch.zeros((m_d,), dtype=torch.int32) if k_ab == 1 else torch.arange(m_d, dtype=torch.int32)
            lut_ba = lut_ab.clone()
            mask_b = torch.ones((b_d, l_b_d), dtype=torch.bool)
            mask_b[:, -1] = False
        else:
            q_b = k_b = v_b = l_ab = l_ba = l_bb = lut_ab = lut_ba = mask_b = None

        got_a, got_b = quotient_diffusion_bias_attn_ref(
            q_a, k_a, v_a, l_aa, lut_aa,
            q_b=q_b, k_b=k_b, v_b=v_b, l_ab=l_ab, l_ba=l_ba, l_bb=l_bb,
            lut_ab=lut_ab, lut_ba=lut_ba, mask_a=mask_a, mask_b=mask_b,
        )

        # Compare against direct full dense attention
        n_a = m_d * l_a_d
        n_tot = n_a + l_b_d
        q_full = q_a.reshape(b_d, h_d, n_a, d_d) if l_b_d == 0 else torch.cat([q_a.reshape(b_d, h_d, n_a, d_d), q_b], dim=2)
        k_full = k_a.reshape(b_d, h_d, n_a, d_d) if l_b_d == 0 else torch.cat([k_a.reshape(b_d, h_d, n_a, d_d), k_b], dim=2)
        v_full = v_a.reshape(b_d, h_d, n_a, d_d) if l_b_d == 0 else torch.cat([v_a.reshape(b_d, h_d, n_a, d_d), v_b], dim=2)
        b_full = torch.empty((h_d, n_tot, n_tot), dtype=torch.float32)
        for u in range(m_d):
            for v in range(m_d):
                b_full[:, u * l_a_d : (u + 1) * l_a_d, v * l_a_d : (v + 1) * l_a_d] = l_aa[:, int(lut_aa[u, v]), :, :l_a_d]
        if l_b_d > 0:
            assert l_ab is not None and l_ba is not None and l_bb is not None and lut_ab is not None and lut_ba is not None
            for u in range(m_d):
                b_full[:, u * l_a_d : (u + 1) * l_a_d, n_a:] = l_ab[:, int(lut_ab[u]), :, :l_b_d]
                b_full[:, n_a:, u * l_a_d : (u + 1) * l_a_d] = l_ba[:, int(lut_ba[u]), :, :l_a_d]
            b_full[:, n_a:, n_a:] = l_bb[:, :, :l_b_d]
        km_full = mask_a.reshape(b_d, n_a) if l_b_d == 0 else torch.cat([mask_a.reshape(b_d, n_a), mask_b], dim=1)
        scores = torch.einsum("bhqd,bhkd->bhqk", q_full, k_full) * (float(d_d) ** -0.5) + b_full.unsqueeze(0)
        scores = scores - (1.0 - km_full.float())[:, None, None, :] * ADDITIVE_MASK_VALUE
        ref_full = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(scores, dim=-1), v_full)

        max_a = _max_abs(got_a.reshape(b_d, h_d, n_a, d_d), ref_full[:, :, :n_a])
        max_b = 0.0 if l_b_d == 0 else _max_abs(got_b, ref_full[:, :, n_a:])
        assert max_a <= 1e-5 and max_b <= 1e-5, f"{tag} diffusion ref mismatch: max_a={max_a}, max_b={max_b}"
        diff_rows.append({"tag": tag, "max_abs_a": max_a, "max_abs_b": max_b})

    # 4. M = 1 CPU Entry Guard latency across N = 1024, 4096, 8192
    guard_rows = measure_m1_entry_guard_latency((1024, 4096, 8192), repeats=11)

    doc = {
        "gate": "gate105_cpu_check",
        "status": "PASS",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "cute_smem_d48_ieee_bytes": cute_quotient.estimate_quotient_l_orb_smem_bytes(48, allow_tf32=False),
        "cute_smem_d48_tf32_bytes": cute_quotient.estimate_quotient_l_orb_smem_bytes(48, allow_tf32=True),
        "rtx4090_smem_limit_bytes": constants.RTX_4090_SHARED_MEMORY,
        "case2a_fp32_grid_count": len(case2a_rows),
        "case2a_fp32_max_rel_rmse": max(r["pair_rel_rmse"] for r in case2a_rows),
        "case2a_fp32_max_abs": max(max(r["pair_max_abs"], r["single_max_abs"]) for r in case2a_rows),
        "case2a_fp32_grid": case2a_rows,
        "case2b_diagnostics": case2b_diag,
        "diffusion_2x2_ref": diff_rows,
        "m1_entry_guard_latency": guard_rows,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "gate105_cpu_check.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(json.dumps(doc, indent=2), flush=True)
    return doc


# ------------------------------------------------------------------ Gate A GPU Verification Stage (J1)


@torch.no_grad()
def run_stage_gate_a_gpu(args: argparse.Namespace) -> dict[str, Any]:
    """Run full Gate A GPU suite (A1 IEEE FP32, A2 BF16 parity, A3 Case 2b drift, A4 CuTe 2x2 parity/det/timing)."""
    from benchmarks.kernels import _gate104_offset_l_orb_cute as cute_g104

    dev = torch.device(args.device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(f"--stage gate_a_gpu requires a CUDA GPU device, got {dev}; no fallback")

    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        m_list = _split_int_list(args.m_list)
        lb_list = _split_int_list(args.lb_list)
        alpha_list = _split_float_list(args.alpha_list)
        la_fp32 = int(args.la_fp32)
        la_bf16 = int(args.la_bf16)

        torch.manual_seed(int(args.seed))
        policy_f32 = FastPolicy(backend="torch", dtype=torch.float32, band_rows=32)
        policy_bf16 = FastPolicy(backend="cute", dtype=torch.bfloat16, band_rows=32)
        c_p, c_s, heads, h_dim = 32, 32, 4, 8
        blocks_f32 = [
            _move_block_to_device(gate102._make_random_pairformer_block(c_p, c_s, heads=heads, h_dim=h_dim), dev),
            _move_block_to_device(gate102._make_random_pairformer_block(c_p, c_s, heads=heads, h_dim=h_dim), dev),
        ]

        # A1: Case 2a strict IEEE FP32 closure on GPU
        a1_rows: list[dict[str, Any]] = []
        for m in m_list:
            for l_b in lb_list:
                layout, seq_mask, pair_mask = _make_synthetic_layout_and_masks(m, la_fp32, l_b, device=dev)
                z_aa0 = torch.randn((m, la_fp32, la_fp32, c_p), device=dev, dtype=torch.float32) * 0.25
                z_ab0 = torch.randn((1, la_fp32, l_b, c_p), device=dev, dtype=torch.float32) * 0.25 if l_b > 0 else None
                z_ba0 = torch.randn((1, l_b, la_fp32, c_p), device=dev, dtype=torch.float32) * 0.25 if l_b > 0 else None
                z_bb0 = torch.randn((l_b, l_b, c_p), device=dev, dtype=torch.float32) * 0.25 if l_b > 0 else None
                s_a0 = torch.randn((la_fp32, c_s), device=dev, dtype=torch.float32) * 0.25
                s_b0 = torch.randn((l_b, c_s), device=dev, dtype=torch.float32) * 0.25 if l_b > 0 else None
                z_dense0 = expand_quotient_to_dense(QuotientPairState(z_aa0, z_ab0, z_ba0, z_bb0, layout))
                s_dense0 = expand_quotient_to_single(QuotientSingleState(s_a0, s_b0, layout))

                for cname, conv in (("af3", AF3_TRUNK_CONVENTIONS), ("boltz2", boltz2_trunk.BOLTZ2_TRUNK_CONVENTIONS)):
                    ref_p, ref_s = trunk_gpu.pairformer_stack(
                        blocks_f32, z_dense0, s_dense0, pair_mask, seq_mask, policy=policy_f32, conventions=conv,
                    )
                    st_out, ss_out = quotient_pairformer_stack_2a(
                        blocks_f32,
                        project_dense_to_quotient(z_dense0, layout),
                        project_single_to_quotient(s_dense0, layout),
                        policy=policy_f32,
                        conventions=conv,
                        bmm_dtype=torch.float32,
                    )
                    got_p = expand_quotient_to_dense(st_out)
                    assert ss_out is not None
                    got_s = expand_quotient_to_single(ss_out)
                    p_rmse = _rel_rmse(got_p, ref_p)
                    s_rmse = _rel_rmse(got_s, ref_s)
                    assert p_rmse <= 1e-5 and s_rmse <= 1e-5, f"A1 failed {cname} M={m} L_B={l_b}: p={p_rmse} s={s_rmse}"
                    a1_rows.append({
                        "conventions": cname,
                        "m": m,
                        "l_a": la_fp32,
                        "l_b": l_b,
                        "pair_rel_rmse": p_rmse,
                        "pair_max_abs": _max_abs(got_p, ref_p),
                        "single_rel_rmse": s_rmse,
                        "single_max_abs": _max_abs(got_s, ref_s),
                    })

        # A2: Case 2a BF16 Tensor-Core parity vs dense BF16 rounding floor (AF3 & Boltz-2 conventions)
        a2_rows: list[dict[str, Any]] = []
        blocks_bf16 = [
            _move_block_to_device(gate102._make_random_pairformer_block(128, 64, heads=4, h_dim=32), dev),
            _move_block_to_device(gate102._make_random_pairformer_block(128, 64, heads=4, h_dim=32), dev),
        ]
        a2_grid = (
            [(2, 0), (2, 16), (4, 64), (12, 64)]
            if bool(args.a2_quick)
            else [(m, l_b) for m in m_list for l_b in lb_list]
        )
        for m, l_b in a2_grid:
            layout, seq_mask, pair_mask = _make_synthetic_layout_and_masks(m, la_bf16, l_b, device=dev)
            z_aa0 = torch.randn((m, la_bf16, la_bf16, 128), device=dev, dtype=torch.float32) * 0.25
            z_ab0 = torch.randn((1, la_bf16, l_b, 128), device=dev, dtype=torch.float32) * 0.25 if l_b > 0 else None
            z_ba0 = torch.randn((1, l_b, la_bf16, 128), device=dev, dtype=torch.float32) * 0.25 if l_b > 0 else None
            z_bb0 = torch.randn((l_b, l_b, 128), device=dev, dtype=torch.float32) * 0.25 if l_b > 0 else None
            s_a0 = torch.randn((la_bf16, 64), device=dev, dtype=torch.float32) * 0.25
            s_b0 = torch.randn((l_b, 64), device=dev, dtype=torch.float32) * 0.25 if l_b > 0 else None
            z_dense0 = expand_quotient_to_dense(QuotientPairState(z_aa0, z_ab0, z_ba0, z_bb0, layout))
            s_dense0 = expand_quotient_to_single(QuotientSingleState(s_a0, s_b0, layout))
            del z_aa0, z_ab0, z_ba0, z_bb0, s_a0, s_b0

            for cname, conv in (("af3", AF3_TRUNK_CONVENTIONS), ("boltz2", boltz2_trunk.BOLTZ2_TRUNK_CONVENTIONS)):
                ref_f32_p, ref_f32_s = trunk_gpu.pairformer_stack(
                    blocks_bf16, z_dense0, s_dense0, pair_mask, seq_mask,
                    policy=policy_f32, conventions=conv,
                )
                ref_b16_p, ref_b16_s = trunk_gpu.pairformer_stack(
                    blocks_bf16, z_dense0.bfloat16(), s_dense0.bfloat16(), pair_mask, seq_mask,
                    policy=policy_bf16, conventions=conv,
                )
                st_b16, ss_b16 = quotient_pairformer_stack_2a(
                    blocks_bf16,
                    project_dense_to_quotient(z_dense0.bfloat16(), layout),
                    project_single_to_quotient(s_dense0.bfloat16(), layout),
                    policy=policy_bf16,
                    conventions=conv,
                    bmm_dtype=torch.bfloat16,
                )
                got_b16_p = expand_quotient_to_dense(st_b16)
                assert ss_b16 is not None
                got_b16_s = expand_quotient_to_single(ss_b16)
                floor_p = _rel_rmse(ref_b16_p, ref_f32_p)
                cand_p = _rel_rmse(got_b16_p, ref_f32_p)
                floor_s = _rel_rmse(ref_b16_s, ref_f32_s)
                cand_s = _rel_rmse(got_b16_s, ref_f32_s)
                ratio_p = cand_p / max(floor_p, 1e-9)
                ratio_s = cand_s / max(floor_s, 1e-9)
                del ref_f32_p, ref_f32_s, ref_b16_p, ref_b16_s, st_b16, ss_b16, got_b16_p, got_b16_s
                assert ratio_p <= 1.25 and ratio_s <= 1.25, (
                    f"A2 BF16 floor ratio failed {cname} M={m} L_B={l_b}: p={ratio_p} s={ratio_s}"
                )
                a2_rows.append({
                    "conventions": cname,
                    "m": m,
                    "l_a": la_bf16,
                    "l_b": l_b,
                    "dense_bf16_pair_floor_rmse": floor_p,
                    "quotient_bf16_pair_rmse": cand_p,
                    "pair_floor_ratio": ratio_p,
                    "dense_bf16_single_floor_rmse": floor_s,
                    "quotient_bf16_single_rmse": cand_s,
                    "single_floor_ratio": ratio_s,
                })
            del z_dense0, s_dense0, seq_mask, pair_mask
            torch.cuda.empty_cache()

        # A3: Case 2b drift table on GPU
        a3_diag = probe_case2b_drift(
            m_list=m_list, l_a=la_fp32, l_b_list=[x for x in lb_list if x > 0] or [16, 64],
            alpha_list=alpha_list, block_counts=(1, 4, 8), seed=int(args.seed), device=dev,
        )

        # A4: CuTe 2x2 L_orb kernel parity (FP32 & BF16 bias, IEEE & TF32, all-A-masked carry-over),
        # 10/10 bit-determinism, and L_B=0 paired timing vs Gate 104 with two-order warm-up & GPU telemetry.
        a4_parity: list[dict[str, Any]] = []
        a4_cases: tuple[tuple[str, int, int, int, int, int, str, torch.dtype, bool, str], ...] = (
            ("case2a_B1_M4_LB19_add_f32_ieee", 1, 4, 73, 19, 1, "additive", torch.float32, False, "normal"),
            ("case2a_B5_M4_LB67_add_f32_ieee", 5, 4, 73, 67, 1, "additive", torch.float32, False, "normal"),
            ("case2b_B5_M4_LB67_where_f32_ieee", 5, 4, 73, 67, 4, "where", torch.float32, False, "normal"),
            ("pure_am_B5_M6_LB0_add_f32_ieee", 5, 6, 73, 0, 0, "additive", torch.float32, False, "normal"),
            ("case2a_B5_M4_LB67_add_bf16_ieee", 5, 4, 73, 67, 1, "additive", torch.bfloat16, False, "normal"),
            ("case2a_B5_M4_LB67_add_f32_tf32", 5, 4, 73, 67, 1, "additive", torch.float32, True, "normal"),
            ("case2b_B5_M4_LB67_where_bf16_tf32", 5, 4, 73, 67, 4, "where", torch.bfloat16, True, "normal"),
            ("pure_am_B5_M6_LB0_add_bf16_tf32", 5, 6, 73, 0, 0, "additive", torch.bfloat16, True, "normal"),
            ("case2a_allA_masked_add_f32_ieee", 2, 4, 73, 19, 1, "additive", torch.float32, False, "all_a_masked"),
            ("case2a_allA_masked_where_f32_ieee", 2, 4, 73, 19, 1, "where", torch.float32, False, "all_a_masked"),
        )
        for tag, b_k, m_k, la_k, lb_k, k_ab, mask_mode, bias_dt, use_tf32, mask_pattern in a4_cases:
            h_k, d_k = 16, 48
            q_a = torch.randn((b_k, h_k, m_k, la_k, d_k), device=dev, dtype=torch.float32) * 0.3
            k_a = torch.randn((b_k, h_k, m_k, la_k, d_k), device=dev, dtype=torch.float32) * 0.3
            v_a = torch.randn((b_k, h_k, m_k, la_k, d_k), device=dev, dtype=torch.float32) * 0.3
            u_g = torch.arange(m_k, device=dev, dtype=torch.int32)[:, None]
            v_g = torch.arange(m_k, device=dev, dtype=torch.int32)[None, :]
            lut_aa = ((v_g - u_g) % m_k).to(torch.int32)
            l_aa = _pad_last_dim_stride(
                (torch.randn((h_k, m_k, la_k, la_k), device=dev, dtype=torch.float32) * 0.4).to(bias_dt), align=8,
            )
            if mask_pattern == "all_a_masked":
                mask_a = torch.zeros((b_k, m_k, la_k), device=dev, dtype=torch.uint8)
            else:
                mask_a = torch.ones((b_k, m_k, la_k), device=dev, dtype=torch.uint8)
                mask_a[:, -1, -3:] = 0

            if lb_k > 0:
                q_b = torch.randn((b_k, h_k, lb_k, d_k), device=dev, dtype=torch.float32) * 0.3
                k_b = torch.randn((b_k, h_k, lb_k, d_k), device=dev, dtype=torch.float32) * 0.3
                v_b = torch.randn((b_k, h_k, lb_k, d_k), device=dev, dtype=torch.float32) * 0.3
                l_ab = _pad_last_dim_stride(
                    (torch.randn((h_k, k_ab, la_k, lb_k), device=dev, dtype=torch.float32) * 0.4).to(bias_dt), align=8,
                )
                l_ba = _pad_last_dim_stride(
                    (torch.randn((h_k, k_ab, lb_k, la_k), device=dev, dtype=torch.float32) * 0.4).to(bias_dt), align=8,
                )
                l_bb = _pad_last_dim_stride(
                    (torch.randn((h_k, lb_k, lb_k), device=dev, dtype=torch.float32) * 0.4).to(bias_dt), align=8,
                )
                lut_ab = (
                    torch.zeros((m_k,), device=dev, dtype=torch.int32)
                    if k_ab == 1
                    else torch.arange(m_k, device=dev, dtype=torch.int32)
                )
                lut_ba = lut_ab.clone()
                mask_b = torch.ones((b_k, lb_k), device=dev, dtype=torch.uint8)
                if mask_pattern != "all_a_masked":
                    mask_b[:, -2:] = 0
            else:
                q_b = k_b = v_b = l_ab = l_ba = l_bb = lut_ab = lut_ba = mask_b = None

            # 10/10 GPU bit-determinism check BEFORE error or timing read
            first_a, first_b = quotient_diffusion_bias_attn(
                q_a, k_a, v_a, l_aa, lut_aa,
                q_b=q_b, k_b=k_b, v_b=v_b, l_ab=l_ab, l_ba=l_ba, l_bb=l_bb,
                lut_ab=lut_ab, lut_ba=lut_ba, mask_a=mask_a, mask_b=mask_b,
                mask_mode=mask_mode, allow_tf32=use_tf32, backend="cute",
            )
            assert bool(torch.isfinite(first_a).all()), f"A4 non-finite out_a on {tag}"
            if first_b is not None:
                assert bool(torch.isfinite(first_b).all()), f"A4 non-finite out_b on {tag}"
            det_ok = True
            for _ in range(9):
                ca, cb = quotient_diffusion_bias_attn(
                    q_a, k_a, v_a, l_aa, lut_aa,
                    q_b=q_b, k_b=k_b, v_b=v_b, l_ab=l_ab, l_ba=l_ba, l_bb=l_bb,
                    lut_ab=lut_ab, lut_ba=lut_ba, mask_a=mask_a, mask_b=mask_b,
                    mask_mode=mask_mode, allow_tf32=use_tf32, backend="cute",
                )
                if not torch.equal(ca, first_a) or (cb is not None and first_b is not None and not torch.equal(cb, first_b)):
                    det_ok = False
                    break
            assert det_ok, f"A4 10/10 bit-determinism failed on {tag}"

            ref_a, ref_b = quotient_diffusion_bias_attn_ref(
                q_a, k_a, v_a, l_aa, lut_aa,
                q_b=q_b, k_b=k_b, v_b=v_b, l_ab=l_ab, l_ba=l_ba, l_bb=l_bb,
                lut_ab=lut_ab, lut_ba=lut_ba, mask_a=mask_a, mask_b=mask_b,
                mask_mode=mask_mode,
            )
            rmse_a = _rel_rmse(first_a, ref_a)
            max_a = _max_abs(first_a, ref_a)
            rmse_b = 0.0 if ref_b is None or first_b is None else _rel_rmse(first_b, ref_b)
            max_b = 0.0 if ref_b is None or first_b is None else _max_abs(first_b, ref_b)
            tol_rmse = 2e-3 if use_tf32 else 1e-5
            assert rmse_a <= tol_rmse and rmse_b <= tol_rmse, (
                f"A4 CuTe parity failed on {tag} (tol={tol_rmse}): rmse_a={rmse_a}, rmse_b={rmse_b}"
            )
            a4_parity.append({
                "tag": tag,
                "bias_dtype": str(bias_dt).replace("torch.", ""),
                "allow_tf32": bool(use_tf32),
                "mask_mode": mask_mode,
                "mask_pattern": mask_pattern,
                "tol_rmse": tol_rmse,
                "bit_deterministic_10_of_10": det_ok,
                "rel_rmse_a": rmse_a,
                "max_abs_a": max_a,
                "rel_rmse_b": rmse_b,
                "max_abs_b": max_b,
            })

        # A4 L_B=0 paired timing vs Gate 104 _OffsetLOrbFlashFwd32Kernel
        # (two-order interleaved warm-up + interleaved timed repeats + SM clock/power telemetry)
        b_t, h_t, m_t, la_t, d_t = 5, 16, 4, 256, 48
        qt = torch.randn((b_t, h_t, m_t, la_t, d_t), device=dev, dtype=torch.float32) * 0.3
        kt = torch.randn((b_t, h_t, m_t, la_t, d_t), device=dev, dtype=torch.float32) * 0.3
        vt = torch.randn((b_t, h_t, m_t, la_t, d_t), device=dev, dtype=torch.float32) * 0.3
        lt = _pad_last_dim_stride(torch.randn((h_t, m_t, la_t, la_t), device=dev, dtype=torch.float32) * 0.4, align=8)
        u_t = torch.arange(m_t, device=dev, dtype=torch.int32)[:, None]
        v_t = torch.arange(m_t, device=dev, dtype=torch.int32)[None, :]
        lut_t = ((v_t - u_t) % m_t).to(torch.int32)
        mt = torch.ones((b_t, m_t, la_t), device=dev, dtype=torch.uint8)
        scale_t = float(d_t) ** -0.5

        def _call_g104() -> torch.Tensor:
            return cute_g104.launch(qt, kt, vt, lt, lut_t, mt, scale_t, True, ADDITIVE_MASK_VALUE, allow_tf32=False)

        def _call_g105() -> torch.Tensor:
            oa, _ = cute_quotient.launch(
                qt, kt, vt, lt, lut_t, mask_a=mt, scale=scale_t,
                additive=True, mask_value=ADDITIVE_MASK_VALUE, allow_tf32=False,
            )
            return oa

        # Two-order interleaved warm-up (A->B and B->A) before timed repeats.
        warmup_rounds = 4
        for w_rnd in range(warmup_rounds):
            for name in (("g104", "g105") if (w_rnd % 2 == 0) else ("g105", "g104")):
                if name == "g104":
                    _call_g104()
                else:
                    _call_g105()
        torch.cuda.synchronize(dev)

        telemetry_before = _query_gpu_telemetry()
        t_g104: list[float] = []
        t_g105: list[float] = []
        t_g104_fwd: list[float] = []
        t_g104_rev: list[float] = []
        t_g105_fwd: list[float] = []
        t_g105_rev: list[float] = []
        reps = int(args.kernel_repeats)
        for rnd in range(reps):
            is_fwd = (rnd % 2 == 0)
            order = ("g104", "g105") if is_fwd else ("g105", "g104")
            for name in order:
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                if name == "g104":
                    _call_g104()
                else:
                    _call_g105()
                ev1.record()
                torch.cuda.synchronize(dev)
                ms = float(ev0.elapsed_time(ev1))
                if name == "g104":
                    t_g104.append(ms)
                    (t_g104_fwd if is_fwd else t_g104_rev).append(ms)
                else:
                    t_g105.append(ms)
                    (t_g105_fwd if is_fwd else t_g105_rev).append(ms)
        telemetry_after = _query_gpu_telemetry()

        med_104 = statistics.median(t_g104)
        med_105 = statistics.median(t_g105)
        lb0_timing = {
            "shape": {"B": b_t, "H": h_t, "M": m_t, "L_A": la_t, "L_B": 0, "D": d_t},
            "warmup_rounds_interleaved": warmup_rounds,
            "repeats": reps,
            "gate104_median_ms": med_104,
            "gate104_spread_ms": [min(t_g104), max(t_g104)],
            "gate104_fwd_order_median_ms": statistics.median(t_g104_fwd) if t_g104_fwd else med_104,
            "gate104_rev_order_median_ms": statistics.median(t_g104_rev) if t_g104_rev else med_104,
            "gate105_median_ms": med_105,
            "gate105_spread_ms": [min(t_g105), max(t_g105)],
            "gate105_fwd_order_median_ms": statistics.median(t_g105_fwd) if t_g105_fwd else med_105,
            "gate105_rev_order_median_ms": statistics.median(t_g105_rev) if t_g105_rev else med_105,
            "speed_ratio_g104_over_g105": med_104 / max(med_105, 1e-9),
            "delta_pct": 100.0 * (med_105 - med_104) / max(med_104, 1e-9),
            "gpu_telemetry_before": telemetry_before,
            "gpu_telemetry_after": telemetry_after,
        }

        doc = {
            "gate": "gate105_gate_a_gpu",
            "status": "PASS",
            "commit": _git_head(),
            "hostname": socket.gethostname(),
            "gpu_name": torch.cuda.get_device_name(dev),
            "allocator": allocator_in_effect(),
            "a1_case2a_fp32": a1_rows,
            "a2_case2a_bf16": a2_rows,
            "a3_case2b_drift": a3_diag,
            "a4_cute_2x2_parity": a4_parity,
            "a4_cute_lb0_paired_timing": lb0_timing,
        }
        if args.out is not None:
            out_dir = Path(args.out)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "gate105_gate_a_synth.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
        print(json.dumps(doc, indent=2), flush=True)
        return doc
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn


# ------------------------------------------------------------------ CLI


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate 105: Unified Quotient-Block Partial Symmetry Runtime (Gate A)")
    p.add_argument("--stage", choices=VALID_STAGES, required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=105)
    p.add_argument("--m-list", default="2,4,6,12")
    p.add_argument("--lb-list", default="0,16,64,256")
    p.add_argument("--alpha-list", default="0.1,0.5,1.0")
    p.add_argument("--la-fp32", type=int, default=64)
    p.add_argument("--la-bf16", type=int, default=256)
    p.add_argument("--a2-quick", action="store_true", help="Run reduced 4-shape A2 BF16 subset instead of full M x L_B grid")
    p.add_argument("--kernel-repeats", type=int, default=30)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stage == "check":
        run_stage_check(args.out)
        return 0
    if args.stage == "gate_a_gpu":
        run_stage_gate_a_gpu(args)
        return 0
    raise ValueError(f"unsupported stage {args.stage!r}")


if __name__ == "__main__":
    raise SystemExit(main())
