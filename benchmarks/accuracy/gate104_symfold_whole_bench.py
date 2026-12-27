"""Gate 104: Whole-Pipeline Symmetry-Factored Co-Folding Benchmark (Stage 0 + Stage 1B).

Standalone benchmark and profiler strictly outside ``src/`` implementing:

  - **Stage 0 (``--stage profile_s0``):**
      1. Zero-cost stoichiometry (``M_gcd = gcd_e(m_e)``), copy-length, atom-window, template,
         MSA, and covalent-bond symmetry scan across prepared cases (gracefully recording missing
         cases without crashing).
      2. 1-pass GPU sub-phase profiler on ``af3`` and ``boltz2`` via lightweight non-invasive
         ``_patched_attrs`` wrappers timing exact sub-phases (``embed``, ``templates``,
         ``msa_stack``, ``pairformer``, ``diff_static``, ``diff_token_attn``, ``diff_atom_enc_dec``,
         ``heads``) and writing ``gate104_stage0_profile.json`` and ``gate104_stage0_profile.md``.

  - **Stage 1B (Factored Diffusion Conditioning + Offset-Indexed ``L_orb`` FlashAttention):**
      Reuses Gate 103's fast BF16 Tensor-Core Orbit Pairformer cleanly and factors diffusion
      conditioning onto ``K_orb`` orbit slices (``Z_orb -> pair_cond_orb -> atom_z_orb -> L_orb``)
      while keeping 3D coordinates full-``N`` during reverse diffusion and keeping the confidence
      head dense by default:
      * General ``OrbitLayout`` supporting ``M_gcd = gcd_e(m_e)``, ``ORBIT_LUT [M, M]``
        (``K_orb = M`` for cyclic ``M >= 3`` or cyclic ``M = 2``; ``K_orb = 3`` with
        ``LUT = [[0, 1], [2, 0]]`` for 100% unmodified ``M = 2`` ``rel_sym``; ``K_orb = 4`` for
        ``D_2``), canonical ``(u, i)`` permutation, and trailing padded tokens ``N_pad > M * L``.
      * AF3 Stage 1 hooks (zero edits to ``src/``): factored ``diffusion_static`` building
        ``pair_cond_orb [K_orb, L, L, C]``, direct ``atom_z_orb`` gather for ``atom_encoder_static``,
        and ``L_orb [24, 16, K_orb, L, L_stride]`` (default ``FP32`` via ``--af3-l-orb-dtype``),
        wired into ``diffusion_transformer`` via ``offset_l_orb_flash_attention``.
      * Boltz-2 Stage 1 hooks (zero edits to ``src/``): factored ``diffusion_conditioning`` building
        ``pair_cond_orb [K_orb, L, L, C]``, direct ``atom_z_orb`` gather for ``atom_encoder``, and
        exact ``FP32`` ``L_orb [24, 16, K_orb, L, L_stride]`` (default ``FP32`` via
        ``--boltz2-l-orb-dtype``), dropping dense ``pair_norm`` (``32.50 GiB`` on ``8k_8vb4``) and
        replacing dense ``attention_pair_bias`` ``einsum``/``softmax`` with
        ``offset_l_orb_flash_attention`` — unlocking ``boltz2/8k_8vb4`` ``samples=5`` on 80 GB H100.

  - **Stages:** ``check``, ``profile_s0``, ``bench_l4``, ``worker_l4``, ``score_l3``,
    ``bench_and_score`` (default ``--score-workers 1`` to avoid ``/dev/shm`` multiprocessing faults).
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
import contextlib  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from collections.abc import Callable, Mapping, Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as gate70  # noqa: E402
from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79  # noqa: E402
from benchmarks.accuracy import gate80_2d_outlier_anatomy as gate80  # noqa: E402
from benchmarks.accuracy import gate83_8b_read_compute_isolation as gate83  # noqa: E402
from benchmarks.accuracy import gate97_compute_on_split_probe as gate97  # noqa: E402
from benchmarks.accuracy import gate101_lowrank_and_symmetry_probe as gate101  # noqa: E402
from benchmarks.accuracy import gate102_symmetry_factored_l3_gate as gate102  # noqa: E402
from benchmarks.accuracy import gate103_symfold_e2e_bench as gate103  # noqa: E402
from benchmarks.accuracy._gate108_host_l_orb import (  # noqa: E402
    DEFAULT_L_ORB_OFFLOAD,
    DEFAULT_L_ORB_OFFLOAD_MAX_GIB,
    DEFAULT_L_ORB_PREFETCH_DEPTH,
    VALID_L_ORB_OFFLOAD_MODES,
    HostOrbitLogits,
    build_host_orbit_logits,
    should_offload_l_orb,
    summarize_l_orb_offload_events,
    validate_l_orb_offload_policy,
)
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import _patched_attrs  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.kernels.gate104_offset_l_orb_trial import (  # noqa: E402
    offset_l_orb_flash_attention,
)
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels.constants import ADDITIVE_MASK_VALUE  # noqa: E402
from src.kernels.primitives import linear  # noqa: E402
from src.models.af3 import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.af3 import atom_attention as af3_atom_attn  # noqa: E402
from src.models.af3 import blocks as af3_blocks  # noqa: E402
from src.models.af3 import diffusion as af3_dm  # noqa: E402
from src.models.af3 import evoformer as af3_evo  # noqa: E402
from src.models.af3 import features as af3_features  # noqa: E402
from src.models.af3 import heads as af3_heads  # noqa: E402
from src.models.af3 import model as af3_model_mod  # noqa: E402
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.weights import OfficialParams  # noqa: E402
from src.models.af3.weights import ParamScope as AF3ParamScope  # noqa: E402
from src.models.boltz2 import atom_attention as boltz2_atom_attn  # noqa: E402
from src.models.boltz2 import bind as boltz2_bind  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import embedders as boltz2_embedders  # noqa: E402
from src.models.boltz2 import heads as boltz2_heads  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.models.boltz2 import trunk as boltz2_trunk  # noqa: E402
from src.models.boltz2.compact import (  # noqa: E402
    atom_to_token_indices,
    gather_tokens_to_atoms,
)
from src.models.boltz2.config import Boltz2Config  # noqa: E402
from src.models.boltz2.weights import Boltz2Params  # noqa: E402
from src.ops import attention as attention_ops  # noqa: E402
from src.runtime.constants import DEFAULT_PREFETCH_DEPTH  # noqa: E402
from src.runtime.host_grid import HostGrid, HostSlabs, band_bounds, read_bands  # noqa: E402
from src.runtime.offload_events import Recorder as OffloadEventRecorder  # noqa: E402
from src.runtime.offload_events import set_recorder as set_offload_recorder  # noqa: E402
from src.runtime.pair_stream import PairStream  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.runtime.resfold import BandStream  # noqa: E402
from src.runtime.residual_pair_stream import ResidualPairStream  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402
from src.stacks import host as trunk_host  # noqa: E402
from tools.official_baseline._common import timing_summary  # noqa: E402

# ------------------------------------------------------------------ Constants

VALID_STAGES: tuple[str, ...] = (
    "check",
    "profile_s0",
    "bench_l4",
    "worker_l4",
    "score_l3",
    "bench_and_score",
)
BASELINE_ARMS: tuple[str, ...] = ("ctrl_bf16", "ctrl_bf16_offload")
GATE103_ARMS: tuple[str, ...] = ("pillar2_orbit_bf16", "pillar2_orbit_bf16_cyclic")
STAGE1_ARMS: tuple[str, ...] = ("stage1_symdiff", "stage1_symdiff_cyclic")
VALID_ARMS: tuple[str, ...] = (*BASELINE_ARMS, *GATE103_ARMS, *STAGE1_ARMS)
DEFAULT_ARMS: tuple[str, ...] = ("ctrl_bf16", "stage1_symdiff")
CYCLIC_ARMS: frozenset[str] = frozenset({"pillar2_orbit_bf16_cyclic", "stage1_symdiff_cyclic"})
ORBIT_TRUNK_ARMS: frozenset[str] = frozenset({*GATE103_ARMS, *STAGE1_ARMS})
STAGE1_DIFF_ARMS: frozenset[str] = frozenset(STAGE1_ARMS)
DEFAULT_STAGE0_SCAN_CASES: tuple[str, ...] = (
    "4k_10fd",
    "8k_8vb4",
    "12k_9r9h",
    "16k_8wht",
    "n1596_8uxt",
    "n2624_9h1g",
    "n4592_8fef",
)
MAIN_TRUNK_MIN_BLOCKS: int = gate79.MAIN_TRUNK_MIN_BLOCKS
DEFAULT_CTRL_FOLDS_DIR = gate102.DEFAULT_CTRL_FOLDS_DIR
DEFAULT_USALIGN_BIN = gate102.DEFAULT_USALIGN_BIN
DEFAULT_MONLIB_DIR = gate102.DEFAULT_MONLIB_DIR
GIB: float = float(2**30)
ATOM_GATHER_SUBSET_CHUNK: int = 512
L_ORB_STRIDE_ALIGN: int = 8


def _split_items(text: str) -> list[str]:
    return [tok for tok in re.split(r"[,+\s]+", str(text).strip()) if tok]


def _parse_l_orb_dtype(name: str) -> torch.dtype:
    key = str(name).strip().lower()
    if key in ("bf16", "bfloat16"):
        return torch.bfloat16
    if key in ("fp32", "float32"):
        return torch.float32
    raise ValueError(f"unsupported L_orb dtype {name!r}; expected 'bf16' or 'fp32'")


def _dtype_label(dt: torch.dtype | None) -> str | None:
    if dt is None:
        return None
    return str(dt).removeprefix("torch.")


def _aligned_stride(n: int, align: int = L_ORB_STRIDE_ALIGN) -> int:
    if align <= 1:
        return int(n)
    rem = int(n) % int(align)
    return int(n) if rem == 0 else int(n) + (int(align) - rem)


# ------------------------------------------------------------------ General OrbitLayout & GCD Detector


@dataclass(frozen=True)
class OrbitLayout:
    """General finite-group orbit layout supporting ``M_gcd = gcd_e(m_e)``, ``C_M``, Toeplitz exact, ``M=2`` exact, and ``D_2``."""

    group_type: str  # "cyclic" | "toeplitz_exact" | "m2_exact" | "d2"
    m: int
    k_orb: int
    unit_len: int
    n_pad: int
    unit_idx: torch.Tensor  # [M, L] long on device (global indices in 0..N_pad-1)
    orbit_lut: torch.Tensor  # [M, M] int32 on device (values in 0..K_orb-1)
    rep_pairs: tuple[tuple[int, int], ...]  # K_orb representative (u, v) pairs with LUT[u, v] == k
    tok_to_copy: torch.Tensor  # [N_pad] long on device (-1 for padded tokens)
    tok_to_local: torch.Tensor  # [N_pad] long on device (0 for padded tokens)
    tok_valid: torch.Tensor  # [N_pad] bool on device
    entity_copy_counts: dict[int, int]
    entity_copies_per_unit: dict[int, int]
    entity_lengths: dict[int, int]
    m_gcd: int

    def as_cyclic_layout(self) -> gate102.CyclicUnitLayout:
        """Convert to Gate 102/103 ``CyclicUnitLayout`` for reusing Gate 103's Orbit Pairformer."""
        return gate102.CyclicUnitLayout(
            m=self.m,
            unit_len=self.unit_len,
            unit_idx=self.unit_idx,
            entity_copy_counts=self.entity_copy_counts,
            entity_lengths=self.entity_lengths,
        )


def detect_stoichiometry_gcd(
    asym_id: torch.Tensor,
    entity_id: torch.Tensor,
    sym_id: torch.Tensor,
) -> dict[str, Any]:
    """Compute exact global copy multiplicity ``M_gcd = gcd_e(m_e)`` and per-entity length uniformity."""
    chains = gate101.extract_entity_chains(asym_id, entity_id, sym_id)
    if not chains:
        return {
            "m_gcd": 0,
            "uniform_lengths": False,
            "entity_copy_counts": {},
            "entity_copies_per_unit": {},
            "entity_lengths": {},
            "num_chains": 0,
            "valid_tokens": 0,
            "eligible_m_ge_2": False,
        }
    by_entity: dict[int, list[dict[str, Any]]] = {}
    for ch in chains:
        by_entity.setdefault(int(ch["entity_id"]), []).append(ch)
    counts = {eid: len(chs) for eid, chs in sorted(by_entity.items())}
    m_gcd = math.gcd(*counts.values())
    ent_lens: dict[int, int] = {}
    uniform = True
    for eid, chs in sorted(by_entity.items()):
        lens = {int(c["length"]) for c in chs}
        if len(lens) != 1:
            uniform = False
        ent_lens[eid] = int(chs[0]["length"])
    copies_per_unit = {eid: int(cnt // m_gcd) for eid, cnt in counts.items()} if m_gcd >= 1 else {}
    return {
        "m_gcd": int(m_gcd),
        "uniform_lengths": bool(uniform),
        "entity_copy_counts": counts,
        "entity_copies_per_unit": copies_per_unit,
        "entity_lengths": ent_lens,
        "num_chains": len(chains),
        "valid_tokens": int(sum(int(c["length"]) for c in chains)),
        "eligible_m_ge_2": bool(m_gcd >= 2 and uniform),
    }


def build_orbit_layout(
    asym_id: torch.Tensor,  # [N_val]
    entity_id: torch.Tensor,  # [N_val]
    sym_id: torch.Tensor,  # [N_val]
    valid_idx: torch.Tensor,  # [N_val] global indices in 0..N_pad-1
    n_pad: int,
    *,
    device: torch.device,
    group_type: str | None = None,
    use_cyclic_m2: bool = False,
    use_cyclic_relsym: bool | None = None,
) -> OrbitLayout | None:
    """Build general ``OrbitLayout`` for ``M_gcd = gcd_e(m_e) >= 2`` or return ``None`` (``C_1`` fallback).

    When ``group_type`` is ``None``:
      - ``use_cyclic_relsym=True`` selects cyclic ``K_orb = M`` with ``LUT[u, v] = (v - u) % M``;
      - ``use_cyclic_relsym=False`` (default) selects exact unwrapped Toeplitz ``K_orb = 2*M - 1``
        with ``LUT[u, v] = (v - u) + (M - 1)`` (unifying ``M = 2`` ``K_orb = 3`` and general exact
        unwrapped ``M >= 3`` with zero ``rel_sym`` approximation).
    """
    chains = gate101.extract_entity_chains(asym_id, entity_id, sym_id)
    if not chains:
        return None
    by_entity: dict[int, list[dict[str, Any]]] = {}
    for ch in chains:
        by_entity.setdefault(int(ch["entity_id"]), []).append(ch)
    counts = {eid: len(chs) for eid, chs in sorted(by_entity.items())}
    m_gcd = math.gcd(*counts.values())
    if m_gcd < 2:
        return None

    ent_lens: dict[int, int] = {}
    sorted_by_ent: dict[int, list[dict[str, Any]]] = {}
    for eid in sorted(by_entity.keys()):
        chs = sorted(by_entity[eid], key=lambda c: (c["sym_id"], c["asym_id"]))
        lens = {int(c["length"]) for c in chs}
        if len(lens) != 1:
            return None
        ent_lens[eid] = int(chs[0]["length"])
        sorted_by_ent[eid] = chs

    copies_per_unit = {eid: int(cnt // m_gcd) for eid, cnt in counts.items()}
    v_cpu = valid_idx.detach().cpu().long()
    unit_rows: list[torch.Tensor] = []
    for u in range(m_gcd):
        parts: list[torch.Tensor] = []
        for eid in sorted(sorted_by_ent.keys()):
            k_e = copies_per_unit[eid]
            chs = sorted_by_ent[eid]
            for r in range(k_e):
                parts.append(v_cpu[chs[u * k_e + r]["indices"]])
        unit_rows.append(torch.cat(parts, dim=0))
    unit_idx_cpu = torch.stack(unit_rows, dim=0)  # [M, L]
    if int(unit_idx_cpu.numel()) != int(v_cpu.numel()):
        return None
    if not torch.equal(torch.sort(unit_idx_cpu.reshape(-1)).values, torch.sort(v_cpu).values):
        return None

    eff_group = group_type
    if eff_group is None:
        cyclic_flag = use_cyclic_m2 if use_cyclic_relsym is None else bool(use_cyclic_relsym)
        eff_group = "cyclic" if cyclic_flag else "toeplitz_exact"
    if eff_group == "toeplitz_exact":
        # Exact unwrapped signed-offset Toeplitz LUT: d = v - u in [-(M-1), +(M-1)] -> k = d + (M - 1) in [0, 2M - 2].
        # For M = 2 this yields K_orb = 3 (unifying m2_exact and general exact unwrapped M >= 3).
        k_orb = 2 * m_gcd - 1
        u_grid = torch.arange(m_gcd, dtype=torch.int32)[:, None]
        v_grid = torch.arange(m_gcd, dtype=torch.int32)[None, :]
        lut_cpu = ((v_grid - u_grid) + (m_gcd - 1)).to(torch.int32)
        rep_pairs = tuple(
            (0, k - (m_gcd - 1)) if k >= (m_gcd - 1) else ((m_gcd - 1) - k, 0)
            for k in range(k_orb)
        )
    elif eff_group == "m2_exact":
        if m_gcd != 2:
            raise ValueError(f"group_type='m2_exact' requires m_gcd==2, got {m_gcd}")
        k_orb = 3
        lut_cpu = torch.tensor([[0, 1], [2, 0]], dtype=torch.int32)
        rep_pairs = ((0, 0), (0, 1), (1, 0))
    elif eff_group == "d2":
        if m_gcd != 4:
            raise ValueError(f"group_type='d2' requires m_gcd==4, got {m_gcd}")
        k_orb = 4
        u_grid = torch.arange(4, dtype=torch.int32)[:, None]
        v_grid = torch.arange(4, dtype=torch.int32)[None, :]
        lut_cpu = torch.bitwise_xor(u_grid, v_grid).to(torch.int32)
        rep_pairs = ((0, 0), (0, 1), (0, 2), (0, 3))
    elif eff_group == "cyclic":
        k_orb = m_gcd
        u_grid = torch.arange(m_gcd, dtype=torch.int32)[:, None]
        v_grid = torch.arange(m_gcd, dtype=torch.int32)[None, :]
        lut_cpu = ((v_grid - u_grid) % m_gcd).to(torch.int32)
        rep_pairs = tuple((0, k) for k in range(m_gcd))
    else:
        raise ValueError(
            f"unsupported group_type {eff_group!r}; expected 'cyclic', 'toeplitz_exact', 'm2_exact', or 'd2'"
        )

    unit_len = int(unit_idx_cpu.shape[1])
    tok_to_copy_cpu = torch.full((int(n_pad),), -1, dtype=torch.long)
    tok_to_local_cpu = torch.zeros((int(n_pad),), dtype=torch.long)
    local_arange = torch.arange(unit_len, dtype=torch.long)
    for u in range(m_gcd):
        tok_to_copy_cpu[unit_idx_cpu[u]] = u
        tok_to_local_cpu[unit_idx_cpu[u]] = local_arange

    return OrbitLayout(
        group_type=eff_group,
        m=int(m_gcd),
        k_orb=int(k_orb),
        unit_len=unit_len,
        n_pad=int(n_pad),
        unit_idx=unit_idx_cpu.to(device=device, dtype=torch.long).contiguous(),
        orbit_lut=lut_cpu.to(device=device, dtype=torch.int32).contiguous(),
        rep_pairs=rep_pairs,
        tok_to_copy=tok_to_copy_cpu.to(device=device, dtype=torch.long).contiguous(),
        tok_to_local=tok_to_local_cpu.to(device=device, dtype=torch.long).contiguous(),
        tok_valid=(tok_to_copy_cpu >= 0).to(device=device, dtype=torch.bool).contiguous(),
        entity_copy_counts=counts,
        entity_copies_per_unit=copies_per_unit,
        entity_lengths=ent_lens,
        m_gcd=int(m_gcd),
    )


def build_orbit_layout_from_batch(
    model_name: str,
    batch: Mapping[str, torch.Tensor],
    *,
    device: torch.device,
    group_type: str | None = None,
    use_cyclic_m2: bool = False,
    use_cyclic_relsym: bool | None = None,
) -> OrbitLayout | None:
    """Extract valid token metadata from an AF3 or Boltz-2 batch and build its ``OrbitLayout``."""
    if model_name == "af3":
        seq_mask = batch["seq_mask"].to(torch.bool)
        n_pad = int(seq_mask.shape[0])
        valid_idx = torch.nonzero(seq_mask, as_tuple=False).squeeze(-1).to(device)
        asym_raw = batch["asym_id"][valid_idx]
        entity_raw = batch["entity_id"][valid_idx]
        sym_raw = batch["sym_id"][valid_idx]
    elif model_name == "boltz2":
        tok_mask = batch["token_pad_mask"][0].to(torch.bool)
        n_pad = int(tok_mask.shape[0])
        valid_idx = torch.nonzero(tok_mask, as_tuple=False).squeeze(-1).to(device)
        asym_raw = batch["asym_id"][0][valid_idx]
        entity_raw = batch["entity_id"][0][valid_idx]
        sym_raw = batch["sym_id"][0][valid_idx]
    else:
        raise ValueError(f"unsupported model {model_name!r}; expected 'af3' or 'boltz2'")
    return build_orbit_layout(
        asym_raw,
        entity_raw,
        sym_raw,
        valid_idx,
        n_pad,
        device=device,
        group_type=group_type,
        use_cyclic_m2=use_cyclic_m2,
        use_cyclic_relsym=use_cyclic_relsym,
    )


@torch.no_grad()
def project_pair_to_orbit_layout(
    pair: Any,
    layout: OrbitLayout,
    device: torch.device,
    *,
    dtype: torch.dtype = torch.float32,
    band_rows: int = 64,
    prefetch_depth: int = DEFAULT_PREFETCH_DEPTH,
) -> torch.Tensor:
    """Project dense ``Tensor`` (3D/4D), ``HostGrid``, or ``BandStream`` onto ``Z_orb [K_orb, L, L, C]``."""
    m, k_orb, unit_len = layout.m, layout.k_orb, layout.unit_len
    lut_cpu = layout.orbit_lut.detach().cpu().long()
    u_dev = layout.unit_idx.to(device=device)
    slice_counts = [0] * k_orb
    for u in range(m):
        for v in range(m):
            slice_counts[int(lut_cpu[u, v].item())] += 1

    if isinstance(pair, torch.Tensor):
        p3 = pair[0] if pair.ndim == 4 else pair
        c = int(p3.shape[-1])
        z_orb = torch.zeros((k_orb, unit_len, unit_len, c), device=device, dtype=torch.float32)
        for u in range(m):
            rows_u = p3.index_select(0, u_dev[u].to(device=p3.device)).to(device=device, dtype=torch.float32)
            for v in range(m):
                k = int(lut_cpu[u, v].item())
                z_orb[k].add_(rows_u.index_select(1, u_dev[v]))
            del rows_u
        for k in range(k_orb):
            if slice_counts[k] > 1:
                z_orb[k].div_(float(slice_counts[k]))
        return z_orb.to(dtype=dtype).contiguous()

    # HostGrid or BandStream (PairStream / ResidualPairStream)
    c = int(pair.channels)
    n_tot = int(pair.n)
    u_cpu = layout.unit_idx.detach().cpu()
    row_to_u = torch.full((n_tot,), -1, dtype=torch.long)
    row_to_i = torch.full((n_tot,), -1, dtype=torch.long)
    for u in range(m):
        row_to_u[u_cpu[u]] = u
        row_to_i[u_cpu[u]] = torch.arange(unit_len, dtype=torch.long)

    z_orb = torch.zeros((k_orb, unit_len, unit_len, c), device=device, dtype=torch.float32)
    if isinstance(pair, ResidualPairStream):
        band_iter = pair.read(exact=True)
    elif isinstance(pair, BandStream):
        band_iter = pair.read()
    elif isinstance(pair, HostGrid):
        band_iter = read_bands(pair, "rows", max(1, int(band_rows)), device, prefetch_depth=prefetch_depth)
    else:
        raise TypeError(f"unsupported pair container {type(pair).__name__}")

    for start, stop, band in band_iter:
        ru = row_to_u[start:stop]
        ri = row_to_i[start:stop]
        for u in range(m):
            sel = torch.nonzero(ru == u, as_tuple=False).squeeze(-1)
            if sel.numel() == 0:
                continue
            li = ri[sel].to(device=device)
            b_sub = band.index_select(0, sel.to(device=band.device)).to(device=device, dtype=torch.float32)
            for v in range(m):
                k = int(lut_cpu[u, v].item())
                z_orb[k].index_add_(0, li, b_sub.index_select(1, u_dev[v]))
            del b_sub
        del band

    for k in range(k_orb):
        if slice_counts[k] > 1:
            z_orb[k].div_(float(slice_counts[k]))
    return z_orb.to(dtype=dtype).contiguous()


@torch.no_grad()
def expand_orbit_layout_to_pair(
    z_orb: torch.Tensor,
    dst_pair: torch.Tensor,
    layout: OrbitLayout,
) -> torch.Tensor:
    """Expand ``Z_orb [K_orb, L, L, C]`` back into ``dst_pair [N_pad, N_pad, C]`` preserving padding."""
    u_idx = layout.unit_idx.to(device=dst_pair.device)
    lut_cpu = layout.orbit_lut.detach().cpu().long()
    for u in range(layout.m):
        for v in range(layout.m):
            k = int(lut_cpu[u, v].item())
            dst_pair[u_idx[u][:, None], u_idx[v][None, :]] = z_orb[k].to(device=dst_pair.device, dtype=dst_pair.dtype)
    return dst_pair


# ------------------------------------------------------------------ Orbit Relative Encodings (AF3 & Boltz-2)


def _wrap_cyclic_rel_sym_any(sym_diff: torch.Tensor, m: int) -> torch.Tensor:
    """Wrap integer ``sym_i - sym_j`` onto shortest cyclic arc (exact match with Gate 102 for ``M >= 3``)."""
    if m < 2:
        return sym_diff
    if m == 2:
        return torch.remainder(sym_diff, 2)
    return gate102._wrap_cyclic_rel_sym(sym_diff, m)


def _wrap_entity_cyclic_rel_sym(
    sym_diff: torch.Tensor,
    entity_q: torch.Tensor,
    entity_same: torch.Tensor,
    layout: OrbitLayout,
) -> torch.Tensor:
    """Wrap ``sym_diff`` per entity copy count ``m_e`` (reduces to ``layout.m`` when ``k_e == 1``)."""
    if all(v == layout.m for v in layout.entity_copy_counts.values()):
        return _wrap_cyclic_rel_sym_any(sym_diff, layout.m)
    out = sym_diff.clone()
    for eid, m_e in layout.entity_copy_counts.items():
        sel = entity_same & (entity_q == int(eid))
        if bool(sel.any()):
            out = torch.where(sel, _wrap_cyclic_rel_sym_any(sym_diff, int(m_e)), out)
    return out


@torch.no_grad()
def af3_relative_encoding_orb(
    batch: Mapping[str, torch.Tensor],
    layout: OrbitLayout,
    *,
    max_relative_idx: int = 32,
    max_relative_chain: int = 2,
    use_cyclic_relsym: bool = False,
) -> torch.Tensor:
    """Compute AF3 relative encoding directly on ``K_orb`` orbit slices -> ``[K_orb, L, L, 139]``."""
    dev = batch["token_index"].device
    u_idx = layout.unit_idx.to(device=dev)
    far = 2 * max_relative_idx + 1
    slices: list[torch.Tensor] = []
    for u_rep, v_rep in layout.rep_pairs:
        ri = u_idx[u_rep]
        ci = u_idx[v_rep]
        asym_q, asym_k = batch["asym_id"][ri][:, None], batch["asym_id"][ci][None, :]
        res_q, res_k = batch["residue_index"][ri][:, None], batch["residue_index"][ci][None, :]
        tok_q, tok_k = batch["token_index"][ri][:, None], batch["token_index"][ci][None, :]
        ent_q, ent_k = batch["entity_id"][ri][:, None], batch["entity_id"][ci][None, :]
        sym_q, sym_k = batch["sym_id"][ri][:, None], batch["sym_id"][ci][None, :]

        asym_same = asym_q == asym_k
        clipped = torch.clamp((res_q - res_k) + max_relative_idx, 0, 2 * max_relative_idx)
        rel_pos = af3_features.one_hot(
            torch.where(asym_same, clipped, torch.full_like(clipped, far)), 2 * max_relative_idx + 2,
        )
        clipped_tok = torch.clamp((tok_q - tok_k) + max_relative_idx, 0, 2 * max_relative_idx)
        residue_same = asym_same & (res_q == res_k)
        rel_token = af3_features.one_hot(
            torch.where(residue_same, clipped_tok, torch.full_like(clipped_tok, far)), 2 * max_relative_idx + 2,
        )
        entity_same = ent_q == ent_k
        rel_sym = sym_q - sym_k
        if use_cyclic_relsym:
            rel_sym = _wrap_entity_cyclic_rel_sym(rel_sym, ent_q, entity_same, layout)
        clipped_chain = torch.clamp(rel_sym + max_relative_chain, 0, 2 * max_relative_chain)
        far_chain = torch.full_like(clipped_chain, 2 * max_relative_chain + 1)
        rel_chain = af3_features.one_hot(
            torch.where(entity_same, clipped_chain, far_chain), 2 * max_relative_chain + 2,
        )
        slices.append(torch.cat([rel_pos, rel_token, entity_same.to(rel_pos.dtype)[..., None], rel_chain], dim=-1))
    return torch.stack(slices, dim=0)  # [K_orb, L, L, 139]


@torch.no_grad()
def boltz2_relative_encoding_orb(
    p_rel_pos: Any,
    feats: Mapping[str, torch.Tensor],
    layout: OrbitLayout,
    *,
    fix_sym_check: bool = True,
    cyclic_pos_enc: bool = True,
    use_cyclic_relsym: bool = False,
) -> torch.Tensor:
    """Compute Boltz-2 relative position encoding directly on ``K_orb`` orbit slices -> ``[K_orb, L, L, Cz]``."""
    dev = feats["token_index"].device
    u_idx = layout.unit_idx.to(device=dev)
    r_max = boltz2_embedders.R_MAX
    s_max = boltz2_embedders.S_MAX
    has_cyclic_period = bool(cyclic_pos_enc and torch.any(feats["cyclic_period"] > 0))
    period_all = None
    if has_cyclic_period:
        cp = feats["cyclic_period"]
        period_all = torch.where(cp > 0, cp, torch.zeros_like(cp) + boltz2_embedders.CYCLIC_PERIOD_UNSET)

    slices: list[torch.Tensor] = []
    for u_rep, v_rep in layout.rep_pairs:
        ri = u_idx[u_rep]
        ci = u_idx[v_rep]
        asym_q, asym_k = feats["asym_id"][:, ri, None], feats["asym_id"][:, None, ci]
        res_q, res_k = feats["residue_index"][:, ri, None], feats["residue_index"][:, None, ci]
        tok_q, tok_k = feats["token_index"][:, ri, None], feats["token_index"][:, None, ci]
        ent_q, ent_k = feats["entity_id"][:, ri, None], feats["entity_id"][:, None, ci]
        sym_q, sym_k = feats["sym_id"][:, ri, None], feats["sym_id"][:, None, ci]

        same_chain = asym_q == asym_k
        same_residue = res_q == res_k
        same_entity = ent_q == ent_k
        d_residue = res_q - res_k
        if period_all is not None:
            period_k = period_all[:, None, ci]
            d_residue = (d_residue - period_k * torch.round(d_residue / period_k)).long()
        d_residue = torch.clip(d_residue + r_max, 0, 2 * r_max)
        d_residue = torch.where(same_chain, d_residue, torch.zeros_like(d_residue) + 2 * r_max + 1)
        d_token = torch.clip((tok_q - tok_k) + r_max, 0, 2 * r_max)
        d_token = torch.where(same_chain & same_residue, d_token, torch.zeros_like(d_token) + 2 * r_max + 1)
        d_sym = sym_q - sym_k
        if use_cyclic_relsym:
            d_sym = _wrap_entity_cyclic_rel_sym(d_sym, ent_q, same_entity, layout)
        d_chain = torch.clip(d_sym + s_max, 0, 2 * s_max)
        d_chain = torch.where(
            (~same_entity) if fix_sym_check else same_chain,
            torch.zeros_like(d_chain) + 2 * s_max + 1,
            d_chain,
        )
        encoding = torch.cat(
            [
                F.one_hot(d_residue, 2 * r_max + 2).float(),
                F.one_hot(d_token, 2 * r_max + 2).float(),
                same_entity.unsqueeze(-1).float(),
                F.one_hot(d_chain, 2 * s_max + 2).float(),
            ],
            dim=-1,
        )
        slices.append(boltz2_embedders._linear(p_rel_pos, "linear_layer", encoding)[0])
    return torch.stack(slices, dim=0)  # [K_orb, L, L, Cz]


# ------------------------------------------------------------------ Stage 1B: AF3 Factored Diffusion Conditioning & Attn


@dataclass(frozen=True)
class OrbitTokenLogits:
    """Factored token-transformer bias cache ``L_orb [num_blocks, num_head, K_orb, L, L_stride]`` or pinned ``HostOrbitLogits``."""

    l_orb: torch.Tensor | None
    layout: OrbitLayout
    host_l_orb: HostOrbitLogits | None = None

    @property
    def offloaded(self) -> bool:
        return self.host_l_orb is not None

    def close(self) -> None:
        if self.host_l_orb is not None:
            self.host_l_orb.close()


@torch.no_grad()
def _af3_atom_encoder_static_orbit(
    p: AF3ParamScope,
    batch: Mapping[str, torch.Tensor],
    name: str,
    *,
    trunk_single_cond: torch.Tensor | None,
    pair_cond_orb: torch.Tensor,  # [K_orb, L, L, C_pair] FP32
    layout: OrbitLayout,
    gathers: af3_features.AtomCrossAtt | None = None,
    num_blocks: int = 3,
    num_head: int = 4,
    with_pair_logits: bool = True,
    with_block_statics: bool = True,
) -> af3_atom_attn.AtomCrossAttStatic:
    """Exact ``atom_encoder_static`` reading factored ``atom_z_orb [K_orb, L, L, 16]`` without dense ``[N, N, 16]``."""
    g = af3_features.AtomCrossAtt.from_batch(batch) if gathers is None else gathers
    token_atoms_single_cond, _ = af3_atom_attn.per_atom_conditioning(p, batch, name, with_pair=False)
    token_atoms_mask = batch["pred_dense_atom_mask"]
    queries_single_cond = af3_features.convert(g.token_atoms_to_queries, token_atoms_single_cond, layout_axes=(-3, -2))
    queries_mask = af3_features.convert(g.token_atoms_to_queries, token_atoms_mask, layout_axes=(-2, -1))

    if trunk_single_cond is not None:
        tsc = af3_atom_attn._linear(
            p, f"{name}_embed_trunk_single_cond",
            af3_atom_attn._ln(p, f"{name}_lnorm_trunk_single_cond", trunk_single_cond),
            highest=True,
        )
        queries_single_cond = queries_single_cond + af3_features.convert(g.tokens_to_queries, tsc, layout_axes=(-2,))
        del tsc

    keys_single_cond = af3_features.convert(g.queries_to_keys, queries_single_cond, layout_axes=(-3, -2))
    keys_mask = af3_features.convert(g.queries_to_keys, queries_mask, layout_axes=(-2, -1))

    row_act = af3_atom_attn._linear(p, f"{name}_single_to_pair_cond_row_1", torch.relu(queries_single_cond))
    pair_cond_keys_input = af3_features.convert(g.queries_to_keys, queries_single_cond, layout_axes=(-3, -2))
    col_act = af3_atom_attn._linear(p, f"{name}_single_to_pair_cond_col_1", torch.relu(pair_cond_keys_input))
    pair_act = row_act[:, :, None, :] + col_act[:, None, :, :]
    del row_act, pair_cond_keys_input, col_act

    # Project pair_cond_orb -> atom_z_orb [K_orb, L, L, atom_z] and gather directly into atom windows.
    k_orb, unit_len = layout.k_orb, layout.unit_len
    atom_z_dim = int(pair_act.shape[-1])
    atom_z_orb = torch.empty((k_orb, unit_len, unit_len, atom_z_dim), device=pair_act.device, dtype=torch.float32)
    for k in range(k_orb):
        atom_z_orb[k] = af3_atom_attn._linear(
            p,
            f"{name}_embed_trunk_pair_cond",
            af3_atom_attn._ln(p, f"{name}_lnorm_trunk_pair_cond", pair_cond_orb[k]),
            highest=True,
        )

    tq, tk = g.tokens_to_queries, g.tokens_to_keys
    num_subsets = int(tq.gather_idxs.shape[0])
    tok_to_copy = layout.tok_to_copy.to(device=pair_act.device)
    tok_to_local = layout.tok_to_local.to(device=pair_act.device)
    lut = layout.orbit_lut.to(device=pair_act.device, dtype=torch.long)

    dev = pair_act.device
    max_tok = layout.n_pad - 1
    for s0 in range(0, num_subsets, ATOM_GATHER_SUBSET_CHUNK):
        s1 = min(s0 + ATOM_GATHER_SUBSET_CHUNK, num_subsets)
        qi = tq.gather_idxs[s0:s1].to(device=dev, dtype=torch.long).clamp(0, max_tok)
        ki = tk.gather_idxs[s0:s1].to(device=dev, dtype=torch.long).clamp(0, max_tok)
        qm = tq.gather_mask[s0:s1].to(device=dev, dtype=torch.bool)
        km = tk.gather_mask[s0:s1].to(device=dev, dtype=torch.bool)
        uq = tok_to_copy[qi]
        iq = tok_to_local[qi]
        uk = tok_to_copy[ki]
        ik = tok_to_local[ki]
        valid_pair = qm[:, :, None] & km[:, None, :] & (uq[:, :, None] >= 0) & (uk[:, None, :] >= 0)
        orb_k = lut[uq.clamp(min=0)[:, :, None], uk.clamp(min=0)[:, None, :]]
        gathered = atom_z_orb[orb_k, iq.clamp(min=0)[:, :, None], ik.clamp(min=0)[:, None, :]]
        pair_act[s0:s1].add_(gathered * valid_pair[..., None].to(gathered.dtype))
        del qi, ki, qm, km, uq, iq, uk, ik, valid_pair, orb_k, gathered
    del atom_z_orb

    # Remainder identical to src/models/af3/atom_attention.py:451-478.
    ref_pos = batch["ref_pos"].to(torch.float32)
    ref_space_uid = batch["ref_space_uid"]
    queries_ref_pos = af3_features.convert(g.token_atoms_to_queries, ref_pos, layout_axes=(-3, -2))
    queries_ref_space_uid = af3_features.convert(g.token_atoms_to_queries, ref_space_uid, layout_axes=(-2, -1))
    keys_ref_pos = af3_features.convert(g.queries_to_keys, queries_ref_pos, layout_axes=(-3, -2))
    keys_ref_space_uid = af3_features.convert(g.queries_to_keys, ref_space_uid, layout_axes=(-2, -1))

    offsets_valid = (queries_ref_space_uid[:, :, None] == keys_ref_space_uid[:, None, :])[..., None]
    offsets = queries_ref_pos[:, :, None, :] - keys_ref_pos[:, None, :, :]
    pair_act = pair_act + af3_atom_attn._linear(p, f"{name}_embed_pair_offsets_1", offsets, highest=True) * offsets_valid
    sq_dists = offsets.square().sum(-1)
    pair_act = (
        pair_act
        + af3_atom_attn._linear(p, f"{name}_embed_pair_distances_1", 1.0 / (1 + sq_dists[:, :, :, None])) * offsets_valid
    )
    pair_act = pair_act + af3_atom_attn._linear(p, f"{name}_embed_pair_offsets_valid", offsets_valid.to(torch.float32))

    pair_act2 = af3_atom_attn._linear(p, f"{name}_pair_mlp_1", torch.relu(pair_act))
    pair_act2 = af3_atom_attn._linear(p, f"{name}_pair_mlp_2", torch.relu(pair_act2))
    pair_act = pair_act + af3_atom_attn._linear(p, f"{name}_pair_mlp_3", torch.relu(pair_act2))
    del pair_act2

    encoder_logits = decoder_logits = encoder_blocks = decoder_blocks = None
    if with_pair_logits:
        cond = (queries_mask, keys_mask, queries_single_cond, keys_single_cond)
        encoder = p.child(f"{name}_atom_transformer_encoder")
        encoder_logits = af3_atom_attn.atom_pair_logits(encoder, pair_act, num_blocks=num_blocks, num_head=num_head)
        if with_block_statics:
            encoder_blocks = af3_atom_attn.atom_transformer_static(encoder, *cond, num_blocks=num_blocks)
        decoder = p.child(f"{name}_atom_transformer_decoder")
        decoder_logits = af3_atom_attn.atom_pair_logits(decoder, pair_act, num_blocks=num_blocks, num_head=num_head)
        if with_block_statics:
            decoder_blocks = af3_atom_attn.atom_transformer_static(decoder, *cond, num_blocks=num_blocks)
    return af3_atom_attn.AtomCrossAttStatic(
        queries_single_cond, queries_mask, keys_single_cond, keys_mask, pair_act,
        encoder_logits, decoder_logits, encoder_blocks, decoder_blocks,
    )


@torch.no_grad()
def af3_diffusion_static_orbit(
    p: Any,
    batch: Mapping[str, torch.Tensor],
    embeddings: Mapping[str, Any],
    *,
    layout: OrbitLayout,
    l_orb_dtype: torch.dtype = torch.bfloat16,
    use_cyclic_relsym: bool = False,
    use_conditioning: bool = True,
    gathers: af3_features.AtomCrossAtt | None = None,
    cache_pair_logits: bool = True,
    after_pair_cond: Any = None,
    token_bias_projection: str | None = None,
    attention_backend: str | None = None,
    band_rows: int | None = None,
    prefetch_depth: int = DEFAULT_PREFETCH_DEPTH,
    l_orb_offload: str = DEFAULT_L_ORB_OFFLOAD,
    l_orb_offload_max_gib: float = DEFAULT_L_ORB_OFFLOAD_MAX_GIB,
    l_orb_prefetch_depth: int = DEFAULT_L_ORB_PREFETCH_DEPTH,
    l_orb_stride: int | None = None,
) -> af3_dm.DiffusionStatic:
    """Factored AF3 ``diffusion_static`` producing ``OrbitTokenLogits`` without dense ``[24, 16, N, N]``."""
    eff_offload_mode, eff_offload_max_gib, eff_l_orb_prefetch = validate_l_orb_offload_policy(
        l_orb_offload, l_orb_offload_max_gib, l_orb_prefetch_depth,
    )
    p = af3_dm._head_scope(p)
    device = batch["pred_dense_atom_mask"].device
    k_orb, unit_len = layout.k_orb, layout.unit_len
    l_stride = _aligned_stride(unit_len, L_ORB_STRIDE_ALIGN) if l_orb_stride is None else int(l_orb_stride)
    if l_stride < unit_len:
        raise ValueError(f"l_orb_stride ({l_stride}) must be >= unit_len ({unit_len})")

    # 1. Project trunk pair into Z_orb [K_orb, L, L, C_pair] FP32
    z_orb = project_pair_to_orbit_layout(
        embeddings["pair"], layout, device, dtype=torch.float32,
        band_rows=band_rows or 64, prefetch_depth=prefetch_depth,
    )
    if not use_conditioning:
        z_orb.zero_()
    if after_pair_cond is not None:
        after_pair_cond()

    # 2. Orbit relative encoding + pair conditioning (zero dense [N, N, 128] allocation)
    rel_orb = af3_relative_encoding_orb(batch, layout, use_cyclic_relsym=use_cyclic_relsym)
    c_pair = int(z_orb.shape[-1])
    pair_cond_orb = torch.empty((k_orb, unit_len, unit_len, c_pair), device=device, dtype=torch.float32)
    for k in range(k_orb):
        f2d = torch.cat([z_orb[k], rel_orb[k].to(torch.float32)], dim=-1)
        pc = af3_dm._linear(
            p, "pair_cond_initial_projection", af3_dm._ln(p, "pair_cond_initial_norm", f2d), highest=True,
        )
        del f2d
        for idx in range(2):
            pc = pc + af3_blocks.transition_block(p, pc, 2, name=f"pair_transition_{idx}")
        pair_cond_orb[k] = pc
        del pc
    del z_orb, rel_orb

    # 3. Direct atom_z_orb window gather for atom_encoder_static
    atoms = _af3_atom_encoder_static_orbit(
        p, batch, "diffusion",
        trunk_single_cond=embeddings["single"],
        pair_cond_orb=pair_cond_orb,
        layout=layout,
        gathers=gathers,
        with_pair_logits=True,
        with_block_statics=cache_pair_logits,
    )

    # 4. Normalize pair_cond_orb in place (banded to bound LayerNorm temp VRAM) -> GPU L_orb or pinned HostStack
    transformer = p.child("transformer")
    num_super = af3_dm.NUM_BLOCKS // af3_dm.SUPER_BLOCK_SIZE
    sb_w0 = af3_dm.super_block_weights(transformer, 0, super_block_size=af3_dm.SUPER_BLOCK_SIZE)
    num_head = int(sb_w0.shape[-1])
    del sb_w0

    norm_band_rows = int(band_rows) if band_rows is not None else 64
    pair_act_flat = af3_dm.transformer_pair_act(
        transformer,
        pair_cond_orb.view(k_orb * unit_len, unit_len, c_pair),
        band_rows=norm_band_rows,
        out=pair_cond_orb.view(k_orb * unit_len, unit_len, c_pair),
    )
    eff_backend = attention_backend
    eff_proj = token_bias_projection
    if l_orb_dtype == torch.bfloat16:
        if eff_backend not in ("torch", "triton", "cute"):
            eff_backend = "torch"
        eff_proj = "triton"

    do_offload = should_offload_l_orb(
        af3_dm.NUM_BLOCKS,
        num_head,
        k_orb,
        unit_len,
        l_stride,
        l_orb_dtype,
        mode=eff_offload_mode,
        max_gib=eff_offload_max_gib,
    )
    if do_offload:
        # Zero extra full [K_orb, L, L, C] copy: keep FP32 pair_act_4d in place and cast only the 64-row band to BF16.
        pair_act_4d = pair_act_flat.view(k_orb, unit_len, unit_len, c_pair)
        del pair_cond_orb, pair_act_flat
        layer_weights = [
            af3_dm.super_block_weights(
                transformer, sb, super_block_size=af3_dm.SUPER_BLOCK_SIZE, num_head=num_head,
            )[:, blk, :].contiguous()
            for sb in range(num_super)
            for blk in range(af3_dm.SUPER_BLOCK_SIZE)
        ]
        proj_kind = af3_dm._token_bias_projection(eff_proj, eff_backend)

        def _project_af3_band(layer: int, k: int, r0: int, r1: int) -> torch.Tensor:
            w_blk = layer_weights[layer]
            x_band = pair_act_4d[k, r0:r1]
            if l_orb_dtype == torch.bfloat16:
                x_band = x_band.to(torch.bfloat16)
            if proj_kind == "cublas":
                return linear(x_band, w_blk).permute(2, 0, 1)
            return attention_ops.project_pair_bias(x_band, w_blk, backend=eff_backend)

        host_l_orb = build_host_orbit_logits(
            num_layers=af3_dm.NUM_BLOCKS,
            num_heads=num_head,
            k_orb=k_orb,
            unit_len=unit_len,
            l_stride=l_stride,
            dtype=l_orb_dtype,
            device=device,
            project_layer_k_band=_project_af3_band,
            prefetch_depth=eff_l_orb_prefetch,
            allocate_buffers=False,
        )
        del _project_af3_band, pair_act_4d, layer_weights
        try:
            host_l_orb.ensure_buffers(device)
        except BaseException:
            host_l_orb.close()
            raise
        return af3_dm.DiffusionStatic(
            pair_cond=None,
            atoms=atoms,
            token_pair_logits=OrbitTokenLogits(l_orb=None, layout=layout, host_l_orb=host_l_orb),  # type: ignore[arg-type]
            token_pair_act=None,
        )

    pair_act_proj = pair_act_flat.to(torch.bfloat16) if l_orb_dtype == torch.bfloat16 else pair_act_flat
    del pair_cond_orb, pair_act_flat
    l_orb = torch.zeros((af3_dm.NUM_BLOCKS, num_head, k_orb, unit_len, l_stride), device=device, dtype=l_orb_dtype)
    for sb in range(num_super):
        proj = af3_dm.super_block_projection(
            transformer,
            pair_act_proj,
            sb,
            super_block_size=af3_dm.SUPER_BLOCK_SIZE,
            num_head=num_head,
            token_bias_projection=eff_proj,
            backend=eff_backend,
        )  # [K_orb * L, L, 4, 16]
        blk_slice = slice(sb * af3_dm.SUPER_BLOCK_SIZE, (sb + 1) * af3_dm.SUPER_BLOCK_SIZE)
        l_orb[blk_slice, :, :, :, :unit_len].copy_(
            proj.view(k_orb, unit_len, unit_len, af3_dm.SUPER_BLOCK_SIZE, num_head).permute(3, 4, 0, 1, 2)
        )
        del proj
    del pair_act_proj
    return af3_dm.DiffusionStatic(
        pair_cond=None,
        atoms=atoms,
        token_pair_logits=OrbitTokenLogits(l_orb=l_orb, layout=layout),  # type: ignore[arg-type]
        token_pair_act=None,
    )


@torch.no_grad()
def af3_diffusion_transformer_orbit(
    p: AF3ParamScope,
    act: torch.Tensor,
    mask: torch.Tensor,
    single_cond: torch.Tensor,
    orbit_logits: OrbitTokenLogits,
    *,
    num_blocks: int = af3_dm.NUM_BLOCKS,
    super_block_size: int = af3_dm.SUPER_BLOCK_SIZE,
    num_head: int = 16,
    num_intermediate_factor: int = 2,
    attention_backend: str | None = None,
) -> torch.Tensor:
    """Exact AF3 ``diffusion_transformer`` using full-``N`` 3D ``Q, K, V`` and static ``L_orb`` FlashAttention."""
    layout = orbit_logits.layout
    m, unit_len = layout.m, layout.unit_len
    lead = act.shape[:-2]
    n_pad = int(act.shape[-2])
    width = int(act.shape[-1])
    bsz = math.prod(lead) if lead else 1
    u_flat = layout.unit_idx.reshape(-1).to(device=act.device)

    act_flat = act.reshape(bsz, n_pad, width)
    act_u = act_flat.index_select(1, u_flat).contiguous()  # [B, M*L, C]
    sc_u = single_cond.index_select(-2, u_flat)  # [M*L, C_s] or [..., M*L, C_s]
    if sc_u.ndim == 2:
        sc_u_b = sc_u[None]
    else:
        sc_u_b = sc_u.reshape(bsz, m * unit_len, sc_u.shape[-1])
    mask_u = (mask.reshape(bsz, n_pad).index_select(1, u_flat) != 0).view(bsz, m, unit_len).contiguous()

    eff_kernel_backend = attention_backend if attention_backend in ("cute", "triton") else "torch"
    allow_tf32 = attention_ops._tf32_allowed()
    name = p.scope.rsplit("/", 1)[-1]
    lut = layout.orbit_lut.to(device=act.device, dtype=torch.int32)

    if orbit_logits.host_l_orb is not None:
        host_l = orbit_logits.host_l_orb
        if host_l.num_layers != num_blocks or host_l.num_heads != num_head:
            raise ValueError(
                f"HostOrbitLogits shape ({host_l.num_layers}, {host_l.num_heads}) mismatches "
                f"AF3 transformer ({num_blocks}, {num_head})"
            )
        layer_iter = host_l.iter_layers(act.device)
    else:
        if orbit_logits.l_orb is None:
            raise ValueError("OrbitTokenLogits holds neither GPU l_orb nor host_l_orb")
        layer_iter = ((blk_idx, orbit_logits.l_orb[blk_idx]) for blk_idx in range(num_blocks))

    try:
        for blk_idx, l_orb_blk in layer_iter:
            super_block = blk_idx // super_block_size
            block = blk_idx % super_block_size
            layer = p.child("__layer_stack_with_per_layer/__layer_stack_with_per_layer", layer=(super_block, block))

            x_norm = af3_blocks.adaptive_layernorm(layer, act_u, sc_u_b, name=name)
            q_raw = linear(x_norm, layer.get(f"{name}q_projection", "weights"), layer.get(f"{name}q_projection", "bias"))
            k_raw = linear(x_norm, layer.get(f"{name}k_projection", "weights"))
            v_raw = linear(x_norm, layer.get(f"{name}v_projection", "weights"))
            key_dim = int(q_raw.shape[-1])
            value_dim = int(v_raw.shape[-1])

            q_5d = q_raw.float().view(bsz, m, unit_len, num_head, key_dim).permute(0, 3, 1, 2, 4).contiguous()
            k_5d = k_raw.float().view(bsz, m, unit_len, num_head, key_dim).permute(0, 3, 1, 2, 4).contiguous()
            v_5d = v_raw.float().view(bsz, m, unit_len, num_head, value_dim).permute(0, 3, 1, 2, 4).contiguous()
            del q_raw, k_raw, v_raw

            o_5d = offset_l_orb_flash_attention(
                q_5d, k_5d, v_5d, l_orb_blk, lut,
                key_mask=mask_u,
                scale=key_dim ** (-0.5),
                mask_value=ADDITIVE_MASK_VALUE,
                allow_tf32=allow_tf32,
                backend=eff_kernel_backend,
            )
            del q_5d, k_5d, v_5d
            weighted_avg = o_5d.permute(0, 2, 3, 1, 4).reshape(bsz, m * unit_len, num_head * value_dim).to(x_norm.dtype)
            del o_5d
            gate_logits = linear(x_norm, layer.get(f"{name}gating_query", "weights"))
            weighted_avg = weighted_avg * torch.sigmoid(gate_logits)
            del x_norm, gate_logits
            act_u = act_u + af3_blocks.adaptive_zero_init(layer, weighted_avg, sc_u_b, name)
            del weighted_avg
            act_u = act_u + af3_blocks.transition_block(layer, act_u, num_intermediate_factor, sc_u_b, name=name)
    finally:
        layer_iter.close()

    out_flat = act_flat.clone()
    out_flat.index_copy_(1, u_flat, act_u)
    return out_flat.reshape(*lead, n_pad, width)


# ------------------------------------------------------------------ Stage 1B: Boltz-2 Factored Diffusion Conditioning & Attn


@dataclass(frozen=True, eq=False)
class OrbitDiffusionConditioning(boltz2_dm.DiffusionConditioning):
    """Boltz-2 ``DiffusionConditioning`` carrying compact ``L_orb`` or pinned ``HostOrbitLogits`` (zero dense ``pair_norm``)."""

    l_orb: torch.Tensor | None = None
    layout: OrbitLayout | None = None
    host_l_orb: HostOrbitLogits | None = None

    @property
    def offloaded(self) -> bool:
        return self.host_l_orb is not None

    def close(self) -> None:
        if self.host_l_orb is not None:
            self.host_l_orb.close()
        super().close()


@torch.no_grad()
def _boltz2_atom_encoder_orbit(
    p: Any,
    feats: Mapping[str, torch.Tensor],
    *,
    s_trunk: torch.Tensor,
    pair_cond_orb: torch.Tensor,  # [K_orb, L, L, Cz] FP32
    layout: OrbitLayout,
    queries: int = 32,
    keys: int = 128,
) -> boltz2_atom_attn.AtomEncoderOutput:
    """Exact Boltz-2 ``atom_encoder`` reading factored ``atom_z_orb [K_orb, L, L, atom_z]`` (zero dense ``[N, N, Cz]``)."""
    atom_mask = feats["atom_pad_mask"].bool()
    ref_pos = feats["ref_pos"]
    batch, num_atoms, _ = ref_pos.shape
    atom_feats = torch.cat(
        [
            ref_pos,
            feats["ref_charge"].unsqueeze(-1),
            feats["ref_element"],
            feats["ref_atom_name_chars"].reshape(batch, num_atoms, 4 * 64),
        ],
        dim=-1,
    )
    c = boltz2_atom_attn._linear(p, "embed_atom_features", atom_feats, bias=True)
    windows = boltz2_atom_attn.atom_windows(num_atoms, queries, keys, device=c.device)
    count = windows.count

    pos_q = ref_pos.view(batch, count, queries, 1, 3)
    pos_k = windows.to_keys(ref_pos).view(batch, count, 1, keys, 3)
    d = pos_k - pos_q
    d_norm = 1 / (1 + torch.sum(d * d, dim=-1, keepdim=True))
    mask_q = atom_mask.view(batch, count, queries, 1)
    mask_k = windows.to_keys(atom_mask.unsqueeze(-1).float()).view(batch, count, 1, keys).bool()
    uid = feats["ref_space_uid"]
    uid_q = uid.view(batch, count, queries, 1)
    uid_k = windows.to_keys(uid.unsqueeze(-1).float()).view(batch, count, 1, keys).long()
    v = (mask_q & mask_k & (uid_q == uid_k)).float().unsqueeze(-1)
    pair = boltz2_atom_attn._linear(p, "embed_atompair_ref_pos", d) * v
    pair = pair + boltz2_atom_attn._linear(p, "embed_atompair_ref_dist", d_norm) * v
    pair = pair + boltz2_atom_attn._linear(p, "embed_atompair_mask", v) * v

    q = c
    s_to_c = boltz2_atom_attn._linear(p, "s_to_c_trans.1", boltz2_atom_attn._ln(p, "s_to_c_trans.0", s_trunk.float()))
    if "atom_to_token_idx" in feats:
        c = c + gather_tokens_to_atoms(feats, s_to_c).to(c)
        token, has_token, _n = atom_to_token_indices(feats)
        token = token.to(c.device)
        has_token = has_token.to(c.device)
    else:
        atom_to_token = feats["atom_to_token"].float()
        c = c + torch.bmm(atom_to_token, s_to_c).to(c)
        token, has_token = boltz2_atom_attn._token_of_atom(atom_to_token)
    if batch != 1:
        raise NotImplementedError(f"orbit atom_encoder requires batch == 1, got {batch}")

    # Project pair_cond_orb -> atom_z_orb [K_orb, L, L, atom_z] and gather directly into windows.
    k_orb, unit_len = layout.k_orb, layout.unit_len
    atom_z_dim = int(pair.shape[-1])
    atom_z_orb = torch.empty((k_orb, unit_len, unit_len, atom_z_dim), device=c.device, dtype=torch.float32)
    for k in range(k_orb):
        atom_z_orb[k] = boltz2_atom_attn._linear(
            p, "z_to_p_trans.1", boltz2_atom_attn._ln(p, "z_to_p_trans.0", pair_cond_orb[k].float()),
        )

    token_q = token.view(batch, count, queries)
    token_k = windows.to_keys(token.unsqueeze(-1)).view(batch, count, keys)
    valid = (
        has_token.view(batch, count, queries)[..., None]
        & (windows.to_keys(has_token.unsqueeze(-1).float()).view(batch, count, keys) > 0)[..., None, :]
    )
    tok_to_copy = layout.tok_to_copy.to(device=c.device)
    tok_to_local = layout.tok_to_local.to(device=c.device)
    lut = layout.orbit_lut.to(device=c.device, dtype=torch.long)

    max_tok = layout.n_pad - 1
    for w0 in range(0, count, ATOM_GATHER_SUBSET_CHUNK):
        w1 = min(w0 + ATOM_GATHER_SUBSET_CHUNK, count)
        tq_c = token_q[0, w0:w1].to(device=c.device, dtype=torch.long).clamp(0, max_tok)
        tk_c = token_k[0, w0:w1].to(device=c.device, dtype=torch.long).clamp(0, max_tok)
        uq = tok_to_copy[tq_c]
        iq = tok_to_local[tq_c]
        uk = tok_to_copy[tk_c]
        ik = tok_to_local[tk_c]
        vp = valid[0, w0:w1] & (uq[:, :, None] >= 0) & (uk[:, None, :] >= 0)
        orb_k = lut[uq.clamp(min=0)[:, :, None], uk.clamp(min=0)[:, None, :]]
        g_chunk = atom_z_orb[orb_k, iq.clamp(min=0)[:, :, None], ik.clamp(min=0)[:, None, :]]
        pair[0, w0:w1].add_((g_chunk * vp[..., None].to(g_chunk.dtype)).to(pair.dtype))
        del tq_c, tk_c, uq, iq, uk, ik, vp, orb_k, g_chunk
    del atom_z_orb

    pair = pair + boltz2_atom_attn._linear(
        p, "c_to_p_trans_q.1", F.relu(c.view(batch, count, queries, 1, c.shape[-1])),
    )
    pair = pair + boltz2_atom_attn._linear(
        p, "c_to_p_trans_k.1", F.relu(windows.to_keys(c).view(batch, count, 1, keys, c.shape[-1])),
    )
    hidden = boltz2_atom_attn._linear(p, "p_mlp.1", F.relu(pair))
    hidden = boltz2_atom_attn._linear(p, "p_mlp.3", F.relu(hidden))
    pair = pair + boltz2_atom_attn._linear(p, "p_mlp.5", F.relu(hidden))
    return boltz2_atom_attn.AtomEncoderOutput(q, c, pair, windows)


@torch.no_grad()
def boltz2_diffusion_conditioning_orbit(
    params: Any,
    s_trunk: torch.Tensor,
    z_trunk: Any,
    relative_position_encoding: Any,
    feats: Mapping[str, torch.Tensor],
    *,
    layout: OrbitLayout,
    l_orb_dtype: torch.dtype = torch.float32,
    use_cyclic_relsym: bool = False,
    mode: str = "store",
    backend: str = "torch",
    config: Boltz2Config = Boltz2Config(),
    probe: Any = None,
    band_rows: int | None = None,
    l_orb_offload: str = DEFAULT_L_ORB_OFFLOAD,
    l_orb_offload_max_gib: float = DEFAULT_L_ORB_OFFLOAD_MAX_GIB,
    l_orb_prefetch_depth: int = DEFAULT_L_ORB_PREFETCH_DEPTH,
    l_orb_stride: int | None = None,
) -> OrbitDiffusionConditioning:
    """Factored Boltz-2 ``diffusion_conditioning`` dropping dense ``pair_norm`` (32.5 GiB on 8k)."""
    del relative_position_encoding  # computed directly on K_orb orbit slices below
    eff_offload_mode, eff_offload_max_gib, eff_l_orb_prefetch = validate_l_orb_offload_policy(
        l_orb_offload, l_orb_offload_max_gib, l_orb_prefetch_depth,
    )
    mark = probe or (lambda _stage: None)
    p = params.scope(boltz2_dm.CONDITIONING)
    conditioner = p.child("pairwise_conditioner")
    fold = boltz2_bind.token_bias_fold(params.scope(""))
    heads = fold.projection.shape[1] // fold.num_layers
    device = s_trunk.device
    k_orb, unit_len = layout.k_orb, layout.unit_len
    l_stride = _aligned_stride(unit_len, L_ORB_STRIDE_ALIGN) if l_orb_stride is None else int(l_orb_stride)
    if l_stride < unit_len:
        raise ValueError(f"l_orb_stride ({l_stride}) must be >= unit_len ({unit_len})")

    # 1. Project trunk pair (Tensor or HostGrid) into Z_orb [K_orb, L, L, Cz] FP32
    z_orb = project_pair_to_orbit_layout(z_trunk, layout, device, dtype=torch.float32, band_rows=band_rows or 64)
    rel_orb = boltz2_relative_encoding_orb(params.scope("rel_pos"), feats, layout, use_cyclic_relsym=use_cyclic_relsym)

    # 2. Pairwise conditioning + 2 transitions on K_orb orbit slices
    c_pair = int(z_orb.shape[-1])
    pair_cond_orb = torch.empty((k_orb, unit_len, unit_len, c_pair), device=device, dtype=torch.float32)
    for k in range(k_orb):
        zk = boltz2_dm.pairwise_input_rows(conditioner, z_orb[k], rel_orb[k])
        if k == 0:
            mark("pairwise_input")
        zk = boltz2_dm._transitions(conditioner, zk, 2, backend)
        if k == 0:
            mark("pairwise_transitions")
        pair_cond_orb[k] = zk
        del zk
    del z_orb, rel_orb

    # 3. Direct atom_z_orb gather into Boltz-2 atom_encoder + atom biases
    enc = _boltz2_atom_encoder_orbit(
        p.child("atom_encoder"),
        feats,
        s_trunk=s_trunk,
        pair_cond_orb=pair_cond_orb,
        layout=layout,
        queries=config.atoms_per_window_queries,
        keys=config.atoms_per_window_keys,
    )
    atom_enc_bias = boltz2_dm._projected(p.child("atom_enc_proj_z"), enc.p, config.atom_encoder_depth)
    atom_dec_bias = boltz2_dm._projected(p.child("atom_dec_proj_z"), enc.p, config.atom_decoder_depth)
    mark("atom_encoder")

    # 4. Build GPU L_orb or pinned HostStack L_orb directly (drops dense pair_norm completely!)
    do_offload = should_offload_l_orb(
        fold.num_layers,
        heads,
        k_orb,
        unit_len,
        l_stride,
        l_orb_dtype,
        mode=eff_offload_mode,
        max_gib=eff_offload_max_gib,
    )
    if do_offload:
        # Normalize pair_cond_orb in place in row bands (zero extra full [K_orb, L, L, C] or [L, L, C] tensor),
        # and cast only the active 64-row band to BF16 inside _project_b2_band.
        norm_band = int(band_rows) if band_rows is not None else 64
        norm_shape = (c_pair,)
        for k in range(k_orb):
            for r0, r1 in band_bounds(unit_len, norm_band):
                pair_cond_orb[k, r0:r1].copy_(F.layer_norm(pair_cond_orb[k, r0:r1], norm_shape).float())
        pair_norm_orb = pair_cond_orb
        del pair_cond_orb
        layer_cols = [fold.projection[:, layer * heads : (layer + 1) * heads] for layer in range(fold.num_layers)]

        def _project_b2_band(layer: int, k: int, r0: int, r1: int) -> torch.Tensor:
            x_band = pair_norm_orb[k, r0:r1]
            if l_orb_dtype == torch.bfloat16:
                x_band = x_band.to(torch.bfloat16)
            return attention_ops.project_pair_bias(x_band, layer_cols[layer], backend=backend)

        host_l_orb = build_host_orbit_logits(
            num_layers=fold.num_layers,
            num_heads=heads,
            k_orb=k_orb,
            unit_len=unit_len,
            l_stride=l_stride,
            dtype=l_orb_dtype,
            device=device,
            project_layer_k_band=_project_b2_band,
            prefetch_depth=eff_l_orb_prefetch,
            allocate_buffers=False,
        )
        del _project_b2_band, pair_norm_orb, layer_cols
        try:
            host_l_orb.ensure_buffers(device)
        except BaseException:
            host_l_orb.close()
            raise
        mark("pair_norm")
        if mode == "store":
            mark("token_bias")
        return OrbitDiffusionConditioning(
            q=enc.q,
            c=enc.c,
            windows=enc.windows,
            atom_enc_bias=atom_enc_bias,
            atom_dec_bias=atom_dec_bias,
            fold=fold,
            mode=mode,
            backend=backend,
            token_bias=None,
            pair_norm=None,
            band_rows=band_rows,
            token_logits_packed=None,
            l_orb=None,
            layout=layout,
            host_l_orb=host_l_orb,
        )

    l_orb = torch.zeros((fold.num_layers, heads, k_orb, unit_len, l_stride), device=device, dtype=l_orb_dtype)
    for k in range(k_orb):
        norm_k = F.layer_norm(pair_cond_orb[k], pair_cond_orb.shape[-1:]).float().contiguous()
        norm_proj = norm_k.to(torch.bfloat16) if l_orb_dtype == torch.bfloat16 else norm_k
        for layer in range(fold.num_layers):
            cols = slice(layer * heads, (layer + 1) * heads)
            proj = attention_ops.project_pair_bias(norm_proj, fold.projection[:, cols], backend=backend)  # [H, L, L]
            l_orb[layer, :, k, :, :unit_len].copy_(proj)
            del proj
        del norm_k, norm_proj
    del pair_cond_orb
    mark("pair_norm")
    if mode == "store":
        mark("token_bias")
    return OrbitDiffusionConditioning(
        q=enc.q,
        c=enc.c,
        windows=enc.windows,
        atom_enc_bias=atom_enc_bias,
        atom_dec_bias=atom_dec_bias,
        fold=fold,
        mode=mode,
        backend=backend,
        token_bias=None,
        pair_norm=None,
        band_rows=band_rows,
        token_logits_packed=None,
        l_orb=l_orb,
        layout=layout,
        host_l_orb=None,
    )


@torch.no_grad()
def boltz2_token_transformer_orbit(
    p: Any,
    a: torch.Tensor,  # [B, N_pad, C]
    s: torch.Tensor,  # [B, N_pad, C_s]
    cond: OrbitDiffusionConditioning,
    mask: torch.Tensor,  # [B, N_pad]
    *,
    multiplicity: int,
) -> torch.Tensor:
    """Exact Boltz-2 ``token_transformer`` replacing dense ``einsum``/``softmax`` with ``offset_l_orb_flash_attention``."""
    del multiplicity  # batch axis of a/s/mask already carries multiplicity
    assert cond.layout is not None and (cond.l_orb is not None or cond.host_l_orb is not None)
    layout = cond.layout
    m, unit_len = layout.m, layout.unit_len
    bsz, _n_pad, width = (int(x) for x in a.shape)
    num_heads = int(cond.num_heads)
    head_dim = width // num_heads
    u_flat = layout.unit_idx.reshape(-1).to(device=a.device)

    a_u = a.index_select(1, u_flat).contiguous()
    s_u = s.index_select(1, u_flat).contiguous()
    mask_u = (mask.index_select(1, u_flat) != 0).view(bsz, m, unit_len).contiguous()
    lut = layout.orbit_lut.to(device=a.device, dtype=torch.int32)
    eff_kernel_backend = cond.backend if cond.backend in ("cute", "triton") else "torch"
    allow_tf32 = boltz2_atom_attn._tf32_allowed()

    if cond.host_l_orb is not None:
        host_l = cond.host_l_orb
        if host_l.num_layers != cond.fold.num_layers or host_l.num_heads != num_heads:
            raise ValueError(
                f"HostOrbitLogits shape ({host_l.num_layers}, {host_l.num_heads}) mismatches "
                f"Boltz-2 token_transformer ({cond.fold.num_layers}, {num_heads})"
            )
        layer_iter = host_l.iter_layers(a.device)
    else:
        assert cond.l_orb is not None
        layer_iter = ((layer, cond.l_orb[layer]) for layer in range(cond.fold.num_layers))

    try:
        for layer, l_orb_layer in layer_iter:
            lp = p.child(f"layers.{layer}")
            b_in = boltz2_atom_attn.adaln(lp.child("adaln"), a_u, s_u)
            ap = lp.child("pair_bias_attn")
            q = (
                boltz2_atom_attn._linear(ap, "proj_q", b_in, bias=True)
                .float()
                .view(bsz, m, unit_len, num_heads, head_dim)
                .permute(0, 3, 1, 2, 4)
                .contiguous()
            )
            k = (
                boltz2_atom_attn._linear(ap, "proj_k", b_in)
                .float()
                .view(bsz, m, unit_len, num_heads, head_dim)
                .permute(0, 3, 1, 2, 4)
                .contiguous()
            )
            v = (
                boltz2_atom_attn._linear(ap, "proj_v", b_in)
                .float()
                .view(bsz, m, unit_len, num_heads, head_dim)
                .permute(0, 3, 1, 2, 4)
                .contiguous()
            )
            g = torch.sigmoid(boltz2_atom_attn._linear(ap, "proj_g", b_in))
            o = offset_l_orb_flash_attention(
                q, k, v, l_orb_layer, lut,
                key_mask=mask_u,
                scale=head_dim ** (-0.5),
                mask_value=boltz2_atom_attn.ATTENTION_MASK_VALUE,
                allow_tf32=allow_tf32,
                backend=eff_kernel_backend,
            )
            del q, k, v
            o_flat = o.permute(0, 2, 3, 1, 4).to(b_in.dtype).reshape(bsz, m * unit_len, width)
            del o
            attn_out = boltz2_atom_attn._linear(ap, "proj_o", g * o_flat)
            del b_in, g, o_flat
            gate = torch.sigmoid(boltz2_atom_attn._linear(lp, "output_projection_linear", s_u, bias=True))
            a_u = a_u + gate * attn_out
            del gate, attn_out
            a_u = a_u + boltz2_atom_attn.conditioned_transition(lp.child("transition"), a_u, s_u)
    finally:
        layer_iter.close()

    out = a.clone()
    out.index_copy_(1, u_flat, a_u)
    return out


# ------------------------------------------------------------------ Stage 1B Combined Runtime Context Manager


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _cyclic_relsym_patches_g104(model_name: str, layout: OrbitLayout) -> list[tuple[Any, str, Any]]:
    """Patch relative encoding with cyclic ``rel_sym`` wrapping for ``M >= 2`` cyclic arms."""
    if model_name == "af3":

        @torch.no_grad()
        def w_af3_rel(batch, max_relative_idx=32, max_relative_chain=2, *, rows=None):
            rows_sl = slice(None) if rows is None else rows
            token_index, residue_index = batch["token_index"], batch["residue_index"]
            asym_id, entity_id, sym_id = batch["asym_id"], batch["entity_id"], batch["sym_id"]
            asym_same = asym_id[rows_sl, None] == asym_id[None, :]
            far = 2 * max_relative_idx + 1
            clipped = torch.clamp((residue_index[rows_sl, None] - residue_index[None, :]) + max_relative_idx, 0, 2 * max_relative_idx)
            rel_pos = af3_features.one_hot(torch.where(asym_same, clipped, torch.full_like(clipped, far)), 2 * max_relative_idx + 2)
            clipped_tok = torch.clamp((token_index[rows_sl, None] - token_index[None, :]) + max_relative_idx, 0, 2 * max_relative_idx)
            residue_same = asym_same & (residue_index[rows_sl, None] == residue_index[None, :])
            rel_token = af3_features.one_hot(torch.where(residue_same, clipped_tok, torch.full_like(clipped_tok, far)), 2 * max_relative_idx + 2)
            ent_q = entity_id[rows_sl, None]
            entity_same = ent_q == entity_id[None, :]
            rel_sym = _wrap_entity_cyclic_rel_sym(sym_id[rows_sl, None] - sym_id[None, :], ent_q, entity_same, layout)
            clipped_chain = torch.clamp(rel_sym + max_relative_chain, 0, 2 * max_relative_chain)
            far_chain = torch.full_like(clipped_chain, 2 * max_relative_chain + 1)
            rel_chain = af3_features.one_hot(torch.where(entity_same, clipped_chain, far_chain), 2 * max_relative_chain + 2)
            return torch.cat([rel_pos, rel_token, entity_same.to(rel_pos.dtype)[..., None], rel_chain], dim=-1)

        return [
            (af3_features, "create_relative_encoding", w_af3_rel),
            (af3_evo, "create_relative_encoding", w_af3_rel),
            (af3_dm, "create_relative_encoding", w_af3_rel),
        ]

    @torch.no_grad()
    def w_b2_rel(p, feats, *, fix_sym_check: bool = True, cyclic_pos_enc: bool = True, rows=None):
        rows_sl = slice(None) if rows is None else rows

        def query(key: str):
            return feats[key][:, rows_sl, None]

        r_max, s_max = boltz2_embedders.R_MAX, boltz2_embedders.S_MAX
        same_chain = query("asym_id") == feats["asym_id"][:, None, :]
        same_residue = query("residue_index") == feats["residue_index"][:, None, :]
        ent_q = query("entity_id")
        same_entity = ent_q == feats["entity_id"][:, None, :]
        d_residue = query("residue_index") - feats["residue_index"][:, None, :]
        if cyclic_pos_enc and torch.any(feats["cyclic_period"] > 0):
            cp = feats["cyclic_period"]
            period = torch.where(cp > 0, cp, torch.zeros_like(cp) + boltz2_embedders.CYCLIC_PERIOD_UNSET)
            d_residue = (d_residue - period * torch.round(d_residue / period)).long()
        d_residue = torch.clip(d_residue + r_max, 0, 2 * r_max)
        d_residue = torch.where(same_chain, d_residue, torch.zeros_like(d_residue) + 2 * r_max + 1)
        d_token = torch.clip(query("token_index") - feats["token_index"][:, None, :] + r_max, 0, 2 * r_max)
        d_token = torch.where(same_chain & same_residue, d_token, torch.zeros_like(d_token) + 2 * r_max + 1)
        d_sym = _wrap_entity_cyclic_rel_sym(query("sym_id") - feats["sym_id"][:, None, :], ent_q, same_entity, layout)
        d_chain = torch.clip(d_sym + s_max, 0, 2 * s_max)
        d_chain = torch.where(
            (~same_entity) if fix_sym_check else same_chain,
            torch.zeros_like(d_chain) + 2 * s_max + 1,
            d_chain,
        )
        encoding = torch.cat(
            [
                F.one_hot(d_residue, 2 * r_max + 2).float(),
                F.one_hot(d_token, 2 * r_max + 2).float(),
                same_entity.unsqueeze(-1).float(),
                F.one_hot(d_chain, 2 * s_max + 2).float(),
            ],
            dim=-1,
        )
        return boltz2_embedders._linear(p, "linear_layer", encoding)

    return [(boltz2_embedders, "relative_position_encoding", w_b2_rel)]


class _NullLogitsSink:
    """Discard-only sink for unused ``[1, N, N, 64]`` PAE/PDE host logits in benchmark runs."""

    def __setitem__(self, _idx: Any, _val: Any) -> None:
        return None


@torch.no_grad()
def _boltz2_confidence_no_host_logits(
    params: Any,
    s_inputs: torch.Tensor,
    s: torch.Tensor,
    z: Any,
    x_pred: torch.Tensor,
    feats: Mapping[str, Any],
    pred_distogram_logits: torch.Tensor | None,
    pairformer: Callable,
    probe: Callable | None = None,
    *,
    contact: torch.Tensor | None = None,
    band_rows: int | None = None,
    prefetch_depth: int = DEFAULT_PREFETCH_DEPTH,
    trimul_tiles: bool = False,
) -> dict[str, Any]:
    """Benchmark-only ``boltz2_heads.confidence`` avoiding unused ``[samples, N, N, 64]`` host PAE/PDE buffers."""
    mark = probe or (lambda stage, sample: None)
    samples = int(x_pred.shape[0])
    if contact is None:
        contact = boltz2_heads.contact_mass(pred_distogram_logits)
    n = boltz2_heads.bands.size(z)
    host: dict[str, Any] = {key: None for key in boltz2_heads.HOST_KEYS}
    outs: list[dict[str, Any]] = []
    keys: list[str] | None = None
    grid: HostGrid | None = None
    slabs: HostSlabs | None = None
    try:
        if getattr(pairformer, "streamed", False):
            # One host grid holds every sample's confidence pair in turn, matching src/models/boltz2/heads.py:376-380.
            grid = HostGrid(n, boltz2_heads.bands.channels(z), pairformer.dtype, pin=s.device.type == "cuda")
            if trimul_tiles and getattr(pairformer, "backend", "triton") in ("triton", "cute"):
                slabs = HostSlabs(n, boltz2_heads.bands.channels(z), pairformer.dtype, pin=s.device.type == "cuda")
        for sample in range(samples):
            x = x_pred[sample : sample + 1]
            stream = None if grid is None else PairStream(
                grid, s.device, band_rows or n, prefetch_depth=prefetch_depth, slabs=slabs,
            )
            s_c, z_c, mask, pair_mask, d = boltz2_heads.confidence_init(
                params, s_inputs, s, z, x, feats,
                band_rows=band_rows,
                dtype=getattr(pairformer, "dtype", None),
                out=stream,
            )
            mark("init", sample)
            s_c, z_c = pairformer(s_c, z_c, mask, pair_mask)
            mark("pairformer", sample)
            out = boltz2_heads.confidence_heads(
                params, s_c, z_c, x, d, feats,
                contact=contact,
                band_rows=band_rows,
                logits_out={key: _NullLogitsSink() for key in boltz2_heads.HOST_KEYS},
            )
            del s_c, z_c, d, stream
            keys = keys or list(out)
            outs.append(out)
            mark("heads", sample)
    finally:
        if slabs is not None:
            slabs.close()
        if grid is not None:
            grid.close()
    merged = boltz2_heads._concat(outs, keys, host)
    mark("gather", None)
    return merged


@contextlib.contextmanager
def patch_gate104_stage1_runtime(
    model_name: str,
    *,
    layout: OrbitLayout,
    l_orb_dtype: torch.dtype,
    use_cyclic_relsym: bool = False,
    patch_pairformer: bool = True,
    bmm_dtype: torch.dtype | None = None,
    channel_chunk: int = gate103.FAST_TRIMUL_CHANNEL_CHUNK,
    min_blocks: int = MAIN_TRUNK_MIN_BLOCKS,
    l_orb_offload: str = DEFAULT_L_ORB_OFFLOAD,
    l_orb_offload_max_gib: float = DEFAULT_L_ORB_OFFLOAD_MAX_GIB,
    l_orb_prefetch_depth: int = DEFAULT_L_ORB_PREFETCH_DEPTH,
    profile_l_orb_offload: bool = False,
):
    """Non-invasive ``_patched_attrs`` context wiring Gate 103 Orbit Pairformer + Gate 104 Stage 1B Diffusion."""
    eff_offload_mode, eff_offload_max_gib, eff_l_orb_prefetch = validate_l_orb_offload_policy(
        l_orb_offload, l_orb_offload_max_gib, l_orb_prefetch_depth,
    )
    state: dict[str, Any] = {
        "passes_factored": 0,
        "pairformer_s": 0.0,
        "project_expand_s": 0.0,
        "diffusion_static_s": 0.0,
        "diffusion_token_attn_s": 0.0,
        "diffusion_static_calls": 0,
        "diffusion_token_attn_calls": 0,
        "l_orb_dtype": _dtype_label(l_orb_dtype),
        "l_orb_offload_mode": eff_offload_mode,
        "l_orb_offload_max_gib": eff_offload_max_gib,
        "l_orb_prefetch_depth": eff_l_orb_prefetch,
        "l_orb_offloaded": False,
        "l_orb_gib": None,
        "l_orb_host_gib": 0.0,
        "l_orb_gpu_buf_gib": 0.0,
        "l_orb_load_wait_ms": None,
        "l_orb_overlap_telemetry": None,
        "k_orb": int(layout.k_orb),
        "group_type": layout.group_type,
    }
    patches: list[tuple[Any, str, Any]] = []
    active_host_l_orb: list[HostOrbitLogits] = []
    recorder: OffloadEventRecorder | None = (
        OffloadEventRecorder() if (profile_l_orb_offload and torch.cuda.is_available()) else None
    )

    def _close_host_range(start_idx: int = 0) -> None:
        first_exc: BaseException | None = None
        for holder in active_host_l_orb[start_idx:]:
            try:
                holder.close()
            except BaseException as exc:  # pragma: no cover - preserve all remaining cleanups
                if first_exc is None:
                    first_exc = exc
        del active_host_l_orb[start_idx:]
        if first_exc is not None:
            raise first_exc

    if model_name == "af3":
        orig_diff_static = af3_dm.diffusion_static
        orig_diff_tr = af3_dm.diffusion_transformer
        orig_sample_diff = af3_dm.sample_diffusion

        @torch.no_grad()
        def w_af3_static(
            p, batch, embeddings, *, use_conditioning=True, gathers=None, pair_cond=None,
            cache_pair_logits=True, keep_pair_cond=True, band_rows=None, after_pair_cond=None,
            token_bias_projection=None, attention_backend=None, gather_in_bands=False,
            cache_in_bands=False, prefetch_depth=DEFAULT_PREFETCH_DEPTH, cache_dtype=torch.float32,
            host_logits=False, packed_cache=None, **kwargs,
        ):
            if packed_cache is not None or host_logits:
                return orig_diff_static(
                    p, batch, embeddings, use_conditioning=use_conditioning, gathers=gathers,
                    pair_cond=pair_cond, cache_pair_logits=cache_pair_logits, keep_pair_cond=keep_pair_cond,
                    band_rows=band_rows, after_pair_cond=after_pair_cond,
                    token_bias_projection=token_bias_projection, attention_backend=attention_backend,
                    gather_in_bands=gather_in_bands, cache_in_bands=cache_in_bands,
                    prefetch_depth=prefetch_depth, cache_dtype=cache_dtype,
                    host_logits=host_logits, packed_cache=packed_cache, **kwargs,
                )
            dev = batch["pred_dense_atom_mask"].device
            _sync_if_cuda(dev)
            prev_phase = recorder.current if recorder is not None else None
            if recorder is not None:
                recorder.phase("l_orb_static")
            t0 = time.perf_counter()
            try:
                static = af3_diffusion_static_orbit(
                    p, batch, embeddings,
                    layout=layout,
                    l_orb_dtype=l_orb_dtype,
                    use_cyclic_relsym=use_cyclic_relsym,
                    use_conditioning=use_conditioning,
                    gathers=gathers,
                    cache_pair_logits=cache_pair_logits,
                    after_pair_cond=after_pair_cond,
                    token_bias_projection=token_bias_projection,
                    attention_backend=attention_backend,
                    band_rows=band_rows,
                    prefetch_depth=prefetch_depth,
                    l_orb_offload=eff_offload_mode,
                    l_orb_offload_max_gib=eff_offload_max_gib,
                    l_orb_prefetch_depth=eff_l_orb_prefetch,
                )
            finally:
                if recorder is not None:
                    recorder.phase(prev_phase or "other")
            _sync_if_cuda(dev)
            state["diffusion_static_s"] += time.perf_counter() - t0
            state["diffusion_static_calls"] += 1
            if isinstance(static.token_pair_logits, OrbitTokenLogits):
                if static.token_pair_logits.host_l_orb is not None:
                    h_orb = static.token_pair_logits.host_l_orb
                    active_host_l_orb.append(h_orb)
                    state["l_orb_offloaded"] = True
                    state["l_orb_gib"] = round(h_orb.logical_gib, 4)
                    state["l_orb_host_gib"] = round(h_orb.host_gib, 4)
                    state["l_orb_gpu_buf_gib"] = round(h_orb.gpu_buffer_gib, 4)
                elif static.token_pair_logits.l_orb is not None:
                    l_t = static.token_pair_logits.l_orb
                    state["l_orb_offloaded"] = False
                    state["l_orb_gib"] = round(float(l_t.numel() * l_t.element_size()) / GIB, 4)
                    state["l_orb_host_gib"] = 0.0
                    state["l_orb_gpu_buf_gib"] = 0.0
            return static

        @torch.no_grad()
        def w_af3_tr(
            p, act, mask, single_cond, pair_cond, *, num_blocks=af3_dm.NUM_BLOCKS,
            super_block_size=af3_dm.SUPER_BLOCK_SIZE, num_head=16, num_intermediate_factor=2,
            pair_logits=None, pair_act=None, attention_backend=None, token_bias_projection=None,
            query_band_rows=None, pair_logit_blocks=None, packed_logit_blocks=None,
        ):
            if not isinstance(pair_logits, OrbitTokenLogits):
                return orig_diff_tr(
                    p, act, mask, single_cond, pair_cond, num_blocks=num_blocks,
                    super_block_size=super_block_size, num_head=num_head,
                    num_intermediate_factor=num_intermediate_factor, pair_logits=pair_logits,
                    pair_act=pair_act, attention_backend=attention_backend,
                    token_bias_projection=token_bias_projection, query_band_rows=query_band_rows,
                    pair_logit_blocks=pair_logit_blocks, packed_logit_blocks=packed_logit_blocks,
                )
            _sync_if_cuda(act.device)
            prev_phase = recorder.current if recorder is not None else None
            if recorder is not None:
                recorder.phase("l_orb_diffusion")
            t0 = time.perf_counter()
            try:
                out = af3_diffusion_transformer_orbit(
                    p, act, mask, single_cond, pair_logits,
                    num_blocks=num_blocks, super_block_size=super_block_size,
                    num_head=num_head, num_intermediate_factor=num_intermediate_factor,
                    attention_backend=attention_backend,
                )
            finally:
                if recorder is not None:
                    recorder.phase(prev_phase or "other")
            _sync_if_cuda(act.device)
            state["diffusion_token_attn_s"] += time.perf_counter() - t0
            state["diffusion_token_attn_calls"] += 1
            return out

        @torch.no_grad()
        def w_af3_sample_diff(*args, **kwargs):
            # Close HostOrbitLogits created during sample_diffusion before confidence heads run.
            start_idx = len(active_host_l_orb)
            try:
                return orig_sample_diff(*args, **kwargs)
            finally:
                _close_host_range(start_idx)

        patches.extend([
            (af3_dm, "diffusion_static", w_af3_static),
            (af3_dm, "diffusion_transformer", w_af3_tr),
            (af3_dm, "sample_diffusion", w_af3_sample_diff),
        ])
    elif model_name == "boltz2":
        orig_b2_cond = boltz2_dm.diffusion_conditioning
        orig_b2_tr = boltz2_dm.token_transformer

        @torch.no_grad()
        def w_b2_cond(
            params, s_trunk, z_trunk, relative_position_encoding, feats, *,
            mode="store", backend="torch", config=Boltz2Config(), probe=None, band_rows=None,
            packed_cache=None, **kwargs,
        ):
            if packed_cache is not None:
                return orig_b2_cond(
                    params, s_trunk, z_trunk, relative_position_encoding, feats,
                    mode=mode, backend=backend, config=config, probe=probe, band_rows=band_rows,
                    packed_cache=packed_cache, **kwargs,
                )
            dev = s_trunk.device
            _sync_if_cuda(dev)
            prev_phase = recorder.current if recorder is not None else None
            if recorder is not None:
                recorder.phase("l_orb_static")
            t0 = time.perf_counter()
            try:
                cond = boltz2_diffusion_conditioning_orbit(
                    params, s_trunk, z_trunk, relative_position_encoding, feats,
                    layout=layout, l_orb_dtype=l_orb_dtype, use_cyclic_relsym=use_cyclic_relsym,
                    mode=mode, backend=backend, config=config, probe=probe, band_rows=band_rows,
                    l_orb_offload=eff_offload_mode,
                    l_orb_offload_max_gib=eff_offload_max_gib,
                    l_orb_prefetch_depth=eff_l_orb_prefetch,
                )
            finally:
                if recorder is not None:
                    recorder.phase(prev_phase or "other")
            _sync_if_cuda(dev)
            state["diffusion_static_s"] += time.perf_counter() - t0
            state["diffusion_static_calls"] += 1
            if cond.host_l_orb is not None:
                active_host_l_orb.append(cond.host_l_orb)
                state["l_orb_offloaded"] = True
                state["l_orb_gib"] = round(cond.host_l_orb.logical_gib, 4)
                state["l_orb_host_gib"] = round(cond.host_l_orb.host_gib, 4)
                state["l_orb_gpu_buf_gib"] = round(cond.host_l_orb.gpu_buffer_gib, 4)
            elif cond.l_orb is not None:
                state["l_orb_offloaded"] = False
                state["l_orb_gib"] = round(float(cond.l_orb.numel() * cond.l_orb.element_size()) / GIB, 4)
                state["l_orb_host_gib"] = 0.0
                state["l_orb_gpu_buf_gib"] = 0.0
            return cond

        @torch.no_grad()
        def w_b2_tr(p, a, s, cond, mask, *, multiplicity, packed_logit_blocks=None):
            if not isinstance(cond, OrbitDiffusionConditioning):
                return orig_b2_tr(p, a, s, cond, mask, multiplicity=multiplicity, packed_logit_blocks=packed_logit_blocks)
            _sync_if_cuda(a.device)
            prev_phase = recorder.current if recorder is not None else None
            if recorder is not None:
                recorder.phase("l_orb_diffusion")
            t0 = time.perf_counter()
            try:
                out = boltz2_token_transformer_orbit(p, a, s, cond, mask, multiplicity=multiplicity)
            finally:
                if recorder is not None:
                    recorder.phase(prev_phase or "other")
            _sync_if_cuda(a.device)
            state["diffusion_token_attn_s"] += time.perf_counter() - t0
            state["diffusion_token_attn_calls"] += 1
            return out

        patches.extend([
            (boltz2_dm, "diffusion_conditioning", w_b2_cond),
            (boltz2_dm, "token_transformer", w_b2_tr),
            (boltz2_heads, "confidence", _boltz2_confidence_no_host_logits),
        ])
    else:
        raise ValueError(f"unsupported model {model_name!r}; expected 'af3' or 'boltz2'")

    if use_cyclic_relsym:
        patches.extend(_cyclic_relsym_patches_g104(model_name, layout))

    if patch_pairformer:
        pf_ctx = gate103.patch_gate103_orbit_runtime(
            model_name,
            layout=layout.as_cyclic_layout(),
            bmm_dtype=bmm_dtype,
            channel_chunk=channel_chunk,
            use_cyclic_relsym=False,  # handled above uniformly for both M=2 and M>=3
            min_blocks=min_blocks,
        )
    else:
        pf_ctx = contextlib.nullcontext({})

    prev_recorder = set_offload_recorder(recorder) if recorder is not None else None
    try:
        with pf_ctx as pf_state, _patched_attrs(patches):
            try:
                yield state
            finally:
                if isinstance(pf_state, Mapping):
                    state["passes_factored"] = int(pf_state.get("passes_factored", 0))
                    state["pairformer_s"] = float(pf_state.get("pairformer_s", 0.0))
                    state["project_expand_s"] = float(pf_state.get("project_expand_s", 0.0))
                _close_host_range(0)
    finally:
        if recorder is not None:
            try:
                torch.cuda.synchronize()
                diff_tel = summarize_l_orb_offload_events(recorder, phase="l_orb_diffusion")
                stat_tel = summarize_l_orb_offload_events(recorder, phase="l_orb_static")
                state["l_orb_load_wait_ms"] = diff_tel["load_wait_ms"]
                state["l_orb_overlap_telemetry"] = {"diffusion": diff_tel, "static": stat_tel}
            finally:
                set_offload_recorder(prev_recorder)


# ------------------------------------------------------------------ Stage 0: Stoichiometry Scan + 1-Pass Sub-Phase Profiler


class _ExclusiveSubPhaseTimer:
    """Nesting-aware synchronized timer tracking exclusive seconds and call counts per sub-phase."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.exclusive_s: dict[str, float] = defaultdict(float)
        self.calls: dict[str, int] = defaultdict(int)
        self._stack: list[list[Any]] = []

    @contextlib.contextmanager
    def measure(self, label: str):
        if self._stack and self._stack[-1][0] == label:
            yield
            return
        _sync_if_cuda(self.device)
        frame = [label, time.perf_counter(), 0.0]
        self._stack.append(frame)
        try:
            yield
        finally:
            _sync_if_cuda(self.device)
            dt = time.perf_counter() - frame[1]
            self._stack.pop()
            self.exclusive_s[label] += max(0.0, dt - frame[2])
            self.calls[label] += 1
            if self._stack:
                self._stack[-1][2] += dt

    def summary(self) -> dict[str, dict[str, Any]]:
        tot = sum(self.exclusive_s.values())
        return {
            label: {
                "seconds": round(secs, 4),
                "calls": int(self.calls[label]),
                "share_pct": round((100.0 * secs / tot) if tot > 0.0 else 0.0, 2),
            }
            for label, secs in sorted(self.exclusive_s.items(), key=lambda kv: kv[1], reverse=True)
        }


def _wrap_timed(fn: Any, timer: _ExclusiveSubPhaseTimer, label: str):
    def wrapped(*args, **kwargs):
        with timer.measure(label):
            return fn(*args, **kwargs)
    return wrapped


def inspect_batch_symmetry(model_name: str, batch: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    """Zero-cost CPU inspection of stoichiometry, copy lengths, atoms, templates, MSA, and bond symmetry."""
    cpu = torch.device("cpu")
    if model_name == "af3":
        seq_mask = batch["seq_mask"].to(torch.bool).cpu()
        n_pad = int(seq_mask.shape[0])
        valid_idx = torch.nonzero(seq_mask, as_tuple=False).squeeze(-1)
        asym = batch["asym_id"].cpu()[valid_idx]
        ent = batch["entity_id"].cpu()[valid_idx]
        sym = batch["sym_id"].cpu()[valid_idx]
    else:
        tok_mask = batch["token_pad_mask"][0].to(torch.bool).cpu()
        n_pad = int(tok_mask.shape[0])
        valid_idx = torch.nonzero(tok_mask, as_tuple=False).squeeze(-1)
        asym = batch["asym_id"][0].cpu()[valid_idx]
        ent = batch["entity_id"][0].cpu()[valid_idx]
        sym = batch["sym_id"][0].cpu()[valid_idx]

    stoich = detect_stoichiometry_gcd(asym, ent, sym)
    layout = build_orbit_layout(asym, ent, sym, valid_idx, n_pad, device=cpu, use_cyclic_m2=False)
    m_gcd = int(stoich["m_gcd"])

    info: dict[str, Any] = {
        **stoich,
        "n_pad": n_pad,
        "unit_len": int(layout.unit_len) if layout is not None else int(stoich["valid_tokens"]),
        "default_group": layout.group_type if layout is not None else "c1",
        "default_k_orb": int(layout.k_orb) if layout is not None else 1,
    }

    if model_name == "af3":
        atoms_real = int(batch["pred_dense_atom_mask"].to(torch.bool).sum().item()) if "pred_dense_atom_mask" in batch else 0
        info["real_atoms"] = atoms_real
        info["atoms_per_copy_mod32"] = int((atoms_real // m_gcd) % 32) if (m_gcd >= 2 and atoms_real % m_gcd == 0) else None
        if "msa" in batch and "msa_mask" in batch:
            msa_m = batch["msa_mask"].to(torch.bool).cpu()
            info["msa_rows_total"] = int(msa_m.shape[0])
            info["msa_rows_active"] = int(msa_m.any(dim=-1).sum().item())
        if "template_atom_mask" in batch:
            tmask = batch["template_atom_mask"].to(torch.bool).cpu()
            info["template_slots"] = int(tmask.shape[0])
            info["template_active_atoms"] = int(tmask.sum().item())
            slots_eq = tmask.shape[0] <= 1 or all(torch.equal(tmask[0], tmask[i]) for i in range(1, int(tmask.shape[0])))
            if slots_eq and "template_aatype" in batch:
                taa_all = batch["template_aatype"].cpu()
                slots_eq = all(torch.equal(taa_all[0], taa_all[i]) for i in range(1, int(taa_all.shape[0])))
            if slots_eq and "template_atom_positions" in batch:
                tpos_all = batch["template_atom_positions"].cpu().float() * tmask[..., None].float()
                slots_eq = all(torch.allclose(tpos_all[0], tpos_all[i], atol=1e-4, rtol=1e-4) for i in range(1, int(tpos_all.shape[0])))
            info["template_slots_identical"] = bool(slots_eq)
            if layout is not None and "template_aatype" in batch:
                u_idx_cpu = layout.unit_idx.cpu()
                taa = batch["template_aatype"].cpu()  # [T, N_pad]
                taa_inv = all(torch.equal(taa[:, u_idx_cpu[0]], taa[:, u_idx_cpu[u]]) for u in range(1, layout.m))
                tmask_inv = all(torch.equal(tmask[:, u_idx_cpu[0]], tmask[:, u_idx_cpu[u]]) for u in range(1, layout.m))
                tpos_inv = True
                if "template_atom_positions" in batch:
                    tpos = batch["template_atom_positions"].cpu().float() * tmask[..., None].float()
                    tpos_inv = all(
                        torch.allclose(tpos[:, u_idx_cpu[0]], tpos[:, u_idx_cpu[u]], atol=1e-4, rtol=1e-4)
                        for u in range(1, layout.m)
                    )
                info["template_aatype_copy_invariant"] = bool(taa_inv)
                info["template_atom_mask_copy_invariant"] = bool(tmask_inv)
                info["template_atom_positions_copy_invariant"] = bool(tpos_inv)
                info["template_copy_invariant"] = bool(taa_inv and tmask_inv and tpos_inv)
        has_af3_bonds = (
            "tokens_to_polymer_ligand_bonds:gather_idxs" in batch
            and "tokens_to_ligand_ligand_bonds:gather_idxs" in batch
        )
        if has_af3_bonds:
            try:
                cm = af3_features.contact_matrix(batch, n_pad).cpu()
                info["bond_entries"] = int((cm > 0).sum().item())
                if layout is not None:
                    u_idx = layout.unit_idx.cpu()
                    sym_ok = True
                    for h in range(layout.m):
                        ref_blk = cm[u_idx[0]][:, u_idx[h]]
                        for u in range(1, layout.m):
                            if not torch.equal(ref_blk, cm[u_idx[u]][:, u_idx[(u + h) % layout.m]]):
                                sym_ok = False
                                break
                        if not sym_ok:
                            break
                    info["bonds_cyclic_invariant"] = sym_ok
            except Exception as exc:
                info["bond_check_error"] = str(exc)
    else:
        atoms_real = int(batch["atom_pad_mask"][0].to(torch.bool).sum().item()) if "atom_pad_mask" in batch else 0
        info["real_atoms"] = atoms_real
        info["atoms_per_copy_mod32"] = int((atoms_real // m_gcd) % 32) if (m_gcd >= 2 and atoms_real % m_gcd == 0) else None
        if "msa" in batch and "msa_mask" in batch:
            msa_m = batch["msa_mask"][0].to(torch.bool).cpu()
            info["msa_rows_total"] = int(msa_m.shape[0])
            info["msa_rows_active"] = int(msa_m.any(dim=-1).sum().item())
        info["has_template"] = bool(boltz2_embedders.has_template(batch)) if "template_mask" in batch else False
        if "token_bond_edges" in batch:
            edges = batch["token_bond_edges"][0].cpu()
            info["bond_edges"] = int(edges.shape[0])
            if layout is not None:
                cm_b2 = torch.zeros((n_pad, n_pad), dtype=torch.bool)
                if edges.shape[0] > 0:
                    cm_b2[edges[:, 0].long(), edges[:, 1].long()] = True
                u_idx = layout.unit_idx.cpu()
                info["bonds_cyclic_invariant"] = all(
                    torch.equal(cm_b2[u_idx[0]][:, u_idx[h]], cm_b2[u_idx[u]][:, u_idx[(u + h) % layout.m]])
                    for h in range(layout.m)
                    for u in range(1, layout.m)
                )
        elif "token_bonds" in batch:
            tb = (batch["token_bonds"][0].cpu() > 0).squeeze(-1)
            info["bond_entries"] = int(tb.sum().item())
            if layout is not None and tb.ndim == 2:
                u_idx = layout.unit_idx.cpu()
                info["bonds_cyclic_invariant"] = all(
                    torch.equal(tb[u_idx[0]][:, u_idx[h]], tb[u_idx[u]][:, u_idx[(u + h) % layout.m]])
                    for h in range(layout.m)
                    for u in range(1, layout.m)
                )
    return info


@contextlib.contextmanager
def _patch_stage0_profiler(model_name: str, timer: _ExclusiveSubPhaseTimer):
    """Attach lightweight non-invasive sub-phase timers to unmodified AF3 or Boltz-2 code."""
    patches: list[tuple[Any, str, Any]] = []
    if model_name == "af3":
        orig_gpu_pf = trunk_gpu.pairformer_stack
        orig_host_pf = trunk_host.pairformer_stack

        def t_gpu_pf(blocks, *args, **kwargs):
            lbl = "pairformer" if len(blocks) >= MAIN_TRUNK_MIN_BLOCKS else "heads"
            with timer.measure(lbl):
                return orig_gpu_pf(blocks, *args, **kwargs)

        def t_host_pf(blocks, *args, **kwargs):
            lbl = "pairformer" if len(blocks) >= MAIN_TRUNK_MIN_BLOCKS else "heads"
            with timer.measure(lbl):
                return orig_host_pf(blocks, *args, **kwargs)

        patches.extend([
            (af3_model_mod, "create_target_feat_embedding", _wrap_timed(af3_model_mod.create_target_feat_embedding, timer, "embed")),
            (af3_evo, "seq_pair_embedding", _wrap_timed(af3_evo.seq_pair_embedding, timer, "embed")),
            (af3_evo, "embed_prev_pair", _wrap_timed(af3_evo.embed_prev_pair, timer, "embed")),
            (af3_evo, "embed_relative_encoding", _wrap_timed(af3_evo.embed_relative_encoding, timer, "embed")),
            (af3_evo, "embed_bonds", _wrap_timed(af3_evo.embed_bonds, timer, "embed")),
            (af3_evo, "embed_pair_to_host", _wrap_timed(af3_evo.embed_pair_to_host, timer, "embed")),
            (af3_evo, "embed_single", _wrap_timed(af3_evo.embed_single, timer, "embed")),
            (af3_evo, "embed_template_pair", _wrap_timed(af3_evo.embed_template_pair, timer, "templates")),
            (af3_evo, "embed_process_msa", _wrap_timed(af3_evo.embed_process_msa, timer, "msa_stack")),
            (trunk_gpu, "pairformer_stack", t_gpu_pf),
            (trunk_host, "pairformer_stack", t_host_pf),
            (af3_dm, "diffusion_static", _wrap_timed(af3_dm.diffusion_static, timer, "diff_static")),
            (af3_dm, "diffusion_transformer", _wrap_timed(af3_dm.diffusion_transformer, timer, "diff_token_attn")),
            (af3_dm, "atom_cross_att_encoder", _wrap_timed(af3_dm.atom_cross_att_encoder, timer, "diff_atom_enc_dec")),
            (af3_dm, "atom_cross_att_decoder", _wrap_timed(af3_dm.atom_cross_att_decoder, timer, "diff_atom_enc_dec")),
            (af3_heads, "confidence_head", _wrap_timed(af3_heads.confidence_head, timer, "heads")),
            (af3_heads, "distogram_head", _wrap_timed(af3_heads.distogram_head, timer, "heads")),
        ])
    else:
        orig_pf = boltz2_trunk.pairformer
        orig_spf = boltz2_trunk.streamed_pairformer

        def t_b2_pf(*args, num_blocks=64, **kwargs):
            lbl = "pairformer" if int(num_blocks) >= MAIN_TRUNK_MIN_BLOCKS else "heads"
            with timer.measure(lbl):
                return orig_pf(*args, num_blocks=num_blocks, **kwargs)

        def t_b2_spf(*args, num_blocks=64, **kwargs):
            lbl = "pairformer" if int(num_blocks) >= MAIN_TRUNK_MIN_BLOCKS else "heads"
            with timer.measure(lbl):
                return orig_spf(*args, num_blocks=num_blocks, **kwargs)

        # Time coarse outer embed/recycle entrypoints (avoiding per-band recycle_rows GPU sync stalls).
        patches.extend([
            (boltz2_embedders, "input_embedding", _wrap_timed(boltz2_embedders.input_embedding, timer, "embed")),
            (boltz2_embedders.PairInit, "whole", _wrap_timed(boltz2_embedders.PairInit.whole, timer, "embed")),
            (boltz2_embedders, "recycle", _wrap_timed(boltz2_embedders.recycle, timer, "embed")),
            (boltz2_embedders, "recycle_single", _wrap_timed(boltz2_embedders.recycle_single, timer, "embed")),
            (boltz2_trunk, "template_module", _wrap_timed(boltz2_trunk.template_module, timer, "templates")),
            (boltz2_trunk, "msa_module", _wrap_timed(boltz2_trunk.msa_module, timer, "msa_stack")),
            (boltz2_trunk, "pairformer", t_b2_pf),
            (boltz2_trunk, "streamed_pairformer", t_b2_spf),
            (boltz2_dm, "diffusion_conditioning", _wrap_timed(boltz2_dm.diffusion_conditioning, timer, "diff_static")),
            (boltz2_dm, "token_transformer", _wrap_timed(boltz2_dm.token_transformer, timer, "diff_token_attn")),
            (boltz2_dm, "atom_attention_encoder", _wrap_timed(boltz2_dm.atom_attention_encoder, timer, "diff_atom_enc_dec")),
            (boltz2_dm, "atom_attention_decoder", _wrap_timed(boltz2_dm.atom_attention_decoder, timer, "diff_atom_enc_dec")),
            (boltz2_model, "_distogram", _wrap_timed(boltz2_model._distogram, timer, "heads")),
            (boltz2_heads, "confidence", _wrap_timed(boltz2_heads.confidence, timer, "heads")),
        ])

    with _patched_attrs(patches):
        yield


def _render_stage0_markdown(doc: Mapping[str, Any]) -> str:
    lines = [
        "# Gate 104 Stage 0 — Stoichiometry Scan & 1-Pass Sub-Phase Profile",
        "",
        f"- **Commit:** `{doc.get('commit')}`",
        f"- **Host / GPU:** `{doc.get('hostname')}` / `{doc.get('gpu_name')}`",
        "",
        "## Part 1 — Stoichiometry, Template, MSA, and Bond Symmetry Scan",
        "",
        "| Case | Model | Status | Valid / Pad | M_gcd | Uniform Len | Unit L | Group / K_orb | Copies | Templates | MSA Active/Total |",
        "| :--- | :--- | :--- | ---: | ---: | :---: | ---: | :--- | :--- | :--- | :--- |",
    ]
    for row in doc.get("stoichiometry_scan") or []:
        if row.get("status") != "found":
            lines.append(f"| `{row.get('case')}` | `{row.get('model', '—')}` | `{row.get('status')}` | — | — | — | — | — | — | — | — |")
            continue
        t_str = (
            f"slots={row.get('template_slots')} active={row.get('template_active_atoms')} inv={row.get('template_copy_invariant')}"
            if row.get("model") == "af3"
            else f"has={row.get('has_template')}"
        )
        m_str = f"{row.get('msa_rows_active', '—')}/{row.get('msa_rows_total', '—')}"
        lines.append(
            f"| `{row['case']}` | `{row['model']}` | `found` | `{row.get('valid_tokens')}/{row.get('n_pad')}` | "
            f"{row.get('m_gcd')} | `{row.get('uniform_lengths')}` | {row.get('unit_len')} | "
            f"`{row.get('default_group')}/{row.get('default_k_orb')}` | `{row.get('entity_copy_counts')}` | "
            f"`{t_str}` | `{m_str}` |"
        )

    lines.extend([
        "",
        "## Part 2 — 1-Pass GPU Sub-Phase Profile",
        "",
        "| Case | Model | Status | Recycles / Samples / Steps | embed (s) | templates (s) | msa_stack (s) | pairformer (s) | diff_static (s) | diff_token_attn (s) | diff_atom_enc_dec (s) | heads (s) | Peak Alloc (GiB) |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for prof in doc.get("gpu_profiles") or []:
        sp = prof.get("sub_phases") or {}

        def _s(k: str) -> str:
            v = (sp.get(k) or {}).get("seconds")
            return "—" if v is None else f"{float(v):.2f}"

        cfg_str = f"{prof.get('recycles')}/{prof.get('samples')}/{prof.get('steps')}"
        pk = prof.get("whole_peak_allocated_gib")
        pk_str = "—" if pk is None else f"{float(pk):.2f}"
        lines.append(
            f"| `{prof['case']}` | `{prof['model']}` | `{prof['status']}` | `{cfg_str}` | "
            f"{_s('embed')} | {_s('templates')} | {_s('msa_stack')} | {_s('pairformer')} | "
            f"{_s('diff_static')} | {_s('diff_token_attn')} | {_s('diff_atom_enc_dec')} | {_s('heads')} | {pk_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_stage_profile_s0(args: argparse.Namespace) -> dict[str, Any]:
    """Run Stage 0 stoichiometry scan across prepared cases + 1-pass GPU sub-phase profiler."""
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    prepared_dir = Path(args.prepared_dir)
    scan_cases = _split_items(args.scan_cases)
    models = gate83.validate_models(_split_items(args.models))

    # Part 1: Zero-cost CPU stoichiometry scan (gracefully skipping missing cases).
    stoich_rows: list[dict[str, Any]] = []
    found_specs: dict[str, bench_driver.CaseSpec] = {}
    for cname in scan_cases:
        try:
            spec = gate79.discover_cases_multi_root(prepared_dir, [cname])[0]
        except FileNotFoundError:
            stoich_rows.append({"case": cname, "model": "all", "status": "missing"})
            continue
        found_specs[cname] = spec
        for m_name in models:
            bpath = spec.batch_for(m_name)
            if bpath is None or not bpath.is_file():
                stoich_rows.append({"case": cname, "model": m_name, "status": "missing_batch"})
                continue
            batch_cpu, _toks, _ = e2e_driver._load_batch_from_path(m_name, bpath, torch.device("cpu"))
            meta = inspect_batch_symmetry(m_name, batch_cpu)
            stoich_rows.append({"case": cname, "model": m_name, "status": "found", "batch_path": str(bpath), **meta})
            del batch_cpu
            gc.collect()

    # Part 2: 1-pass GPU sub-phase profiler on --cases (e.g., 8k_8vb4).
    gpu_profiles: list[dict[str, Any]] = []
    gpu_name = "cpu"
    if not args.skip_gpu_profile:
        device = torch.device(args.device)
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("Stage 0 GPU profile requested on CUDA, but CUDA is unavailable")
            gpu_name = torch.cuda.get_device_name(device)
        prof_cases = _split_items(args.cases)
        for cname in prof_cases:
            spec = found_specs.get(cname)
            if spec is None:
                try:
                    spec = gate79.discover_cases_multi_root(prepared_dir, [cname])[0]
                except FileNotFoundError:
                    gpu_profiles.append({"case": cname, "model": "all", "status": "missing"})
                    continue
            for m_name in models:
                bpath = spec.batch_for(m_name)
                if bpath is None or not bpath.is_file():
                    gpu_profiles.append({"case": cname, "model": m_name, "status": "missing_batch"})
                    continue
                wpath = e2e_driver._resolve_weights_path(m_name, Path(args.weights) if args.weights else None)
                assert wpath is not None
                ns = argparse.Namespace(
                    model=m_name, weights=args.weights, backend=args.backend,
                    seed=int(args.seed), band_rows=int(args.band_rows), trimul_band=int(args.trimul_band),
                )
                params, config = e2e_driver._load_model_params(ns, device, wpath)
                batch, tokens_actual, _ = e2e_driver._load_batch_from_path(m_name, bpath, device)
                tracker = e2e_driver._PhaseTracker(device)
                timer = _ExclusiveSubPhaseTimer(device)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                tracker.start_run()
                status = "fit"
                err_msg: str | None = None
                try:
                    with _patch_stage0_profiler(m_name, timer):
                        if int(tokens_actual) >= 6000:
                            gate103._run_bf16_offload_forward(
                                m_name, params, config, batch, ns,
                                recycles=int(args.profile_recycles),
                                steps=int(args.profile_steps),
                                samples=int(args.profile_samples),
                                tracker=tracker,
                            )
                        else:
                            gate79._run_fold_forward(
                                m_name, params, config, batch, ns,
                                recycles=int(args.profile_recycles),
                                steps=int(args.profile_steps),
                                samples=int(args.profile_samples),
                                tracker=tracker,
                            )
                except torch.OutOfMemoryError as exc:
                    status = "oom"
                    err_msg = str(exc).splitlines()[0]
                wall_s = float(tracker.wall_seconds())
                sub_summary = timer.summary()
                phases_dict = {k: dict(v) for k, v in tracker.phases.items()}
                trunk_phase_s = gate103._phase_metric(phases_dict, ("embedding", "trunk"), "seconds")
                attr_trunk_s = sum(
                    float((sub_summary.get(k) or {}).get("seconds") or 0.0)
                    for k in ("embed", "templates", "msa_stack", "pairformer")
                )
                trunk_unattr_s = round(max(0.0, float(trunk_phase_s) - attr_trunk_s), 4) if trunk_phase_s is not None else None
                gpu_profiles.append({
                    "case": cname,
                    "model": m_name,
                    "status": status,
                    "error": err_msg,
                    "tokens": int(tokens_actual),
                    "recycles": int(args.profile_recycles),
                    "samples": int(args.profile_samples),
                    "steps": int(args.profile_steps),
                    "wall_s": round(wall_s, 4),
                    "whole_peak_allocated_gib": tracker.max_peak("peak_allocated_gib"),
                    "whole_peak_reserved_gib": tracker.max_peak("peak_reserved_gib"),
                    "trunk_unattributed_embed_recycle_s": trunk_unattr_s,
                    "sub_phases": sub_summary,
                    "phases": phases_dict,
                })
                del params, config, batch
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    doc = {
        "gate": "gate104_stage0_profile",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "gpu_name": gpu_name,
        "allocator": allocator_in_effect(),
        "stoichiometry_scan": stoich_rows,
        "gpu_profiles": gpu_profiles,
    }
    bench_driver._write_json_atomic(out_dir / "gate104_stage0_profile.json", doc)
    (out_dir / "gate104_stage0_profile.md").write_text(_render_stage0_markdown(doc), encoding="utf-8")
    return doc


# ------------------------------------------------------------------ Stage: worker_l4 / bench_l4 (Stage 1B E2E)


def _run_gate104_fold_forward(
    model_name: str,
    arm_name: str,
    params: Any,
    config: Any,
    batch: Mapping[str, torch.Tensor],
    ns: argparse.Namespace,
    *,
    tokens_actual: int,
    recycles: int,
    steps: int,
    samples: int,
    tracker: e2e_driver._PhaseTracker,
    af3_l_orb_dtype: torch.dtype,
) -> dict[str, Any]:
    """Run one Gate 104 E2E arm with paired RNG draws and ``_PhaseTracker`` hooks."""
    if arm_name == "ctrl_bf16":
        return gate79._run_fold_forward(
            model_name, params, config, batch, ns,
            recycles=recycles, steps=steps, samples=samples, tracker=tracker,
        )
    if arm_name == "ctrl_bf16_offload":
        return gate103._run_bf16_offload_forward(
            model_name, params, config, batch, ns,
            recycles=recycles, steps=steps, samples=samples, tracker=tracker,
        )
    if arm_name in GATE103_ARMS:
        out, _ = gate103._run_gate103_fold_forward(
            model_name, arm_name, params, config, batch, ns,
            tokens_actual=tokens_actual, recycles=recycles, steps=steps, samples=samples, tracker=tracker,
        )
        return out
    if arm_name in STAGE1_DIFF_ARMS:
        if model_name == "af3":
            policy = FastPolicy(
                backend=ns.backend,
                dtype=torch.bfloat16,
                band_rows=int(ns.band_rows),
                trimul_band_rows=int(ns.trimul_band),
            )
            af3_model = AF3Model(params, config, AF3PrecisionPolicy("official"), fast_policy=policy, offload_whole_trunk=False)
            gen = torch.Generator(device="cpu").manual_seed(int(ns.seed))
            sampling: dict[str, Any] = {
                "num_steps": steps,
                "num_samples": samples,
                "attention_backend": ns.backend,
                "token_bias_projection": "triton",
                "band_rows": int(ns.band_rows),
                "offload_whole": True,
                "cache_dtype": af3_l_orb_dtype,
                "generator": gen,
            }
            return af3_model._forward(
                batch, num_recycles=recycles, generator=gen, sampling=sampling, on_phase=tracker.mark,
            )
        # Boltz-2 Stage 1B: >= 6k uses plain-BF16 PairStream pre/post-Pairformer so FP32 z_init fits,
        # while Stage 1B factored diffusion_conditioning builds exact FP32 L_orb (8.13 GiB) and unlocks 80 GB H100!
        if int(tokens_actual) >= 6000:
            return gate103._run_bf16_offload_forward(
                model_name, params, config, batch, ns,
                recycles=recycles, steps=steps, samples=samples, tracker=tracker,
            )
        return gate79._run_fold_forward(
            model_name, params, config, batch, ns,
            recycles=recycles, steps=steps, samples=samples, tracker=tracker,
        )
    raise ValueError(f"unsupported Gate 104 arm {arm_name!r}; expected one of {VALID_ARMS}")


def _resume_matches_g104(
    status_path: Path,
    record_path: Path,
    *,
    arm_name: str,
    seed: int,
    samples: int,
    steps: int,
    bmm_dtype_label: str | None,
    l_orb_dtype_label: str | None,
    l_orb_offload: str = DEFAULT_L_ORB_OFFLOAD,
    l_orb_offload_max_gib: float = DEFAULT_L_ORB_OFFLOAD_MAX_GIB,
    l_orb_prefetch_depth: int = DEFAULT_L_ORB_PREFETCH_DEPTH,
) -> bool:
    if not (status_path.is_file() and record_path.is_file()):
        return False
    st = json.loads(status_path.read_text(encoding="utf-8"))
    rec = json.loads(record_path.read_text(encoding="utf-8"))
    return (
        st.get("status") == "fit"
        and st.get("arm") == arm_name
        and rec.get("status") == "fit"
        and rec.get("gate104_arm") == arm_name
        and rec.get("seed") == int(seed)
        and rec.get("samples") == int(samples)
        and rec.get("steps") == int(steps)
        and rec.get("bmm_dtype") == bmm_dtype_label
        and rec.get("l_orb_dtype") == l_orb_dtype_label
        and rec.get("l_orb_offload_mode", DEFAULT_L_ORB_OFFLOAD) == str(l_orb_offload)
        and float(rec.get("l_orb_offload_max_gib", DEFAULT_L_ORB_OFFLOAD_MAX_GIB)) == float(l_orb_offload_max_gib)
        and int(rec.get("l_orb_prefetch_depth", DEFAULT_L_ORB_PREFETCH_DEPTH)) == int(l_orb_prefetch_depth)
        and bool((rec.get("structures") or {}).get("structure_root"))
    )


def _run_worker_l4(args: argparse.Namespace) -> int:
    model_name = args.worker_model
    arm_name = args.worker_arm
    if arm_name not in VALID_ARMS:
        raise ValueError(f"unknown Gate 104 arm {arm_name!r}; expected one of {VALID_ARMS}")
    dir_arm = gate83._dir_arm_label(arm_name)
    device = torch.device(args.device)
    cell_dir = Path(args.worker_cell_dir)
    cell_dir.mkdir(parents=True, exist_ok=True)
    status_path = cell_dir / "status.json"
    record_path = cell_dir / "record.json"

    bmm_dt = gate103._parse_bmm_dtype(args.bmm_dtype)
    bmm_dtype_label: str | None = None if arm_name in BASELINE_ARMS else gate103._dtype_label(bmm_dt or torch.bfloat16)
    af3_l_orb_dt = _parse_l_orb_dtype(args.af3_l_orb_dtype)
    b2_l_orb_dt = _parse_l_orb_dtype(args.boltz2_l_orb_dtype)
    eff_l_orb_dt = af3_l_orb_dt if model_name == "af3" else b2_l_orb_dt
    l_orb_dtype_label = _dtype_label(eff_l_orb_dt) if arm_name in STAGE1_DIFF_ARMS else None

    if args.resume and _resume_matches_g104(
        status_path, record_path,
        arm_name=arm_name, seed=int(args.seed), samples=int(args.samples), steps=int(args.steps),
        bmm_dtype_label=bmm_dtype_label, l_orb_dtype_label=l_orb_dtype_label,
        l_orb_offload=str(args.l_orb_offload),
        l_orb_offload_max_gib=float(args.l_orb_offload_max_gib),
        l_orb_prefetch_depth=int(args.l_orb_prefetch_depth),
    ):
        print(f"[Gate104] RESUME hit {model_name}/{arm_name}/{args.worker_case}", flush=True)
        return 0

    wpath = e2e_driver._resolve_weights_path(model_name, Path(args.weights) if args.weights else None)
    assert wpath is not None
    ns = argparse.Namespace(
        model=model_name, weights=args.weights, backend=args.backend,
        seed=int(args.seed), band_rows=int(args.band_rows), trimul_band=int(args.trimul_band),
    )
    params, config = e2e_driver._load_model_params(ns, device, wpath)
    batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, Path(args.worker_batch), device)

    use_cyclic = arm_name in CYCLIC_ARMS
    layout = build_orbit_layout_from_batch(model_name, batch, device=device, use_cyclic_relsym=use_cyclic)
    if arm_name in ORBIT_TRUNK_ARMS and layout is None:
        raise ValueError(f"case {args.worker_case} has M_gcd < 2 (no symmetry layout for {arm_name})")

    pdb_id = args.worker_pdb_id or (args.worker_case.split("_")[-1].upper() if args.worker_case else None)
    case_spec = bench_driver.CaseSpec(
        name=args.worker_case,
        pdb_id=pdb_id,
        tokens=int(args.worker_tokens) if int(args.worker_tokens) > 0 else int(tokens_actual),
        case_dir=Path(args.worker_batch).parent,
        af3_batch=Path(args.worker_batch) if model_name == "af3" else None,
        boltz2_batch=Path(args.worker_batch) if model_name == "boltz2" else None,
        openfold3_batch=None,
        reference_cif=Path(args.worker_ref_cif) if args.worker_ref_cif else None,
        fold_input=Path(args.worker_fold_input) if args.worker_fold_input else None,
    )
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    allocator = allocator_in_effect()
    commit = e2e_driver._git_commit()

    tracker = e2e_driver._PhaseTracker(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    tracker.start_run()

    if arm_name in STAGE1_DIFF_ARMS:
        assert layout is not None
        ctx = patch_gate104_stage1_runtime(
            model_name,
            layout=layout,
            l_orb_dtype=eff_l_orb_dt,
            use_cyclic_relsym=use_cyclic,
            patch_pairformer=True,
            bmm_dtype=bmm_dt,
            channel_chunk=int(args.channel_chunk),
            l_orb_offload=str(args.l_orb_offload),
            l_orb_offload_max_gib=float(args.l_orb_offload_max_gib),
            l_orb_prefetch_depth=int(args.l_orb_prefetch_depth),
        )
    elif arm_name in GATE103_ARMS:
        assert layout is not None
        ctx = gate103.patch_gate103_orbit_runtime(
            model_name,
            layout=layout.as_cyclic_layout(),
            bmm_dtype=bmm_dt,
            channel_chunk=int(args.channel_chunk),
            use_cyclic_relsym=use_cyclic,
        )
    else:
        ctx = gate103._timer_only_pairformer_runtime()

    try:
        with ctx as pstate:
            out = _run_gate104_fold_forward(
                model_name, arm_name, params, config, batch, ns,
                tokens_actual=int(tokens_actual),
                recycles=int(args.recycles), steps=int(args.steps), samples=int(args.samples),
                tracker=tracker, af3_l_orb_dtype=af3_l_orb_dt,
            )
    except torch.OutOfMemoryError as exc:
        err_line = str(exc).splitlines()[0] if str(exc) else "CUDA out of memory"
        wall_s = float(tracker.wall_seconds())
        phases = {k: dict(v) for k, v in tracker.phases.items()}
        whole_alloc = tracker.max_peak("peak_allocated_gib")
        whole_res = tracker.max_peak("peak_reserved_gib")
        if device.type == "cuda":
            whole_alloc = max(whole_alloc or 0.0, round(float(torch.cuda.max_memory_allocated(device)) / GIB, 6))
            whole_res = max(whole_res or 0.0, round(float(torch.cuda.max_memory_reserved(device)) / GIB, 6))
        oom_record: dict[str, Any] = {
            "schema_version": bench_driver.SCHEMA_VERSION,
            "program": f"resfold-gate104-{arm_name}",
            "commit": commit,
            "resfold_commit": commit,
            "gate": "gate104_symfold_whole",
            "model": model_name,
            "arm": dir_arm,
            "gate79_arm": arm_name,
            "gate104_arm": arm_name,
            "status": "oom",
            "failure_class": "oom",
            "first_error_line": err_line,
            "coords_finite": False,
            "atoms": None,
            "backend": args.backend,
            "case": case_spec.name,
            "pdb_id": case_spec.pdb_id,
            "tokens": int(tokens_actual),
            "seed": int(args.seed),
            "recycles": int(args.recycles),
            "steps": int(args.steps),
            "samples": int(args.samples),
            "device": str(device),
            "hostname": socket.gethostname(),
            "gpu_name": gpu_name,
            "allocator": allocator,
            "memory_counter": "torch.cuda.max_memory_allocated (primary) / max_memory_reserved (secondary) via _PhaseTracker.max_peak",
            "wall_s": round(wall_s, 6),
            "phases": phases,
            "phase_seconds": {k: v.get("seconds") for k, v in phases.items()},
            "whole_e2e_peak_allocated_gib": whole_alloc,
            "whole_e2e_peak_reserved_gib": whole_res,
            "trunk_s": gate103._phase_metric(phases, ("trunk",), "seconds"),
            "diffusion_s": gate103._phase_metric(phases, ("diffusion",), "seconds"),
            "confidence_s": gate103._phase_metric(phases, ("confidence", "heads"), "seconds"),
            "trunk_peak_alloc_gib": gate103._phase_metric(phases, ("embedding", "trunk"), "peak_allocated_gib"),
            "diffusion_peak_alloc_gib": gate103._phase_metric(phases, ("diffusion",), "peak_allocated_gib"),
            "confidence_peak_alloc_gib": gate103._phase_metric(phases, ("confidence", "heads"), "peak_allocated_gib"),
            "m_copies": int(layout.m) if layout is not None else 1,
            "k_orb": int(layout.k_orb) if layout is not None else 1,
            "group_type": layout.group_type if layout is not None else "c1",
            "unit_len": int(layout.unit_len) if layout is not None else int(tokens_actual),
            "bmm_dtype": bmm_dtype_label,
            "l_orb_dtype": l_orb_dtype_label,
            "l_orb_gib": None,
            "l_orb_offload_mode": str(args.l_orb_offload),
            "l_orb_offload_max_gib": float(args.l_orb_offload_max_gib),
            "l_orb_prefetch_depth": int(args.l_orb_prefetch_depth),
            "structures": None,
            "reference_cif": None if case_spec.reference_cif is None else str(case_spec.reference_cif),
            "fold_input": None if case_spec.fold_input is None else str(case_spec.fold_input),
        }
        bench_driver._write_json_atomic(record_path, oom_record)
        bench_driver._write_json_atomic(
            status_path, {"status": "oom", "arm": arm_name, "failure_class": "oom", "first_error_line": err_line},
        )
        print(f"[Gate104] OOM {model_name}/{arm_name}/{case_spec.name}: {err_line}", flush=True)
        del params, config, batch
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return 0

    wall_s = float(tracker.wall_seconds())

    coords = e2e_driver._extract_coords(model_name, out)
    if not bool(coords.isfinite().all().item()):
        raise ValueError(f"nonfinite coordinates in Gate 104 ({model_name}/{arm_name}/{args.worker_case})")

    struct_info = bench_driver.write_predicted_structures(
        model_name=model_name,
        case_name=case_spec.name,
        seed=int(args.seed),
        batch=batch,
        out=out,
        structures_dir=cell_dir / "structures",
        fold_input_path=case_spec.fold_input,
        top_coords_path=cell_dir / "top_coords.npz",
    )

    phases = {k: dict(v) for k, v in tracker.phases.items()}
    whole_alloc = tracker.max_peak("peak_allocated_gib")
    whole_res = tracker.max_peak("peak_reserved_gib")
    trunk_s = gate103._phase_metric(phases, ("trunk",), "seconds")
    diffusion_s = gate103._phase_metric(phases, ("diffusion",), "seconds")
    confidence_s = gate103._phase_metric(phases, ("confidence", "heads"), "seconds")
    trunk_peak_alloc = gate103._phase_metric(phases, ("embedding", "trunk"), "peak_allocated_gib")
    diff_peak_alloc = gate103._phase_metric(phases, ("diffusion",), "peak_allocated_gib")
    conf_peak_alloc = gate103._phase_metric(phases, ("confidence", "heads"), "peak_allocated_gib")

    record: dict[str, Any] = {
        "schema_version": bench_driver.SCHEMA_VERSION,
        "program": f"resfold-gate104-{arm_name}",
        "commit": commit,
        "resfold_commit": commit,
        "gate": "gate104_symfold_whole",
        "model": model_name,
        "arm": dir_arm,
        "gate79_arm": arm_name,
        "gate104_arm": arm_name,
        "status": "fit",
        "failure_class": None,
        "first_error_line": None,
        "coords_finite": True,
        "atoms": struct_info.get("real_atoms"),
        "backend": args.backend,
        "case": case_spec.name,
        "pdb_id": case_spec.pdb_id,
        "tokens": int(tokens_actual),
        "seed": int(args.seed),
        "recycles": int(args.recycles),
        "steps": int(args.steps),
        "samples": int(args.samples),
        "device": str(device),
        "hostname": socket.gethostname(),
        "gpu_name": gpu_name,
        "allocator": allocator,
        "memory_counter": "torch.cuda.max_memory_allocated (primary) / max_memory_reserved (secondary) via _PhaseTracker.max_peak",
        "wall_s": round(wall_s, 6),
        "phases": phases,
        "phase_seconds": {k: v.get("seconds") for k, v in phases.items()},
        "whole_e2e_peak_allocated_gib": whole_alloc,
        "whole_e2e_peak_reserved_gib": whole_res,
        "trunk_s": trunk_s,
        "diffusion_s": diffusion_s,
        "confidence_s": confidence_s,
        "trunk_peak_alloc_gib": trunk_peak_alloc,
        "diffusion_peak_alloc_gib": diff_peak_alloc,
        "confidence_peak_alloc_gib": conf_peak_alloc,
        "pairformer_s": round(float(pstate.get("pairformer_s", 0.0)), 6),
        "project_expand_s": round(float(pstate.get("project_expand_s", 0.0)), 6),
        "diffusion_static_s": round(float(pstate.get("diffusion_static_s", 0.0)), 6),
        "diffusion_token_attn_s": round(float(pstate.get("diffusion_token_attn_s", 0.0)), 6),
        "passes_factored": int(pstate.get("passes_factored", 0)),
        "m_copies": int(layout.m) if layout is not None else 1,
        "k_orb": int(layout.k_orb) if layout is not None else 1,
        "group_type": layout.group_type if layout is not None else "c1",
        "unit_len": int(layout.unit_len) if layout is not None else int(tokens_actual),
        "bmm_dtype": bmm_dtype_label,
        "l_orb_dtype": l_orb_dtype_label,
        "l_orb_gib": pstate.get("l_orb_gib"),
        "l_orb_offload_mode": str(args.l_orb_offload),
        "l_orb_offload_max_gib": float(args.l_orb_offload_max_gib),
        "l_orb_prefetch_depth": int(args.l_orb_prefetch_depth),
        "l_orb_offloaded": bool(pstate.get("l_orb_offloaded", False)),
        "l_orb_host_gib": pstate.get("l_orb_host_gib"),
        "l_orb_gpu_buf_gib": pstate.get("l_orb_gpu_buf_gib"),
        "l_orb_load_wait_ms": pstate.get("l_orb_load_wait_ms"),
        "structures": struct_info,
        "reference_cif": None if case_spec.reference_cif is None else str(case_spec.reference_cif),
        "fold_input": None if case_spec.fold_input is None else str(case_spec.fold_input),
        "timing": timing_summary([wall_s], warmup=False),
    }
    bench_driver._write_json_atomic(record_path, record)
    bench_driver._write_json_atomic(status_path, {"status": "fit", "arm": arm_name})
    print(
        f"[Gate104] DONE {model_name}/{arm_name}/{case_spec.name}: wall={wall_s:.2f}s "
        f"trunk={trunk_s}s diff={diffusion_s}s diff_static={record['diffusion_static_s']:.2f}s "
        f"diff_attn={record['diffusion_token_attn_s']:.2f}s whole_alloc={whole_alloc}GiB "
        f"diff_alloc={diff_peak_alloc}GiB l_orb={record['l_orb_gib']}GiB ({l_orb_dtype_label})",
        flush=True,
    )
    del params, config, batch, out
    gc.collect()
    return 0


def run_stage_bench_l4(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out)
    folds_dir = Path(args.folds_dir) if args.folds_dir is not None else (out_dir / "l4_folds")
    folds_dir.mkdir(parents=True, exist_ok=True)
    models = gate83.validate_models(_split_items(args.models))
    arms = _split_items(args.arms)
    if not arms:
        raise ValueError("--arms must name at least one arm")
    for a in arms:
        if a not in VALID_ARMS:
            raise ValueError(f"unknown Gate 104 arm {a!r}; expected one of {VALID_ARMS}")
    cases = gate79.discover_cases_multi_root(Path(args.prepared_dir), _split_items(args.cases))

    runs: list[dict[str, Any]] = []
    for case in cases:
        for model_name in models:
            bpath = case.batch_for(model_name)
            assert bpath is not None
            recycles = 10 if model_name == "af3" else 3
            for arm_name in arms:
                dir_arm = gate83._dir_arm_label(arm_name)
                cell_dir = folds_dir / model_name / dir_arm / case.name / f"seed-{int(args.seed)}"
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--stage", "worker_l4",
                    "--worker-model", model_name,
                    "--worker-arm", arm_name,
                    "--worker-case", case.name,
                    "--worker-pdb-id", str(case.pdb_id or ""),
                    "--worker-tokens", str(int(case.tokens)),
                    "--worker-batch", str(bpath),
                    "--worker-cell-dir", str(cell_dir),
                    "--worker-ref-cif", "" if case.reference_cif is None else str(case.reference_cif),
                    "--worker-fold-input", "" if case.fold_input is None else str(case.fold_input),
                    "--seed", str(int(args.seed)),
                    "--recycles", str(recycles),
                    "--steps", str(int(args.steps)),
                    "--samples", str(int(args.samples)),
                    "--backend", args.backend,
                    "--device", args.device,
                    "--band-rows", str(int(args.band_rows)),
                    "--trimul-band", str(int(args.trimul_band)),
                    "--bmm-dtype", args.bmm_dtype,
                    "--channel-chunk", str(int(args.channel_chunk)),
                    "--af3-l-orb-dtype", args.af3_l_orb_dtype,
                    "--boltz2-l-orb-dtype", args.boltz2_l_orb_dtype,
                    "--l-orb-offload", str(args.l_orb_offload),
                    "--l-orb-offload-max-gib", str(float(args.l_orb_offload_max_gib)),
                    "--l-orb-prefetch-depth", str(int(args.l_orb_prefetch_depth)),
                ]
                if args.resume:
                    cmd.append("--resume")
                if args.weights:
                    cmd.extend(["--weights", args.weights])
                p = subprocess.run(cmd, check=False)
                runs.append({
                    "case": case.name,
                    "model": model_name,
                    "arm": arm_name,
                    "rc": int(p.returncode),
                    "cell_dir": str(cell_dir),
                })
                if p.returncode != 0:
                    raise RuntimeError(f"worker_l4 failed for {case.name}/{model_name}/{arm_name} rc={p.returncode}")

    manifest = {"gate": "gate104_bench_l4", "commit": _git_head(), "runs": runs}
    bench_driver._write_json_atomic(out_dir / "gate104_bench_manifest.json", manifest)
    return manifest


# ------------------------------------------------------------------ Stage: score_l3 + Report


def render_gate104_report(doc: Mapping[str, Any]) -> str:
    """Render Gate 104 Level-4 Speed/VRAM and Level-3 Accuracy/Geometry Markdown report."""
    lines = [
        "# Gate 104 — Whole-Pipeline Symmetry-Factored Co-Folding (Stage 1B)",
        "",
        "## Provenance",
        f"- **Commit:** `{doc.get('commit')}`",
        f"- **Host:** `{doc.get('hostname')}`",
        f"- **Models:** `{', '.join(doc.get('models') or [])}`",
        f"- **Cases:** `{', '.join(doc.get('cases') or [])}`",
        f"- **Arms:** `{', '.join(doc.get('arms') or [])}`",
        f"- **Seed / Samples / Steps:** `{doc.get('seed')}` / `{doc.get('samples')}` / `{doc.get('steps')}`",
        "",
        "## Table 1 — Level-4 Paired E2E Speed & Peak VRAM",
        "",
        "| Case | Model | Arm | Status | Baseline | M/K/L | L_orb (GiB/dt) | E2E (s) | E2E Speedup | Trunk (s) | Diff (s) | Diff Speedup | Diff Static (s) | Diff Attn (s) | Whole Alloc (GiB) | Diff Alloc (GiB) | Whole Res (GiB) |",
        "| :--- | :--- | :--- | :---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in doc.get("l4_rows") or []:
        row_status = str(r.get("status") or "fit")
        is_oom = row_status == "oom"
        base_lbl = f"`{r['baseline_arm']}`" if r.get("baseline_arm") else "—"
        is_base = bool(r.get("is_baseline"))
        status_str = "`OOM`" if is_oom else f"`{row_status}`"
        e2e_val = "OOM" if is_oom else gate103._fmt_num(r.get("wall_s"), 2)
        e2e_sp = "OOM" if is_oom else ("1.00x (baseline)" if is_base else gate103._fmt_ratio(r.get("e2e_speedup")))
        df_val = "OOM" if (is_oom and r.get("diffusion_s") is None) else gate103._fmt_num(r.get("diffusion_s"), 2)
        df_sp = "OOM" if is_oom else ("1.00x" if is_base else gate103._fmt_ratio(r.get("diffusion_speedup")))
        mkl = f"{r.get('m_copies')}/{r.get('k_orb')}/{r.get('unit_len')}" if r.get("m_copies") else "—"
        lorb = f"{gate103._fmt_num(r.get('l_orb_gib'), 2)}/{r.get('l_orb_dtype') or '—'}"
        lines.append(
            f"| `{r['case']}` | `{r['model']}` | `{r['arm']}` | {status_str} | {base_lbl} | `{mkl}` | `{lorb}` | "
            f"{e2e_val} | {e2e_sp} | "
            f"{gate103._fmt_num(r.get('trunk_s'), 2)} | {df_val} | {df_sp} | "
            f"{gate103._fmt_num(r.get('diffusion_static_s'), 2)} | {gate103._fmt_num(r.get('diffusion_token_attn_s'), 2)} | "
            f"{gate103._fmt_num(r.get('whole_e2e_peak_allocated_gib'), 2)} | "
            f"{gate103._fmt_num(r.get('diffusion_peak_alloc_gib'), 2)} | "
            f"{gate103._fmt_num(r.get('whole_e2e_peak_reserved_gib'), 2)} |"
        )

    lines.extend([
        "",
        "## Table 2 — Level-3 Paired Structural Accuracy & Geometry",
        "",
        "| Case | Model | Arm | Status | Baseline | TM-score | ΔTM | lDDT | ΔlDDT | Clashes | Bond Outliers | Angle Outliers | Geometry |",
        "| :--- | :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ])
    for r in doc.get("l3_rows") or []:
        row_status = str(r.get("status") or "fit")
        is_oom = row_status == "oom"
        base_lbl = f"`{r['baseline_arm']}`" if r.get("baseline_arm") else "—"
        is_base = bool(r.get("is_baseline"))
        status_str = "`OOM`" if is_oom else f"`{row_status}`"
        dtm = "OOM" if is_oom else ("0.0000" if is_base else gate103._fmt_delta(r.get("tm_delta"), 4))
        dld = "OOM" if is_oom else ("0.0000" if is_base else gate103._fmt_delta(r.get("lddt_delta"), 4))
        geom = "OOM" if is_oom else (r.get("geometry_status") or "—")
        lines.append(
            f"| `{r['case']}` | `{r['model']}` | `{r['arm']}` | {status_str} | {base_lbl} | "
            f"{'OOM' if is_oom else gate103._fmt_num(r.get('tm_score'), 4)} | {dtm} | "
            f"{'OOM' if is_oom else gate103._fmt_num(r.get('lddt'), 4)} | {dld} | "
            f"{gate103._fmt_num(r.get('clashes'), 1)} | {gate103._fmt_num(r.get('bond_outliers'), 2)} | "
            f"{gate103._fmt_num(r.get('angle_outliers'), 2)} | `{geom}` |"
        )
    lines.append("")
    return "\n".join(lines)


def run_stage_score_l3(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    folds_dir = Path(args.folds_dir) if args.folds_dir is not None else (out_dir / "l4_folds")
    ctrl_dir = Path(args.ctrl_folds_dir) if args.ctrl_folds_dir is not None else Path(DEFAULT_CTRL_FOLDS_DIR)
    models = gate83.validate_models(_split_items(args.models))
    arms = _split_items(args.arms)
    for a in arms:
        if a not in VALID_ARMS:
            raise ValueError(f"unknown Gate 104 arm {a!r}; expected one of {VALID_ARMS}")
    cases = gate79.discover_cases_multi_root(Path(args.prepared_dir), _split_items(args.cases))
    seeds = [int(args.seed)]

    score_arms = list(dict.fromkeys(arms))
    if not any(a in BASELINE_ARMS for a in score_arms):
        has_offload_ctrl = any(
            (folds_dir / m / "ctrl_bf16_offload" / c.name / f"seed-{seeds[0]}").is_dir()
            for m in models for c in cases
        )
        score_arms = (["ctrl_bf16_offload"] if has_offload_ctrl else ["ctrl_bf16"]) + score_arms
    dir_arms = list(dict.fromkeys(gate83._dir_arm_label(a) for a in score_arms))

    stage_root = out_dir / "_score_stage_104"
    src_map = gate97._stage_97b_folds_readonly(
        folds_dir=folds_dir,
        ctrl_folds_dir=ctrl_dir if ctrl_dir.is_dir() else None,
        stage_root=stage_root,
        models=models,
        dir_arms=dir_arms,
        cases=cases,
        seeds=seeds,
    )
    payload = bench_driver._score_and_aggregate(
        out_dir=stage_root,
        models=models,
        arms=dir_arms,
        cases=cases,
        seeds=tuple(seeds),
        usalign_bin=str(args.usalign),
        monlib_dir=args.monlib,
        ceilings=None,
        score_workers=int(args.score_workers),
        use_score_cache=True,
    )
    enriched = gate70.augment_rows_with_records_and_dockq(
        payload["rows"],
        dockq_bin=None if args.dockq_bin is None else str(args.dockq_bin),
        dockq_n_cpu=args.dockq_n_cpu,
    )

    kept_rows: list[dict[str, Any]] = []
    by_group: dict[tuple[str, str, int], dict[str, dict[str, Any]]] = {}
    for row in enriched:
        key = (str(row["model"]), str(row["arm"]), str(row["case"]), int(row["seed"]))
        orig_dir = src_map.get(key)
        orig_rec = (orig_dir / "record.json") if orig_dir is not None else None
        same_job = bool(orig_dir is not None and gate103._is_under(orig_dir, folds_dir))
        rec: dict[str, Any] = {}
        if orig_rec is not None and orig_rec.is_file():
            row["record_path"] = str(orig_rec)
            rec = json.loads(orig_rec.read_text(encoding="utf-8"))
            arm_label = str(rec.get("gate104_arm") or rec.get("gate103_arm") or rec.get("gate79_arm") or row.get("arm"))
            if arm_label == "control_bf16":
                arm_label = "ctrl_bf16"
            row["gate79_arm"] = arm_label
            row["gate104_arm"] = arm_label
            row["top_sample"] = (rec.get("structures") or {}).get("top_sample")
            row["ranking_score"] = (rec.get("structures") or {}).get("ranking_score")
            kept_rows.append(row)
        elif row.get("status") not in (None, "missing"):
            arm_label = "ctrl_bf16" if str(row.get("arm")) == "control_bf16" else str(row.get("arm"))
            row["gate79_arm"] = arm_label
            row["gate104_arm"] = arm_label
            kept_rows.append(row)
        else:
            continue

        gkey = (str(row["case"]), str(row["model"]), int(row["seed"]))
        by_group.setdefault(gkey, {})[arm_label] = {
            **rec,
            "_same_job": same_job,
            "_score_row": row,
            "arm_label": arm_label,
            "case": str(row["case"]),
            "model": str(row["model"]),
            "seed": int(row["seed"]),
            "status": rec.get("status", row.get("status")),
        }

    l4_rows: list[dict[str, Any]] = []
    l3_rows: list[dict[str, Any]] = []
    for (case_name, model_name, seed_val) in sorted(by_group):
        grp = by_group[(case_name, model_name, seed_val)]
        arm_order = [a for a in score_arms if a in grp] + [a for a in sorted(grp) if a not in score_arms]
        for arm_label in arm_order:
            rec = grp[arm_label]
            srow = rec["_score_row"]
            rec_status = str(rec.get("status") or srow.get("status") or "fit")
            is_fit = rec_status == "fit"
            l4_base_name, l4_base = gate103._pick_baseline_record(grp, arm_name=arm_label, same_job_only=True)
            is_l4_base = l4_base_name == arm_label
            can_pair_l4 = (
                is_fit
                and l4_base is not None
                and not is_l4_base
                and rec.get("_same_job")
                and rec.get("gpu_name") == l4_base.get("gpu_name")
                and rec.get("allocator") == l4_base.get("allocator")
            )
            l4_rows.append({
                "case": case_name,
                "model": model_name,
                "seed": seed_val,
                "arm": arm_label,
                "status": rec_status,
                "failure_class": rec.get("failure_class"),
                "first_error_line": rec.get("first_error_line"),
                "baseline_arm": l4_base_name,
                "is_baseline": is_l4_base,
                "same_job": bool(rec.get("_same_job")),
                "m_copies": rec.get("m_copies"),
                "k_orb": rec.get("k_orb"),
                "group_type": rec.get("group_type"),
                "unit_len": rec.get("unit_len"),
                "l_orb_dtype": rec.get("l_orb_dtype"),
                "l_orb_gib": rec.get("l_orb_gib"),
                "gpu_name": rec.get("gpu_name"),
                "allocator": rec.get("allocator"),
                "wall_s": rec.get("wall_s"),
                "e2e_speedup": gate103._safe_ratio(l4_base.get("wall_s"), rec.get("wall_s")) if can_pair_l4 else None,
                "trunk_s": rec.get("trunk_s"),
                "trunk_speedup": gate103._safe_ratio(l4_base.get("trunk_s"), rec.get("trunk_s")) if can_pair_l4 else None,
                "diffusion_s": rec.get("diffusion_s"),
                "diffusion_speedup": (
                    gate103._safe_ratio(l4_base.get("diffusion_s"), rec.get("diffusion_s")) if can_pair_l4 else None
                ),
                "diffusion_static_s": rec.get("diffusion_static_s"),
                "diffusion_token_attn_s": rec.get("diffusion_token_attn_s"),
                "confidence_s": rec.get("confidence_s"),
                "whole_e2e_peak_allocated_gib": rec.get("whole_e2e_peak_allocated_gib"),
                "diffusion_peak_alloc_gib": rec.get("diffusion_peak_alloc_gib"),
                "whole_e2e_peak_reserved_gib": rec.get("whole_e2e_peak_reserved_gib"),
            })

            l3_base_name, l3_base = gate103._pick_baseline_record(grp, arm_name=arm_label, same_job_only=True)
            if l3_base is None:
                l3_base_name, l3_base = gate103._pick_baseline_record(grp, arm_name=arm_label, same_job_only=False)
            is_l3_base = l3_base_name == arm_label
            tm_val = srow.get("tm_score") if is_fit else None
            ld_val = srow.get("lddt") if is_fit else None
            base_srow = None if l3_base is None else l3_base.get("_score_row")
            tm_delta = (
                round(float(tm_val) - float(base_srow["tm_score"]), 6)
                if (is_fit and base_srow is not None and not is_l3_base and tm_val is not None and base_srow.get("tm_score") is not None)
                else None
            )
            ld_delta = (
                round(float(ld_val) - float(base_srow["lddt"]), 6)
                if (is_fit and base_srow is not None and not is_l3_base and ld_val is not None and base_srow.get("lddt") is not None)
                else None
            )
            clashes = (srow.get("clashes_top") if srow.get("clashes_top") is not None else srow.get("clashes")) if is_fit else None
            bonds = (srow.get("bond_outliers_top") if srow.get("bond_outliers_top") is not None else srow.get("bond_outlier_pct")) if is_fit else None
            angles = (srow.get("angle_outliers_top") if srow.get("angle_outliers_top") is not None else srow.get("angle_outlier_pct")) if is_fit else None
            l3_rows.append({
                "case": case_name,
                "model": model_name,
                "seed": seed_val,
                "arm": arm_label,
                "status": rec_status,
                "baseline_arm": l3_base_name,
                "is_baseline": is_l3_base,
                "tm_score": tm_val,
                "tm_delta": tm_delta,
                "lddt": ld_val,
                "lddt_delta": ld_delta,
                "clashes": clashes,
                "bond_outliers": bonds,
                "angle_outliers": angles,
                "geometry_status": srow.get("geometry_status") if is_fit else rec_status,
            })

    agg = gate80.aggregate_multiseed_l3(kept_rows, seeds=seeds)
    doc: dict[str, Any] = {
        **agg,
        "gate": "gate104_score",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "models": models,
        "arms": score_arms,
        "cases": [c.name for c in cases],
        "seed": int(args.seed),
        "samples": int(args.samples),
        "steps": int(args.steps),
        "l4_rows": l4_rows,
        "l3_rows": l3_rows,
        "rows": kept_rows,
    }
    bench_driver._write_json_atomic(out_dir / "gate104_summary.json", doc)
    (out_dir / "gate104_report.md").write_text(render_gate104_report(doc), encoding="utf-8")
    return doc


# ------------------------------------------------------------------ Stage: check (Synthetic AF3 + Boltz-2 Exactness)


def _make_tiny_af3_diffusion_params(
    *,
    c_pair: int = 32,
    c_single: int = 32,
    c_tok: int = 64,
    num_head: int = 16,
    atom_s: int = 128,
    atom_z: int = 16,
    seed: int = 104,
) -> OfficialParams:
    """Build lightweight real-schema AF3 diffusion ``OfficialParams`` (all 24 blocks, 16 heads, ~4 MB)."""
    g = torch.Generator().manual_seed(seed)
    s = 0.05
    head_dim = c_tok // num_head
    num_super = af3_dm.NUM_BLOCKS // af3_dm.SUPER_BLOCK_SIZE
    sb = af3_dm.SUPER_BLOCK_SIZE
    tree: dict[str, dict[str, torch.Tensor]] = {}

    def put(scope: str, name: str, shape: tuple[int, ...], *, kind: str = "weight") -> None:
        if kind == "scale":
            t = torch.ones(shape, dtype=torch.float32)
        elif kind == "offset":
            t = torch.zeros(shape, dtype=torch.float32)
        else:
            t = torch.randn(shape, generator=g, dtype=torch.float32) * s
        tree.setdefault(scope, {})[name] = t

    hs = af3_dm.HEAD_SCOPE
    # Pair conditioning
    put(f"{hs}/pair_cond_initial_norm", "scale", (c_pair + 139,), kind="scale")
    put(f"{hs}/pair_cond_initial_projection", "weights", (c_pair + 139, c_pair))
    for idx in range(2):
        pfx = f"{hs}/pair_transition_{idx}"
        put(f"{pfx}ffw_layer_norm", "scale", (c_pair,), kind="scale")
        put(f"{pfx}ffw_layer_norm", "offset", (c_pair,), kind="offset")
        put(f"{pfx}ffw_transition1", "weights", (c_pair, 4 * c_pair))
        put(f"{pfx}ffw_transition2", "weights", (2 * c_pair, c_pair))

    # Atom encoder per-atom & pair projections
    put(f"{hs}/diffusion_embed_ref_pos", "weights", (3, atom_s))
    put(f"{hs}/diffusion_embed_ref_mask", "weights", (1, atom_s))
    put(f"{hs}/diffusion_embed_ref_element", "weights", (128, atom_s))
    put(f"{hs}/diffusion_embed_ref_charge", "weights", (1, atom_s))
    put(f"{hs}/diffusion_embed_ref_atom_name", "weights", (256, atom_s))
    put(f"{hs}/diffusion_lnorm_trunk_single_cond", "scale", (c_single,), kind="scale")
    put(f"{hs}/diffusion_embed_trunk_single_cond", "weights", (c_single, atom_s))
    put(f"{hs}/diffusion_single_to_pair_cond_row_1", "weights", (atom_s, atom_z))
    put(f"{hs}/diffusion_single_to_pair_cond_col_1", "weights", (atom_s, atom_z))
    put(f"{hs}/diffusion_lnorm_trunk_pair_cond", "scale", (c_pair,), kind="scale")
    put(f"{hs}/diffusion_embed_trunk_pair_cond", "weights", (c_pair, atom_z))
    put(f"{hs}/diffusion_embed_pair_offsets_1", "weights", (3, atom_z))
    put(f"{hs}/diffusion_embed_pair_distances_1", "weights", (1, atom_z))
    put(f"{hs}/diffusion_embed_pair_offsets_valid", "weights", (1, atom_z))
    put(f"{hs}/diffusion_pair_mlp_1", "weights", (atom_z, atom_z))
    put(f"{hs}/diffusion_pair_mlp_2", "weights", (atom_z, atom_z))
    put(f"{hs}/diffusion_pair_mlp_3", "weights", (atom_z, atom_z))

    # Atom encoder & decoder transformers (3 blocks, 4 heads)
    for role in ("encoder", "decoder"):
        ts = f"{hs}/diffusion_atom_transformer_{role}"
        tname = f"diffusion_atom_transformer_{role}"
        put(f"{ts}/pair_input_layer_norm", "scale", (atom_z,), kind="scale")
        put(f"{ts}/pair_logits_projection", "weights", (atom_z, 3, 4))
        ls = f"{ts}/__layer_stack_with_per_layer"
        for qk in ("q", "k"):
            put(f"{ls}/{tname}{qk}single_cond_layer_norm", "scale", (3, atom_s), kind="scale")
            put(f"{ls}/{tname}{qk}single_cond_scale", "weights", (3, atom_s, atom_s))
            put(f"{ls}/{tname}{qk}single_cond_scale", "bias", (3, atom_s))
            put(f"{ls}/{tname}{qk}single_cond_bias", "weights", (3, atom_s, atom_s))
        put(f"{ls}/{tname}adaptive_zero_cond", "weights", (3, atom_s, atom_s))
        put(f"{ls}/{tname}adaptive_zero_cond", "bias", (3, atom_s))
        put(f"{ls}/{tname}ffw_single_cond_layer_norm", "scale", (3, atom_s), kind="scale")
        put(f"{ls}/{tname}ffw_single_cond_scale", "weights", (3, atom_s, atom_s))
        put(f"{ls}/{tname}ffw_single_cond_scale", "bias", (3, atom_s))
        put(f"{ls}/{tname}ffw_single_cond_bias", "weights", (3, atom_s, atom_s))
        put(f"{ls}/{tname}ffw_adaptive_zero_cond", "weights", (3, atom_s, atom_s))
        put(f"{ls}/{tname}ffw_adaptive_zero_cond", "bias", (3, atom_s))

    # Token transformer (6 super-blocks x 4 blocks, 16 heads)
    tr = f"{hs}/transformer"
    put(f"{tr}/pair_input_layer_norm", "scale", (c_pair,), kind="scale")
    put(f"{tr}/__layer_stack_with_per_layer/pair_logits_projection", "weights", (num_super, c_pair, sb, num_head))
    bl = f"{tr}/__layer_stack_with_per_layer/__layer_stack_with_per_layer"
    put(f"{bl}/transformersingle_cond_layer_norm", "scale", (num_super, sb, c_single), kind="scale")
    put(f"{bl}/transformersingle_cond_scale", "weights", (num_super, sb, c_single, c_tok))
    put(f"{bl}/transformersingle_cond_scale", "bias", (num_super, sb, c_tok))
    put(f"{bl}/transformersingle_cond_bias", "weights", (num_super, sb, c_single, c_tok))
    put(f"{bl}/transformerq_projection", "weights", (num_super, sb, c_tok, num_head, head_dim))
    put(f"{bl}/transformerq_projection", "bias", (num_super, sb, num_head, head_dim))
    put(f"{bl}/transformerk_projection", "weights", (num_super, sb, c_tok, num_head, head_dim))
    put(f"{bl}/transformerv_projection", "weights", (num_super, sb, c_tok, num_head, head_dim))
    put(f"{bl}/transformergating_query", "weights", (num_super, sb, c_tok, c_tok))
    put(f"{bl}/transformertransition2", "weights", (num_super, sb, c_tok, c_tok))
    put(f"{bl}/transformeradaptive_zero_cond", "weights", (num_super, sb, c_single, c_tok))
    put(f"{bl}/transformeradaptive_zero_cond", "bias", (num_super, sb, c_tok))
    put(f"{bl}/transformerffw_single_cond_layer_norm", "scale", (num_super, sb, c_single), kind="scale")
    put(f"{bl}/transformerffw_single_cond_scale", "weights", (num_super, sb, c_single, c_tok))
    put(f"{bl}/transformerffw_single_cond_scale", "bias", (num_super, sb, c_tok))
    put(f"{bl}/transformerffw_single_cond_bias", "weights", (num_super, sb, c_single, c_tok))
    put(f"{bl}/transformerffw_transition1", "weights", (num_super, sb, c_tok, 4 * c_tok))
    put(f"{bl}/transformerffw_transition2", "weights", (num_super, sb, 2 * c_tok, c_tok))
    put(f"{bl}/transformerffw_adaptive_zero_cond", "weights", (num_super, sb, c_single, c_tok))
    put(f"{bl}/transformerffw_adaptive_zero_cond", "bias", (num_super, sb, c_tok))
    return OfficialParams(tree, identifier=bytes(64))


def _make_tiny_af3_sym_batch(m: int, unit_len: int, pad_extra: int = 3, *, seed: int = 104) -> dict[str, torch.Tensor]:
    """Build a valid symmetric AF3 batch with trailing padded tokens (``N_pad = M*L + pad_extra``)."""
    g = torch.Generator().manual_seed(seed)
    n_val = m * unit_len
    n_pad = n_val + pad_extra
    max_atoms = 24
    # 2 atoms per valid token (non-divisible by 32), 0 atoms on padded tokens
    asym = torch.arange(m, dtype=torch.int32).repeat_interleave(unit_len)
    ent = torch.zeros((n_val,), dtype=torch.int32)
    sym = torch.arange(1, m + 1, dtype=torch.int32).repeat_interleave(unit_len)
    res_idx = torch.arange(unit_len, dtype=torch.int32).repeat(m)
    tok_idx = torch.arange(n_val, dtype=torch.int32)

    seq_mask = torch.zeros((n_pad,), dtype=torch.bool)
    seq_mask[:n_val] = True
    asym_pad = torch.zeros((n_pad,), dtype=torch.int32)
    asym_pad[:n_val] = asym
    ent_pad = torch.zeros((n_pad,), dtype=torch.int32)
    ent_pad[:n_val] = ent
    sym_pad = torch.zeros((n_pad,), dtype=torch.int32)
    sym_pad[:n_val] = sym
    res_pad = torch.zeros((n_pad,), dtype=torch.int32)
    res_pad[:n_val] = res_idx
    tok_pad = torch.zeros((n_pad,), dtype=torch.int32)
    tok_pad[:n_val] = tok_idx

    atom_mask = torch.zeros((n_pad, max_atoms), dtype=torch.bool)
    atom_mask[:n_val, :2] = True
    ref_pos = torch.randn((n_pad, max_atoms, 3), generator=g, dtype=torch.float32) * atom_mask[..., None].float()
    ref_element = torch.randint(0, 10, (n_pad, max_atoms), generator=g, dtype=torch.int32)
    ref_charge = torch.zeros((n_pad, max_atoms), dtype=torch.float32)
    ref_atom_name_chars = torch.randint(0, 26, (n_pad, max_atoms, 4), generator=g, dtype=torch.int32)
    ref_space_uid = torch.arange(n_pad, dtype=torch.int32)[:, None].expand(n_pad, max_atoms).clone()

    # Build flat query/key gathers compatible with AtomCrossAtt.from_batch (32q / 128k subsets)
    flat_valid = torch.nonzero(atom_mask.reshape(-1), as_tuple=False).squeeze(-1)
    n_real = int(flat_valid.numel())
    n_sub = max(1, (n_real + 31) // 32)
    n_flat = n_sub * 32
    q_idx = torch.zeros((n_flat,), dtype=torch.int32)
    q_mask = torch.zeros((n_flat,), dtype=torch.bool)
    q_idx[:n_real] = flat_valid.to(torch.int32)
    q_mask[:n_real] = True
    q_idx_2d = q_idx.view(n_sub, 32)
    q_mask_2d = q_mask.view(n_sub, 32)

    # Key window: pad to 128 keys per subset using valid query slots
    k_idx_2d = torch.zeros((n_sub, 128), dtype=torch.int32)
    k_mask_2d = torch.zeros((n_sub, 128), dtype=torch.bool)
    for s_i in range(n_sub):
        take = min(128, n_flat)
        k_idx_2d[s_i, :take] = torch.arange(take, dtype=torch.int32)
        k_mask_2d[s_i, :take] = q_mask[:take]

    tok_q_idx = (q_idx_2d // max_atoms).to(torch.int32)
    tok_k_idx = torch.where(k_mask_2d, (q_idx[k_idx_2d.long()] // max_atoms).to(torch.int32), torch.zeros_like(k_idx_2d))

    # Inverse gather queries -> token_atoms
    inv_idx = torch.zeros((n_pad, max_atoms), dtype=torch.int32)
    inv_mask = torch.zeros((n_pad, max_atoms), dtype=torch.bool)
    for pos_flat in range(n_real):
        ta = int(flat_valid[pos_flat].item())
        inv_idx[ta // max_atoms, ta % max_atoms] = pos_flat
        inv_mask[ta // max_atoms, ta % max_atoms] = True

    return {
        "seq_mask": seq_mask,
        "asym_id": asym_pad,
        "entity_id": ent_pad,
        "sym_id": sym_pad,
        "residue_index": res_pad,
        "token_index": tok_pad,
        "pred_dense_atom_mask": atom_mask,
        "ref_pos": ref_pos,
        "ref_mask": atom_mask,
        "ref_element": ref_element,
        "ref_charge": ref_charge,
        "ref_atom_name_chars": ref_atom_name_chars,
        "ref_space_uid": ref_space_uid,
        "token_atoms_to_queries:gather_idxs": q_idx_2d,
        "token_atoms_to_queries:gather_mask": q_mask_2d,
        "token_atoms_to_queries:input_shape": torch.tensor([n_pad, max_atoms], dtype=torch.int32),
        "queries_to_keys:gather_idxs": k_idx_2d,
        "queries_to_keys:gather_mask": k_mask_2d,
        "queries_to_keys:input_shape": torch.tensor([n_sub, 32], dtype=torch.int32),
        "queries_to_token_atoms:gather_idxs": inv_idx,
        "queries_to_token_atoms:gather_mask": inv_mask,
        "queries_to_token_atoms:input_shape": torch.tensor([n_sub, 32], dtype=torch.int32),
        "tokens_to_queries:gather_idxs": tok_q_idx,
        "tokens_to_queries:gather_mask": q_mask_2d,
        "tokens_to_queries:input_shape": torch.tensor([n_pad], dtype=torch.int32),
        "tokens_to_keys:gather_idxs": tok_k_idx,
        "tokens_to_keys:gather_mask": k_mask_2d,
        "tokens_to_keys:input_shape": torch.tensor([n_pad], dtype=torch.int32),
    }


def _make_tiny_boltz2_diffusion_params(cfg: Boltz2Config, *, seed: int = 104) -> Boltz2Params:
    """Build lightweight real-schema Boltz-2 diffusion ``Boltz2Params`` matching exact checkpoint keys."""
    g = torch.Generator().manual_seed(seed)
    sc = 0.05
    ts, tz, as_, az = cfg.token_s, cfg.token_z, cfg.atom_s, cfg.atom_z
    tok_w = 2 * ts  # token transformer activation width (2 * token_s, matching 768 = 2 * 384)
    heads = cfg.token_transformer_heads
    depth = cfg.token_transformer_depth
    tensors: dict[str, torch.Tensor] = {}

    def w(key: str, shape: tuple[int, ...]) -> None:
        tensors[key] = torch.randn(shape, generator=g, dtype=torch.float32) * sc

    def ln(prefix: str, dim: int, *, bias: bool = True) -> None:
        tensors[f"{prefix}.weight"] = torch.ones((dim,), dtype=torch.float32)
        if bias:
            tensors[f"{prefix}.bias"] = torch.zeros((dim,), dtype=torch.float32)

    def transition(prefix: str, dim: int, mult: int = 2) -> None:
        ln(f"{prefix}.norm", dim)
        w(f"{prefix}.fc1.weight", (dim * mult, dim))
        w(f"{prefix}.fc2.weight", (dim * mult, dim))
        w(f"{prefix}.fc3.weight", (dim, dim * mult))

    # Relative position encoder: 66 + 66 + 1 + 6 = 139 -> tz
    w("rel_pos.linear_layer.weight", (tz, 139))

    # DiffusionConditioning
    dc = boltz2_dm.CONDITIONING
    pc = f"{dc}.pairwise_conditioner"
    ln(f"{pc}.dim_pairwise_init_proj.0", 2 * tz)
    w(f"{pc}.dim_pairwise_init_proj.1.weight", (tz, 2 * tz))
    for i in range(2):
        transition(f"{pc}.transitions.{i}", tz)

    ae = f"{dc}.atom_encoder"
    w(f"{ae}.embed_atom_features.weight", (as_, cfg.atom_feature_dim))
    w(f"{ae}.embed_atom_features.bias", (as_,))
    w(f"{ae}.embed_atompair_ref_pos.weight", (az, 3))
    w(f"{ae}.embed_atompair_ref_dist.weight", (az, 1))
    w(f"{ae}.embed_atompair_mask.weight", (az, 1))
    ln(f"{ae}.s_to_c_trans.0", ts)
    w(f"{ae}.s_to_c_trans.1.weight", (as_, ts))
    ln(f"{ae}.z_to_p_trans.0", tz)
    w(f"{ae}.z_to_p_trans.1.weight", (az, tz))
    w(f"{ae}.c_to_p_trans_q.1.weight", (az, as_))
    w(f"{ae}.c_to_p_trans_k.1.weight", (az, as_))
    w(f"{ae}.p_mlp.1.weight", (az, az))
    w(f"{ae}.p_mlp.3.weight", (az, az))
    w(f"{ae}.p_mlp.5.weight", (az, az))

    for i in range(cfg.atom_encoder_depth):
        ln(f"{dc}.atom_enc_proj_z.{i}.0", az)
        w(f"{dc}.atom_enc_proj_z.{i}.1.weight", (cfg.atom_heads, az))
    for i in range(cfg.atom_decoder_depth):
        ln(f"{dc}.atom_dec_proj_z.{i}.0", az)
        w(f"{dc}.atom_dec_proj_z.{i}.1.weight", (cfg.atom_heads, az))
    for i in range(depth):
        ln(f"{dc}.token_trans_proj_z.{i}.0", tz)
        w(f"{dc}.token_trans_proj_z.{i}.1.weight", (heads, tz))

    # Token transformer layers under structure_module.score_model.token_transformer
    tt = f"{boltz2_dm.SCORE_MODEL}.token_transformer"
    for i in range(depth):
        lp = f"{tt}.layers.{i}"
        ln(f"{lp}.adaln.s_norm", tok_w, bias=False)
        w(f"{lp}.adaln.s_scale.weight", (tok_w, tok_w))
        w(f"{lp}.adaln.s_scale.bias", (tok_w,))
        w(f"{lp}.adaln.s_bias.weight", (tok_w, tok_w))

        ap = f"{lp}.pair_bias_attn"
        w(f"{ap}.proj_q.weight", (tok_w, tok_w))
        w(f"{ap}.proj_q.bias", (tok_w,))
        w(f"{ap}.proj_k.weight", (tok_w, tok_w))
        w(f"{ap}.proj_v.weight", (tok_w, tok_w))
        w(f"{ap}.proj_g.weight", (tok_w, tok_w))
        w(f"{ap}.proj_o.weight", (tok_w, tok_w))

        w(f"{lp}.output_projection_linear.weight", (tok_w, tok_w))
        w(f"{lp}.output_projection_linear.bias", (tok_w,))

        tp = f"{lp}.transition"
        ln(f"{tp}.adaln.s_norm", tok_w, bias=False)
        w(f"{tp}.adaln.s_scale.weight", (tok_w, tok_w))
        w(f"{tp}.adaln.s_scale.bias", (tok_w,))
        w(f"{tp}.adaln.s_bias.weight", (tok_w, tok_w))
        w(f"{tp}.swish_gate.0.weight", (4 * tok_w, tok_w))
        w(f"{tp}.a_to_b.weight", (2 * tok_w, tok_w))
        w(f"{tp}.b_to_a.weight", (tok_w, 2 * tok_w))
        w(f"{tp}.output_projection.0.weight", (tok_w, tok_w))
        w(f"{tp}.output_projection.0.bias", (tok_w,))

    return Boltz2Params(tensors, boltz2_bind.repack(tensors))


def _make_tiny_boltz2_sym_batch(
    m: int,
    unit_len: int,
    cfg: Boltz2Config,
    *,
    pad_extra: int = 3,
    compact: bool = True,
    seed: int = 104,
) -> dict[str, torch.Tensor]:
    """Build a valid symmetric Boltz-2 batch with trailing padded tokens."""
    g = torch.Generator().manual_seed(seed)
    n_val = m * unit_len
    n_pad = n_val + pad_extra
    q_win = cfg.atoms_per_window_queries
    n_atoms_real = n_val * 2
    n_atoms = ((n_atoms_real + q_win - 1) // q_win) * q_win

    tok_mask = torch.zeros((1, n_pad), dtype=torch.float32)
    tok_mask[0, :n_val] = 1.0
    asym = torch.zeros((1, n_pad), dtype=torch.long)
    ent = torch.zeros((1, n_pad), dtype=torch.long)
    sym = torch.zeros((1, n_pad), dtype=torch.long)
    res_idx = torch.zeros((1, n_pad), dtype=torch.long)
    tok_idx = torch.zeros((1, n_pad), dtype=torch.long)
    asym[0, :n_val] = torch.arange(m, dtype=torch.long).repeat_interleave(unit_len)
    sym[0, :n_val] = torch.arange(m, dtype=torch.long).repeat_interleave(unit_len)
    res_idx[0, :n_val] = torch.arange(unit_len, dtype=torch.long).repeat(m)
    tok_idx[0, :n_val] = torch.arange(n_val, dtype=torch.long)

    atom_mask = torch.zeros((1, n_atoms), dtype=torch.float32)
    atom_mask[0, :n_atoms_real] = 1.0
    ref_pos = torch.randn((1, n_atoms, 3), generator=g, dtype=torch.float32) * atom_mask[..., None]
    ref_charge = torch.zeros((1, n_atoms), dtype=torch.float32)
    ref_element = torch.zeros((1, n_atoms, 128), dtype=torch.float32)
    ref_element[0, :n_atoms_real, 6] = 1.0
    ref_atom_name_chars = torch.zeros((1, n_atoms, 4, 64), dtype=torch.float32)
    ref_atom_name_chars[0, :n_atoms_real, 0, 1] = 1.0
    ref_space_uid = torch.zeros((1, n_atoms), dtype=torch.long)
    a2t_idx = torch.full((1, n_atoms), -1, dtype=torch.long)
    for t in range(n_val):
        a2t_idx[0, 2 * t] = t
        a2t_idx[0, 2 * t + 1] = t
        ref_space_uid[0, 2 * t] = t
        ref_space_uid[0, 2 * t + 1] = t

    feats: dict[str, torch.Tensor] = {
        "token_pad_mask": tok_mask,
        "asym_id": asym,
        "entity_id": ent,
        "sym_id": sym,
        "residue_index": res_idx,
        "token_index": tok_idx,
        "cyclic_period": torch.zeros((1, n_pad), dtype=torch.long),
        "atom_pad_mask": atom_mask,
        "ref_pos": ref_pos,
        "ref_charge": ref_charge,
        "ref_element": ref_element,
        "ref_atom_name_chars": ref_atom_name_chars,
        "ref_space_uid": ref_space_uid,
    }
    if compact:
        feats["atom_to_token_idx"] = a2t_idx.to(torch.int32)
    else:
        a2t = torch.zeros((1, n_atoms, n_pad), dtype=torch.float32)
        for a_i in range(n_atoms_real):
            a2t[0, a_i, int(a2t_idx[0, a_i].item())] = 1.0
        feats["atom_to_token"] = a2t
    return feats


def run_stage_check() -> dict[str, Any]:
    """Verify GCD stoichiometry + AF3 & Boltz-2 Stage 1B factored diffusion conditioning exactness (< 1e-4 FP32)."""
    torch.manual_seed(104)
    cpu = torch.device("cpu")
    metrics: dict[str, Any] = {}

    # 1. AF3 factored diffusion static + token transformer exactness for M=2/3 unwrapped Toeplitz & M=3 cyclic
    af3_params = _make_tiny_af3_diffusion_params()
    af3_head = AF3ParamScope(af3_params, af3_dm.HEAD_SCOPE)
    for m_copies, unit_len, use_cyclic in ((2, 5, False), (3, 5, False), (3, 5, True)):
        batch = _make_tiny_af3_sym_batch(m_copies, unit_len, pad_extra=3, seed=104 + m_copies)
        layout = build_orbit_layout_from_batch("af3", batch, device=cpu, use_cyclic_relsym=use_cyclic)
        assert layout is not None
        n_pad = layout.n_pad
        z_orb_init = torch.randn((layout.k_orb, unit_len, unit_len, 32), dtype=torch.float32) * 0.3
        pair_dense = torch.zeros((n_pad, n_pad, 32), dtype=torch.float32)
        expand_orbit_layout_to_pair(z_orb_init, pair_dense, layout)
        single = torch.randn((n_pad, 32), dtype=torch.float32) * 0.3
        emb = {"pair": pair_dense, "single": single}

        rel_ctx = _patched_attrs(_cyclic_relsym_patches_g104("af3", layout)) if use_cyclic else contextlib.nullcontext()
        with rel_ctx:
            ref_static = af3_dm.diffusion_static(
                af3_head, batch, emb, attention_backend=None, token_bias_projection="cublas", cache_dtype=torch.float32,
            )
            act_in = torch.randn((2, n_pad, 64), dtype=torch.float32) * 0.3
            sc_in = torch.randn((n_pad, 32), dtype=torch.float32) * 0.3
            mask_in = batch["seq_mask"].float().expand(2, n_pad)
            ref_tr = af3_dm.diffusion_transformer(
                af3_head.child("transformer"), act_in, mask_in, sc_in, None,
                pair_logits=ref_static.token_pair_logits, attention_backend=None,
            )

        with patch_gate104_stage1_runtime(
            "af3", layout=layout, l_orb_dtype=torch.float32, use_cyclic_relsym=use_cyclic, patch_pairformer=False,
        ) as st:
            got_static = af3_dm.diffusion_static(
                af3_head, batch, emb, attention_backend=None, token_bias_projection="cublas", cache_dtype=torch.float32,
            )
            got_tr = af3_dm.diffusion_transformer(
                af3_head.child("transformer"), act_in, mask_in, sc_in, None,
                pair_logits=got_static.token_pair_logits, attention_backend=None,
            )

        assert st["diffusion_static_calls"] == 1 and st["diffusion_token_attn_calls"] == 1
        atom_diff = float((got_static.atoms.pair_cond - ref_static.atoms.pair_cond).abs().max().item())
        enc_l_diff = float((got_static.atoms.encoder_pair_logits - ref_static.atoms.encoder_pair_logits).abs().max().item())
        tr_diff = float((got_tr[:, : m_copies * unit_len] - ref_tr[:, : m_copies * unit_len]).abs().max().item())
        assert atom_diff < 1e-4, f"AF3 M={m_copies} atom pair_cond diff: {atom_diff}"
        assert enc_l_diff < 1e-4, f"AF3 M={m_copies} atom encoder logits diff: {enc_l_diff}"
        assert tr_diff < 1e-4, f"AF3 M={m_copies} diffusion_transformer diff: {tr_diff}"
        metrics[f"af3_M{m_copies}_{layout.group_type}"] = {
            "atom_pair_max_abs": round(atom_diff, 8),
            "atom_enc_logits_max_abs": round(enc_l_diff, 8),
            "transformer_max_abs": round(tr_diff, 8),
        }

    # 2. Boltz-2 factored diffusion conditioning + token transformer exactness for M=2/3 unwrapped Toeplitz & M=3 cyclic
    b2_cfg = Boltz2Config(
        token_s=16, token_z=16, atom_s=16, atom_z=8,
        atom_encoder_depth=1, atom_decoder_depth=1, atom_heads=2,
        token_transformer_depth=2, token_transformer_heads=4,
        atoms_per_window_queries=8, atoms_per_window_keys=16,
    )
    b2_params = _make_tiny_boltz2_diffusion_params(b2_cfg)
    for m_copies, unit_len, use_cyclic in ((2, 5, False), (3, 5, False), (3, 5, True)):
        feats = _make_tiny_boltz2_sym_batch(m_copies, unit_len, b2_cfg, pad_extra=3, compact=True, seed=204 + m_copies)
        layout = build_orbit_layout_from_batch("boltz2", feats, device=cpu, use_cyclic_relsym=use_cyclic)
        assert layout is not None
        n_pad = layout.n_pad
        z_orb_init = torch.randn((layout.k_orb, unit_len, unit_len, b2_cfg.token_z), dtype=torch.float32) * 0.3
        z_dense = torch.zeros((n_pad, n_pad, b2_cfg.token_z), dtype=torch.float32)
        expand_orbit_layout_to_pair(z_orb_init, z_dense, layout)
        s_tr = torch.randn((1, n_pad, b2_cfg.token_s), dtype=torch.float32) * 0.3

        rel_ctx = _patched_attrs(_cyclic_relsym_patches_g104("boltz2", layout)) if use_cyclic else contextlib.nullcontext()
        with rel_ctx:
            rel_dense = boltz2_embedders.relative_position_encoding(b2_params.scope("rel_pos"), feats)
            ref_cond = boltz2_dm.diffusion_conditioning(
                b2_params, s_tr, z_dense[None], rel_dense, feats, mode="store", backend="torch", config=b2_cfg,
            )
            a_in = torch.randn((3, n_pad, 2 * b2_cfg.token_s), dtype=torch.float32) * 0.3
            s_in = torch.randn((3, n_pad, 2 * b2_cfg.token_s), dtype=torch.float32) * 0.3
            mask_in = feats["token_pad_mask"].repeat_interleave(3, 0).float()
            ref_tr = boltz2_dm.token_transformer(
                b2_params.scope(f"{boltz2_dm.SCORE_MODEL}.token_transformer"),
                a_in, s_in, ref_cond, mask_in, multiplicity=3,
            )

        with patch_gate104_stage1_runtime(
            "boltz2", layout=layout, l_orb_dtype=torch.float32, use_cyclic_relsym=use_cyclic, patch_pairformer=False,
        ) as st:
            got_cond = boltz2_dm.diffusion_conditioning(
                b2_params, s_tr, z_dense, None, feats, mode="store", backend="torch", config=b2_cfg,
            )
            got_tr = boltz2_dm.token_transformer(
                b2_params.scope(f"{boltz2_dm.SCORE_MODEL}.token_transformer"),
                a_in, s_in, got_cond, mask_in, multiplicity=3,
            )

        assert st["diffusion_static_calls"] == 1 and st["diffusion_token_attn_calls"] == 1
        assert got_cond.pair_norm is None
        enc_diff = float((got_cond.atom_enc_bias - ref_cond.atom_enc_bias).abs().max().item())
        dec_diff = float((got_cond.atom_dec_bias - ref_cond.atom_dec_bias).abs().max().item())
        tr_diff = float((got_tr[:, : m_copies * unit_len] - ref_tr[:, : m_copies * unit_len]).abs().max().item())
        assert enc_diff < 1e-4, f"Boltz-2 M={m_copies} atom_enc_bias diff: {enc_diff}"
        assert dec_diff < 1e-4, f"Boltz-2 M={m_copies} atom_dec_bias diff: {dec_diff}"
        assert tr_diff < 1e-4, f"Boltz-2 M={m_copies} token_transformer diff: {tr_diff}"
        metrics[f"boltz2_M{m_copies}_{layout.group_type}"] = {
            "atom_enc_bias_max_abs": round(enc_diff, 8),
            "atom_dec_bias_max_abs": round(dec_diff, 8),
            "transformer_max_abs": round(tr_diff, 8),
        }

    res = {"status": "PASS", "stage1_exactness": metrics}
    print(json.dumps(res, indent=2), flush=True)
    return res


# ------------------------------------------------------------------ CLI


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Gate 104: Whole-Pipeline Symmetry-Factored Co-Folding Benchmark (Stage 0 + Stage 1B)",
    )
    p.add_argument("--stage", choices=VALID_STAGES, required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--folds-dir", type=Path, default=None)
    p.add_argument("--ctrl-folds-dir", type=Path, default=Path(DEFAULT_CTRL_FOLDS_DIR))
    p.add_argument("--prepared-dir", default="/home/tae/protein-sequence-input-data")
    p.add_argument("--cases", default="8k_8vb4")
    p.add_argument("--scan-cases", default=",".join(DEFAULT_STAGE0_SCAN_CASES))
    p.add_argument("--models", default="af3,boltz2")
    p.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--backend", default="cute")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--weights", default=None)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--bmm-dtype", default="bf16", choices=("bf16", "fp32", "auto"))
    p.add_argument("--channel-chunk", type=int, default=gate103.FAST_TRIMUL_CHANNEL_CHUNK)
    p.add_argument("--af3-l-orb-dtype", default="fp32", choices=("bf16", "fp32"))
    p.add_argument("--boltz2-l-orb-dtype", default="fp32", choices=("fp32", "bf16"))
    p.add_argument("--l-orb-offload", default=DEFAULT_L_ORB_OFFLOAD, choices=VALID_L_ORB_OFFLOAD_MODES)
    p.add_argument("--l-orb-offload-max-gib", type=float, default=DEFAULT_L_ORB_OFFLOAD_MAX_GIB)
    p.add_argument("--l-orb-prefetch-depth", type=int, default=DEFAULT_L_ORB_PREFETCH_DEPTH)
    p.add_argument("--resume", action="store_true")
    # Stage 0 profiler args
    p.add_argument("--profile-recycles", type=int, default=0)
    p.add_argument("--profile-samples", type=int, default=1)
    p.add_argument("--profile-steps", type=int, default=2)
    p.add_argument("--skip-gpu-profile", action="store_true")
    # Scoring args (default --score-workers 1 to avoid /dev/shm multiprocessing failures)
    p.add_argument("--usalign", default=DEFAULT_USALIGN_BIN)
    p.add_argument("--monlib", type=Path, default=Path(DEFAULT_MONLIB_DIR))
    p.add_argument("--dockq-bin", default=None)
    p.add_argument("--dockq-n-cpu", type=int, default=4)
    p.add_argument("--score-workers", type=int, default=1)
    # Worker-only args
    p.add_argument("--worker-model", default=None)
    p.add_argument("--worker-arm", default=None)
    p.add_argument("--worker-case", default=None)
    p.add_argument("--worker-pdb-id", default="")
    p.add_argument("--worker-tokens", type=int, default=0)
    p.add_argument("--worker-batch", default=None)
    p.add_argument("--worker-cell-dir", default=None)
    p.add_argument("--worker-ref-cif", default="")
    p.add_argument("--worker-fold-input", default="")
    p.add_argument("--recycles", type=int, default=10)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stage == "check":
        run_stage_check()
        return 0
    if args.stage == "worker_l4":
        return _run_worker_l4(args)
    if args.out is None:
        raise ValueError("--out is required")
    if args.stage == "profile_s0":
        run_stage_profile_s0(args)
    elif args.stage == "bench_l4":
        run_stage_bench_l4(args)
    elif args.stage == "score_l3":
        run_stage_score_l3(args)
    elif args.stage == "bench_and_score":
        run_stage_bench_l4(args)
        run_stage_score_l3(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
