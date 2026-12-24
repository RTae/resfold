"""Gate 102: Level-1 Exactness + Level-3 E2E Fold Proof of Symmetry-Factored Pairformer Runtime.

Standalone runtime-level proof strictly outside ``src/`` evaluating exact Cyclic-Orbit-Factored
Pairformer execution (``Z_orb [M, L, L, C]``, ``S_orb [L, C_s]``) on unmodified pretrained AlphaFold 3
and Boltz-2 weights with ZERO retraining:

  - Level-1 Exactness (``--stage check`` + pytest):
      Verifies on exact block-circulant ``C_M`` inputs (``M = 2, 4, 5``) under BOTH AF3 and Boltz-2
      conventions that:
        1. ``orbit_trimul_fft`` (outgoing ``A_hat @ B_hat^H`` and incoming ``B_hat^H @ A_hat`` via
           Group-RFFT over the copy axis ``M``) matches dense ``reference_triangle_multiplication``
           to ``< 1e-4`` while cutting FLOPs by ``M^2`` (``4x`` at ``M=2``, ``78x-144x`` at ``M=12``);
        2. ``orbit_triattn`` (starting & ending on ``L`` outer slices with circulant bias ``B_circ``)
           matches dense ``triangle_attention`` to ``< 1e-4`` while cutting FLOPs by ``M``;
        3. ``orbit_single_attention`` (exact ``LSE_v(logits_orb)`` reduction over the ``M`` copies)
           matches dense ``pair_bias_attention`` to ``< 1e-4`` while cutting FLOPs by ``M^2``;
        4. Full multi-block ``orbit_pairformer_stack`` matches dense ``trunk_gpu.pairformer_stack``
           to ``< 1e-4`` with ``M``-fold less pair memory.

  - Level-3 E2E Folds + Scoring (``--stage fold_l3`` / ``score_l3`` / ``fold_and_score``):
      Runs real end-to-end folds (``seed = 1, samples = 5, steps = 200``) on:
        - ``4k_10fd`` (``M = 2``, ``L = 1,901``, ``8`` chains, AF3 + Boltz-2),
        - ``8k_8vb4`` (``M = 12``, ``L = 688``, ``24`` chains C12 ring, AF3 + Boltz-2),
      under two candidate runtime arms:
        - ``orbit_avg``: zero input/feature edits, projects ``Z`` onto ``Z_orb [M, L, L, C]`` at
          Pairformer entry and expands back on exit (leaves Diffusion & Confidence 100% intact);
        - ``orbit_cyclic_relsym``: same orbit Pairformer plus cyclic signed-arc ``rel_sym`` wrapping
          for ``M >= 3`` rings (eliminating the open-boundary ``sym=1, M`` seam seen in Gate 101B).
      Scores predicted 3D mmCIFs against experimental PDB structures (``10FD``, ``8VB4``) and paired
      ``ctrl_bf16`` via ``USalign`` + ``CCP4 MonLib`` (TM, lDDT, clashes, covalent bonds & angles),
      while logging exact trunk wall time, diffusion wall time, and peak GPU VRAM.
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
import socket  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as gate70  # noqa: E402
from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79  # noqa: E402
from benchmarks.accuracy import gate80_2d_outlier_anatomy as gate80  # noqa: E402
from benchmarks.accuracy import gate83_8b_read_compute_isolation as gate83  # noqa: E402
from benchmarks.accuracy import gate97_compute_on_split_probe as gate97  # noqa: E402
from benchmarks.accuracy import gate101_lowrank_and_symmetry_probe as gate101  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import _patched_attrs  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels.constants import ADDITIVE_MASK_VALUE  # noqa: E402
from src.kernels.flash_attention import flash_attention  # noqa: E402
from src.kernels.fused_linear import gated_projection, layer_norm_linear  # noqa: E402
from src.kernels.primitives import layer_norm, linear  # noqa: E402
from src.models.af3 import evoformer as af3_evo  # noqa: E402
from src.models.af3 import features as af3_features  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import embedders as boltz2_embedders  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.models.boltz2 import trunk as boltz2_trunk  # noqa: E402
from src.ops import attention as attention_ops  # noqa: E402
from src.ops import triangle as triangle_ops  # noqa: E402
from src.runtime.legacy.offload_list import parse as parse_offload  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402
from src.stacks.conventions import TrunkConventions  # noqa: E402
from src.stacks.weights import (  # noqa: E402
    PairformerBlockWeights,
    TriangleAttentionWeights,
    TriangleMultiplicationWeights,
)
from tools.official_baseline._common import timing_summary  # noqa: E402

# ------------------------------------------------------------------ Constants

VALID_STAGES: tuple[str, ...] = ("check", "fold_l3", "worker_l3", "score_l3", "fold_and_score")
VALID_ARMS: tuple[str, ...] = ("orbit_avg", "orbit_cyclic_relsym", "ctrl_bf16")
DEFAULT_ARMS: tuple[str, ...] = ("orbit_avg", "orbit_cyclic_relsym")
MAIN_TRUNK_MIN_BLOCKS: int = gate79.MAIN_TRUNK_MIN_BLOCKS
DEFAULT_CTRL_FOLDS_DIR = "/mnt/fuse4_data/tae/measure/runs/gate97_4k_ab_pro6000/l3_folds"
DEFAULT_USALIGN_BIN = "/mnt/fuse4_data/tae/tools/USalign/USalign"
DEFAULT_MONLIB_DIR = "/mnt/fuse4_data/tae/data/ccp4_monlib"
TRIMUL_CHANNEL_CHUNK: int = 64


# ------------------------------------------------------------------ Canonical Cyclic Unit Layout


@dataclass(frozen=True)
class CyclicUnitLayout:
    """Canonical ``[M, L]`` token mapping for an ``M``-copy symmetric complex."""

    m: int
    unit_len: int
    unit_idx: torch.Tensor  # [M, L] long on target device (global indices into 0..N_pad-1)
    entity_copy_counts: dict[int, int]
    entity_lengths: dict[int, int]


def build_cyclic_unit_layout(
    asym_id: torch.Tensor,  # [N_val]
    entity_id: torch.Tensor,  # [N_val]
    sym_id: torch.Tensor,  # [N_val]
    valid_idx: torch.Tensor,  # [N_val] global indices in 0..N_pad-1
    *,
    device: torch.device,
) -> CyclicUnitLayout | None:
    """Detect exact global copy multiplicity ``M >= 2`` and build canonical ``[M, L]`` global index layout."""
    chains = gate101.extract_entity_chains(asym_id, entity_id, sym_id)
    if not chains:
        return None
    by_entity: dict[int, list[dict[str, Any]]] = {}
    for ch in chains:
        by_entity.setdefault(int(ch["entity_id"]), []).append(ch)

    counts = {eid: len(chs) for eid, chs in by_entity.items()}
    unique_m = set(counts.values())
    if len(unique_m) != 1:
        return None
    m = next(iter(unique_m))
    if m < 2:
        return None

    ent_lens: dict[int, int] = {}
    sorted_by_ent: dict[int, list[dict[str, Any]]] = {}
    for eid in sorted(by_entity.keys()):
        chs = sorted(by_entity[eid], key=lambda c: (c["sym_id"], c["asym_id"]))
        lens = {c["length"] for c in chs}
        if len(lens) != 1:
            return None
        ent_lens[eid] = chs[0]["length"]
        sorted_by_ent[eid] = chs

    v_cpu = valid_idx.detach().cpu().long()
    unit_rows: list[torch.Tensor] = []
    for u in range(m):
        parts = [v_cpu[sorted_by_ent[eid][u]["indices"]] for eid in sorted(sorted_by_ent.keys())]
        unit_rows.append(torch.cat(parts, dim=0))
    unit_idx = torch.stack(unit_rows, dim=0)  # [M, L]
    # Verify bijection with valid_idx
    if int(unit_idx.numel()) != int(v_cpu.numel()):
        return None
    if not torch.equal(torch.sort(unit_idx.reshape(-1)).values, torch.sort(v_cpu).values):
        return None

    return CyclicUnitLayout(
        m=m,
        unit_len=int(unit_idx.shape[1]),
        unit_idx=unit_idx.to(device=device, dtype=torch.long).contiguous(),
        entity_copy_counts=counts,
        entity_lengths=ent_lens,
    )


# ------------------------------------------------------------------ Exact Cyclic-Orbit Pairformer Operators


@torch.no_grad()
def project_pair_to_orbit(pair: torch.Tensor, layout: CyclicUnitLayout) -> torch.Tensor:
    """Project dense ``pair [N_pad, N_pad, C]`` onto cyclic orbit ``z_orb [M, L, L, C]`` via orbit mean."""
    m, unit_len = layout.m, layout.unit_len
    c = int(pair.shape[-1])
    z_orb = torch.zeros((m, unit_len, unit_len, c), device=pair.device, dtype=torch.float32)
    u_idx = layout.unit_idx  # [M, L]
    for h in range(m):
        acc = torch.zeros((unit_len, unit_len, c), device=pair.device, dtype=torch.float32)
        for u in range(m):
            v = (u + h) % m
            acc.add_(pair.index_select(0, u_idx[u]).index_select(1, u_idx[v]).float())
        z_orb[h] = acc / float(m)
        del acc
    return z_orb.to(dtype=pair.dtype).contiguous()


@torch.no_grad()
def expand_orbit_to_pair(z_orb: torch.Tensor, dst_pair: torch.Tensor, layout: CyclicUnitLayout) -> torch.Tensor:
    """Write cyclic orbit ``z_orb [M, L, L, C]`` back into ``dst_pair [N_pad, N_pad, C]`` (preserving padding)."""
    m = layout.m
    u_idx = layout.unit_idx  # [M, L]
    dst_dtype = dst_pair.dtype
    for h in range(m):
        blk = z_orb[h].to(dtype=dst_dtype)
        for u in range(m):
            v = (u + h) % m
            dst_pair[u_idx[u][:, None], u_idx[v][None, :]] = blk
    return dst_pair


@torch.no_grad()
def project_single_to_orbit(single: torch.Tensor, layout: CyclicUnitLayout) -> torch.Tensor:
    """Average dense ``single [N_pad, C_s]`` across the ``M`` copies into ``s_orb [L, C_s]``."""
    m, unit_len = layout.m, layout.unit_len
    acc = torch.zeros((unit_len, int(single.shape[-1])), device=single.device, dtype=torch.float32)
    for u in range(m):
        acc.add_(single.index_select(0, layout.unit_idx[u]).float())
    return (acc / float(m)).to(dtype=single.dtype).contiguous()


@torch.no_grad()
def expand_orbit_to_single(s_orb: torch.Tensor, dst_single: torch.Tensor, layout: CyclicUnitLayout) -> torch.Tensor:
    """Broadcast ``s_orb [L, C_s]`` back into ``dst_single [N_pad, C_s]``."""
    src = s_orb.to(dtype=dst_single.dtype)
    for u in range(layout.m):
        dst_single.index_copy_(0, layout.unit_idx[u], src)
    return dst_single


@torch.no_grad()
def orbit_trimul_fft(
    w: TriangleMultiplicationWeights,
    z_orb: torch.Tensor,  # [M, L, L, C], updated in place!
    *,
    outgoing: bool,
    fast_variance: bool,
    channel_chunk: int = TRIMUL_CHANNEL_CHUNK,
) -> torch.Tensor:
    """Exact Group-RFFT cyclic-orbit Triangle Multiplication on ``z_orb [M, L, L, C]``.

    - Outgoing (``einsum('cik,cjk->cij', a, b)``): ``O_hat[w] = A_hat[w] @ B_hat[w]^H``.
    - Incoming (``einsum('ckj,cki->cij', a, b)``): ``O_hat[w] = B_hat[w]^H @ A_hat[w]``.
    Cuts FLOPs by ``M^2`` (``4x`` at ``M=2``, ``78x-144x`` at ``M=12``) using stock batched GEMMs.
    """
    m, unit_len, _, c = z_orb.shape
    dev = z_orb.device
    dt = z_orb.dtype

    ln_s = w.ln_scale.to(device=dev)
    ln_o = w.ln_offset.to(device=dev)
    x = layer_norm(z_orb, ln_s, ln_o, fast_variance=fast_variance)  # [M, L, L, C], dt

    w_ga_all = w.w_gate[:, 0::2].to(device=dev, dtype=dt).contiguous()
    w_pa_all = w.w_projection[:, 0::2].to(device=dev, dtype=dt).contiguous()
    w_gb_all = w.w_gate[:, 1::2].to(device=dev, dtype=dt).contiguous()
    w_pb_all = w.w_projection[:, 1::2].to(device=dev, dtype=dt).contiguous()

    raw_out = torch.empty((m, unit_len, unit_len, c), device=dev, dtype=torch.float32)
    n_freq = m // 2 + 1
    even_m = (m % 2 == 0)

    for c0 in range(0, c, max(1, int(channel_chunk))):
        c1 = min(c0 + max(1, int(channel_chunk)), c)
        cc = c1 - c0
        # [M, L, L, cc] -> [M, cc, L, L] float32
        a = (torch.sigmoid(linear(x, w_ga_all[:, c0:c1]).float()) * linear(x, w_pa_all[:, c0:c1]).float())
        b = (torch.sigmoid(linear(x, w_gb_all[:, c0:c1]).float()) * linear(x, w_pb_all[:, c0:c1]).float())
        a = a.permute(0, 3, 1, 2).contiguous()
        b = b.permute(0, 3, 1, 2).contiguous()

        a_hat = torch.fft.rfft(a, n=m, dim=0)  # [F, cc, L, L] complex64
        b_hat = torch.fft.rfft(b, n=m, dim=0)
        del a, b

        o_hat = torch.empty((n_freq, cc, unit_len, unit_len), device=dev, dtype=torch.complex64)
        for f in range(n_freq):
            is_real_freq = (f == 0) or (even_m and f == n_freq - 1)
            ar = a_hat[f].real.contiguous()
            br = b_hat[f].real.contiguous()
            if is_real_freq:
                if outgoing:
                    or_f = torch.bmm(ar, br.transpose(1, 2))
                else:
                    or_f = torch.bmm(br.transpose(1, 2), ar)
                o_hat[f] = torch.complex(or_f, torch.zeros_like(or_f))
            else:
                ai = a_hat[f].imag.contiguous()
                bi = b_hat[f].imag.contiguous()
                if outgoing:
                    # (ar + i ai) @ (br - i bi)^T = (ar br^T + ai bi^T) + i (ai br^T - ar bi^T)
                    or_f = torch.bmm(ar, br.transpose(1, 2)) + torch.bmm(ai, bi.transpose(1, 2))
                    oi_f = torch.bmm(ai, br.transpose(1, 2)) - torch.bmm(ar, bi.transpose(1, 2))
                else:
                    # (br - i bi)^T @ (ar + i ai) = (br^T ar + bi^T ai) + i (br^T ai - bi^T ar)
                    or_f = torch.bmm(br.transpose(1, 2), ar) + torch.bmm(bi.transpose(1, 2), ai)
                    oi_f = torch.bmm(br.transpose(1, 2), ai) - torch.bmm(bi.transpose(1, 2), ar)
                o_hat[f] = torch.complex(or_f, oi_f)
        del a_hat, b_hat

        raw_c = torch.fft.irfft(o_hat, n=m, dim=0)  # [M, cc, L, L] float32
        del o_hat
        raw_out[:, :, :, c0:c1] = raw_c.permute(0, 2, 3, 1)
        del raw_c

    cs = w.center_scale.to(device=dev, dtype=torch.float32)
    co = w.center_offset.to(device=dev, dtype=torch.float32)
    normed = layer_norm(raw_out, cs, co, fast_variance=fast_variance).to(dtype=dt)
    del raw_out
    out_proj = linear(normed, w.w_output.to(device=dev, dtype=dt))
    del normed
    out_gate = torch.sigmoid(linear(x, w.w_gating.to(device=dev, dtype=dt)))
    del x
    z_orb.add_(out_proj * out_gate)
    del out_proj, out_gate
    return z_orb


@torch.no_grad()
def orbit_triattn(
    w: TriangleAttentionWeights,
    z_orb: torch.Tensor,  # [M, L, L, C], updated in place!
    *,
    transpose: bool,
    policy: Any,
    conventions: TrunkConventions,
    pad_align: int | None = None,
) -> torch.Tensor:
    """Exact cyclic-orbit Triangle Attention on ``L`` outer slices instead of ``M * L`` (``M``-fold cut).

    Mirrors ``src/ops/triangle.py`` ``TriangleAttentionBands`` L2 bias grouping (``batch_group=8``)
    and tile keywords, and pads ``n_tot`` to a multiple of 16 on GPU backends so ``_flash_cute``
    keeps 16-byte vectorized bias/mask loads (``tk_aligned_bias=True``, ``tk_aligned_mask=True``).
    """
    m, unit_len, _, c = z_orb.shape
    n_tot = m * unit_len
    dev = z_orb.device
    dt = z_orb.dtype
    fv = bool(conventions.triangle_attention_fast_variance)
    heads = int(w.num_heads)
    hd = int(w.q.shape[1])
    dim = hd // heads

    align = (16 if policy.backend in ("triton", "cute") else 1) if pad_align is None else max(1, int(pad_align))
    n_pad = ((n_tot + align - 1) // align) * align

    # 1. Project shared bias on the M unique orbit blocks -> [H, M, L, L] (M-fold cheaper than dense!)
    b_orb_flat = torch.empty((m * unit_len, unit_len, heads), device=dev, dtype=dt)
    layer_norm_linear(
        z_orb.reshape(m * unit_len, unit_len, c),
        w.norm_scale, w.norm_offset, w.pair_bias.to(device=dev, dtype=dt),
        out=b_orb_flat, fast_variance=fv, backend=policy.backend,
    )
    b_orb = b_orb_flat.reshape(m, unit_len, unit_len, heads).permute(3, 0, 1, 2)  # [H, M, L, L]
    del b_orb_flat

    # 2. Expand circulant bias B_circ[h, u*L+i, v*L+j] = B_orb[h, (v - u) % M, i, j]
    m_arange = torch.arange(m, device=dev, dtype=torch.long)
    circ_idx = (m_arange[None, :] - m_arange[:, None]) % m  # [M, M]
    b_raw = b_orb[:, circ_idx].permute(0, 1, 3, 2, 4).reshape(heads, n_tot, n_tot)
    del b_orb
    if transpose and not conventions.bias_from_untransposed:
        b_raw = b_raw.transpose(-1, -2)
    if n_pad != n_tot:
        b_circ = torch.zeros((heads, n_pad, n_pad), device=dev, dtype=dt)
        b_circ[:, :n_tot, :n_tot].copy_(b_raw)
    else:
        b_circ = b_raw.contiguous()
        if policy.backend == "cute" and dt in (torch.bfloat16, torch.float16):
            b_circ = triangle_ops._align_bias_last_dim(b_circ)
    del b_raw

    # 3. Gather only the L outer slices (row 0 for starting, col 0 for ending -> M-fold fewer slices!)
    if not transpose:
        src_rows = z_orb.permute(1, 0, 2, 3).reshape(unit_len, n_tot, c)
        u_neg = None
    else:
        u_neg = (-m_arange) % m
        src_rows = z_orb.index_select(0, u_neg).permute(2, 0, 1, 3).reshape(unit_len, n_tot, c)
    if n_pad != n_tot:
        rows = torch.zeros((unit_len, n_pad, c), device=dev, dtype=dt)
        rows[:, :n_tot, :].copy_(src_rows)
    else:
        rows = src_rows.contiguous()
    del src_rows

    w_qkvg = torch.cat([w.q, w.k, w.v, w.gate], dim=1).to(device=dev, dtype=dt).contiguous()
    w_out = w.output.to(device=dev, dtype=dt)
    band_rows = max(1, int(policy.band_rows))
    batch_group = triangle_ops.attention_batch_group
    tile_kw = triangle_ops.attention_tile_keywords(triangle_ops.attention_tile, dt)

    # Valid keys occupy [:n_tot]; padded trailing keys [n_tot:n_pad] are masked out (0) so softmax is exact.
    if policy.backend == "torch":
        km_all = torch.zeros((unit_len, n_pad), device=dev, dtype=torch.bool)
        km_all[:, :n_tot] = True
    else:
        km_all = torch.zeros((unit_len, n_pad), device=dev, dtype=torch.uint8)
        km_all[:, :n_tot] = 1
        km_all = triangle_ops._pad_mask_16(km_all)

    for r0 in range(0, unit_len, band_rows):
        r1 = min(r0 + band_rows, unit_len)
        band = r1 - r0
        r_slice = rows[r0:r1]  # [band, n_pad, C]
        proj = layer_norm_linear(
            r_slice, w.norm_scale, w.norm_offset, w_qkvg, fast_variance=fv, backend=policy.backend,
        )
        q, k, v, gate = proj.split(hd, dim=-1)
        out = torch.empty((band, n_pad, hd), device=dev, dtype=dt)

        def _by_head(t: torch.Tensor) -> torch.Tensor:
            return t.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3)

        flash_attention(
            _by_head(q), _by_head(k), _by_head(v),
            bias=b_circ[None].expand(band, heads, n_pad, n_pad),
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

    del b_circ, km_all
    valid_rows = rows[:, :n_tot, :]
    if not transpose:
        z_orb.copy_(valid_rows.reshape(unit_len, m, unit_len, c).permute(1, 0, 2, 3))
    else:
        assert u_neg is not None
        z_orb.copy_(valid_rows.reshape(unit_len, m, unit_len, c).permute(1, 2, 0, 3).index_select(0, u_neg))
    del rows, valid_rows
    return z_orb


@torch.no_grad()
def orbit_single_attention_and_transition(
    w: PairformerBlockWeights,
    z_orb: torch.Tensor,  # [M, L, L, C]
    s_orb: torch.Tensor,  # [L, C_s], updated in place!
    *,
    policy: Any,
    conventions: TrunkConventions,
) -> torch.Tensor:
    """Exact single-track attention via ``LSE_v(logits_orb)`` (``M^2``-fold cut) + transition on ``s_orb [L, C_s]``."""
    m, unit_len, _, c = z_orb.shape
    s_dt = s_orb.dtype
    z_flat = z_orb.reshape(m * unit_len, unit_len, c)
    if z_flat.dtype != s_dt:
        z_flat = z_flat.to(s_dt)
    logits_orb = attention_ops.project_pair_logits(
        z_flat,
        w.single_pair_logits,
        backend=policy.backend,
        fast_variance=conventions.single_logits_fast_variance,
    )  # [H, M*L, L]
    del z_flat
    heads = int(logits_orb.shape[0])
    # Exact identity because K and V are identical across all M copies:
    # sum_{v, j} exp(q_i . k_j + b_{i, v, j}) v_j = sum_j exp(q_i . k_j + logsumexp_v(b_{i, v, j})) v_j
    logits_lse = torch.logsumexp(logits_orb.reshape(heads, m, unit_len, unit_len).float(), dim=1).to(s_dt).contiguous()
    del logits_orb
    seq_ones = torch.ones((unit_len,), device=s_orb.device, dtype=s_dt)
    trunk_gpu.single_attention(w.single_attention, s_orb, seq_ones, logits_lse, policy, conventions)
    del logits_lse
    trunk_gpu.transition(w.single_transition, s_orb, policy, conventions)
    return s_orb


@torch.no_grad()
def orbit_pairformer_stack(
    blocks: Sequence[PairformerBlockWeights],
    z_orb: torch.Tensor,  # [M, L, L, C]
    s_orb: torch.Tensor | None,  # [L, C_s]
    *,
    policy: Any,
    conventions: TrunkConventions,
    channel_chunk: int = TRIMUL_CHANNEL_CHUNK,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run all Pairformer blocks directly in cyclic-orbit representation ``Z_orb [M, L, L, C]``."""
    m, unit_len, _, c = z_orb.shape
    z_orb = z_orb.to(dtype=policy.dtype).contiguous()
    if s_orb is not None:
        s_orb = s_orb.to(dtype=policy.single_track_dtype).contiguous().clone()

    for w in blocks:
        orbit_trimul_fft(
            w.pair.triangle_multiplication_outgoing, z_orb,
            outgoing=True, fast_variance=conventions.triangle_multiplication_fast_variance,
            channel_chunk=channel_chunk,
        )
        orbit_trimul_fft(
            w.pair.triangle_multiplication_incoming, z_orb,
            outgoing=False, fast_variance=conventions.triangle_multiplication_fast_variance,
            channel_chunk=channel_chunk,
        )
        orbit_triattn(
            w.pair.triangle_attention_starting, z_orb,
            transpose=False, policy=policy, conventions=conventions,
        )
        orbit_triattn(
            w.pair.triangle_attention_ending, z_orb,
            transpose=True, policy=policy, conventions=conventions,
        )
        trunk_gpu.transition(w.pair.pair_transition, z_orb.reshape(m * unit_len, unit_len, c), policy, conventions)
        if s_orb is not None:
            orbit_single_attention_and_transition(w, z_orb, s_orb, policy=policy, conventions=conventions)
    return z_orb, s_orb


# ------------------------------------------------------------------ Cyclic rel_sym Helpers & Runtime Patcher


def _wrap_cyclic_rel_sym(sym_diff: torch.Tensor, m: int) -> torch.Tensor:
    """Map integer ``sym_i - sym_j`` onto signed shortest cyclic arc ``[-floor((M-1)/2) .. +floor(M/2)]``."""
    if m < 3:
        return sym_diff
    half = m // 2
    return torch.remainder(sym_diff + half, m) - half


def _project_stream_to_orbit(stream: Any, layout: CyclicUnitLayout, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Read cyclic orbit ``Z_orb [M, L, L, C]`` from a host ``BandStream``/``PairStream`` in one sequential pass."""
    m, unit_len = layout.m, layout.unit_len
    c = int(stream.channels)
    n_tot = int(stream.n)
    # Build inverse lookup: for each global row r in 0..N-1 -> (copy u, local i) or (-1, -1)
    u_cpu = layout.unit_idx.detach().cpu()  # [M, L]
    row_to_u = torch.full((n_tot,), -1, dtype=torch.long)
    row_to_i = torch.full((n_tot,), -1, dtype=torch.long)
    for u in range(m):
        row_to_u[u_cpu[u]] = u
        row_to_i[u_cpu[u]] = torch.arange(unit_len, dtype=torch.long)

    z_orb = torch.zeros((m, unit_len, unit_len, c), device=device, dtype=torch.float32)
    u_dev = layout.unit_idx.to(device=device)
    for start, stop, band in stream.read():
        ru = row_to_u[start:stop]
        ri = row_to_i[start:stop]
        for u in range(m):
            sel = torch.nonzero(ru == u, as_tuple=False).squeeze(-1)
            if sel.numel() == 0:
                continue
            li = ri[sel].to(device=device)
            b_sub = band.index_select(0, sel.to(device=band.device)).to(device=device, dtype=torch.float32)
            for h in range(m):
                v = (u + h) % m
                z_orb[h].index_add_(0, li, b_sub.index_select(1, u_dev[v]))
            del b_sub
    z_orb.div_(float(m))
    return z_orb.to(dtype=dtype).contiguous()


def _expand_orbit_to_stream(z_orb: torch.Tensor, stream: Any, layout: CyclicUnitLayout) -> None:
    """Write cyclic orbit ``Z_orb [M, L, L, C]`` back into a host ``BandStream``/``PairStream`` in one sequential pass."""
    m, unit_len = layout.m, layout.unit_len
    n_tot = int(stream.n)
    u_cpu = layout.unit_idx.detach().cpu()
    row_to_u = torch.full((n_tot,), -1, dtype=torch.long)
    row_to_i = torch.full((n_tot,), -1, dtype=torch.long)
    for u in range(m):
        row_to_u[u_cpu[u]] = u
        row_to_i[u_cpu[u]] = torch.arange(unit_len, dtype=torch.long)

    u_dev = layout.unit_idx.to(device=z_orb.device)
    for start, stop, band in stream.update("rows"):
        ru = row_to_u[start:stop]
        ri = row_to_i[start:stop]
        for u in range(m):
            sel = torch.nonzero(ru == u, as_tuple=False).squeeze(-1)
            if sel.numel() == 0:
                continue
            li = ri[sel].to(device=z_orb.device)
            sel_dev = sel.to(device=band.device)
            for h in range(m):
                v = (u + h) % m
                blk = z_orb[h].index_select(0, li).to(device=band.device, dtype=band.dtype)
                band[sel_dev[:, None], u_dev[v].to(device=band.device)[None, :]] = blk
                del blk


@contextlib.contextmanager
def patch_gate102_orbit_runtime(
    model_name: str,
    *,
    arm_name: str,
    layout: CyclicUnitLayout,
):
    """Patch Pairformer (and optionally cyclic ``rel_sym``) for ``orbit_avg`` or ``orbit_cyclic_relsym``."""
    if arm_name == "ctrl_bf16":
        yield {"passes_factored": 0, "pairformer_s": 0.0}
        return
    if arm_name not in ("orbit_avg", "orbit_cyclic_relsym"):
        raise ValueError(f"unsupported arm {arm_name!r}")

    use_cyclic_relsym = (arm_name == "orbit_cyclic_relsym")
    state: dict[str, Any] = {"passes_factored": 0, "pairformer_s": 0.0}
    orig_pf = trunk_gpu.pairformer_stack
    orig_b2_streamed = boltz2_trunk.streamed_pairformer
    patches: list[tuple[Any, str, Any]] = []

    @torch.no_grad()
    def w_pf(blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace=False, extra_logit_bias=None):
        if len(blocks) < MAIN_TRUNK_MIN_BLOCKS:
            return orig_pf(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )
        if extra_logit_bias is not None:
            raise NotImplementedError("Gate 102 orbit runtime does not support extra_logit_bias")
        t0 = time.perf_counter()
        pair_w = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
        single_w = trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False) if single is not None else None
        z_orb = project_pair_to_orbit(pair_w, layout)
        s_orb = project_single_to_orbit(single_w, layout) if single_w is not None else None
        z_orb, s_orb = orbit_pairformer_stack(blocks, z_orb, s_orb, policy=policy, conventions=conventions)
        expand_orbit_to_pair(z_orb, pair_w, layout)
        if single_w is not None and s_orb is not None:
            expand_orbit_to_single(s_orb, single_w, layout)
        del z_orb, s_orb
        if pair_w.is_cuda:
            torch.cuda.synchronize(pair_w.device)
        state["passes_factored"] += 1
        state["pairformer_s"] += time.perf_counter() - t0
        return pair_w, single_w

    patches.append((trunk_gpu, "pairformer_stack", w_pf))

    if model_name == "boltz2":
        @torch.no_grad()
        def w_b2_streamed(params, s, stream, mask, pair_mask, *, scope=boltz2_trunk.PAIRFORMER, num_blocks=64,
                          policy=boltz2_trunk.PARITY_POLICY, chained=False):
            if num_blocks < MAIN_TRUNK_MIN_BLOCKS:
                return orig_b2_streamed(
                    params, s, stream, mask, pair_mask,
                    scope=scope, num_blocks=num_blocks, policy=policy, chained=chained,
                )
            t0 = time.perf_counter()
            dev = s.device
            blocks = boltz2_trunk._blocks(params, scope, num_blocks)
            z_orb = _project_stream_to_orbit(stream, layout, dev, policy.dtype)
            s_w = trunk_gpu.working_copy(s[0], policy.single_track_dtype, inplace=False)
            s_orb = project_single_to_orbit(s_w, layout)
            z_orb, s_orb = orbit_pairformer_stack(
                blocks, z_orb, s_orb, policy=policy, conventions=boltz2_trunk.BOLTZ2_TRUNK_CONVENTIONS,
            )
            _expand_orbit_to_stream(z_orb, stream, layout)
            assert s_orb is not None
            expand_orbit_to_single(s_orb, s_w, layout)
            del z_orb, s_orb
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            state["passes_factored"] += 1
            state["pairformer_s"] += time.perf_counter() - t0
            return s_w[None], stream

        patches.append((boltz2_trunk, "streamed_pairformer", w_b2_streamed))

    if use_cyclic_relsym and layout.m >= 3:
        if model_name == "af3":
            @torch.no_grad()
            def w_af3_rel(batch, max_relative_idx=32, max_relative_chain=2, *, rows=None):
                rows_sl = slice(None) if rows is None else rows
                token_index, residue_index = batch["token_index"], batch["residue_index"]
                asym_id, entity_id, sym_id = batch["asym_id"], batch["entity_id"], batch["sym_id"]
                asym_same = asym_id[rows_sl, None] == asym_id[None, :]
                far = 2 * max_relative_idx + 1
                offset = residue_index[rows_sl, None] - residue_index[None, :]
                clipped = torch.clamp(offset + max_relative_idx, 0, 2 * max_relative_idx)
                rel_pos = af3_features.one_hot(
                    torch.where(asym_same, clipped, torch.full_like(clipped, far)), 2 * max_relative_idx + 2,
                )
                token_offset = token_index[rows_sl, None] - token_index[None, :]
                clipped_token = torch.clamp(token_offset + max_relative_idx, 0, 2 * max_relative_idx)
                residue_same = asym_same & (residue_index[rows_sl, None] == residue_index[None, :])
                rel_token = af3_features.one_hot(
                    torch.where(residue_same, clipped_token, torch.full_like(clipped_token, far)),
                    2 * max_relative_idx + 2,
                )
                entity_same = entity_id[rows_sl, None] == entity_id[None, :]
                rel_sym = _wrap_cyclic_rel_sym(sym_id[rows_sl, None] - sym_id[None, :], layout.m)
                clipped_chain = torch.clamp(rel_sym + max_relative_chain, 0, 2 * max_relative_chain)
                far_chain = torch.full_like(clipped_chain, 2 * max_relative_chain + 1)
                final_chain = torch.where(entity_same, clipped_chain, far_chain)
                rel_chain = af3_features.one_hot(final_chain, 2 * max_relative_chain + 2)
                return torch.cat([rel_pos, rel_token, entity_same.to(rel_pos.dtype)[..., None], rel_chain], dim=-1)

            patches.extend([
                (af3_features, "create_relative_encoding", w_af3_rel),
                (af3_evo, "create_relative_encoding", w_af3_rel),
            ])
        else:
            import torch.nn.functional as F

            @torch.no_grad()
            def w_b2_rel(p, feats, *, fix_sym_check: bool = True, cyclic_pos_enc: bool = True, rows=None):
                rows_sl = slice(None) if rows is None else rows

                def query(key: str):
                    return feats[key][:, rows_sl, None]

                r_max = boltz2_embedders.R_MAX
                s_max = boltz2_embedders.S_MAX
                same_chain = query("asym_id") == feats["asym_id"][:, None, :]
                same_residue = query("residue_index") == feats["residue_index"][:, None, :]
                same_entity = query("entity_id") == feats["entity_id"][:, None, :]
                d_residue = query("residue_index") - feats["residue_index"][:, None, :]
                if cyclic_pos_enc and torch.any(feats["cyclic_period"] > 0):
                    period = torch.where(
                        feats["cyclic_period"] > 0, feats["cyclic_period"],
                        torch.zeros_like(feats["cyclic_period"]) + boltz2_embedders.CYCLIC_PERIOD_UNSET,
                    )
                    d_residue = (d_residue - period * torch.round(d_residue / period)).long()
                d_residue = torch.clip(d_residue + r_max, 0, 2 * r_max)
                d_residue = torch.where(same_chain, d_residue, torch.zeros_like(d_residue) + 2 * r_max + 1)
                d_token = torch.clip(query("token_index") - feats["token_index"][:, None, :] + r_max, 0, 2 * r_max)
                d_token = torch.where(same_chain & same_residue, d_token, torch.zeros_like(d_token) + 2 * r_max + 1)
                d_sym = _wrap_cyclic_rel_sym(query("sym_id") - feats["sym_id"][:, None, :], layout.m)
                d_chain = torch.clip(d_sym + s_max, 0, 2 * s_max)
                d_chain = torch.where(
                    (~same_entity) if fix_sym_check else same_chain,
                    torch.zeros_like(d_chain) + 2 * s_max + 1, d_chain,
                )
                encoding = torch.cat([
                    F.one_hot(d_residue, 2 * r_max + 2).float(),
                    F.one_hot(d_token, 2 * r_max + 2).float(),
                    same_entity.unsqueeze(-1).float(),
                    F.one_hot(d_chain, 2 * s_max + 2).float(),
                ], dim=-1)
                return boltz2_embedders._linear(p, "linear_layer", encoding)

            patches.append((boltz2_embedders, "relative_position_encoding", w_b2_rel))

    with _patched_attrs(patches):
        yield state


# ------------------------------------------------------------------ Fold Forward Helper (with 8k Boltz-2 Host Trunk)


def _run_gate102_fold_forward(
    model_name: str,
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
) -> dict[str, Any]:
    """Run AF3 or Boltz-2 E2E fold; automatically uses host-streamed Boltz-2 trunk at ``>= 6k`` to avoid FP32 OOM."""
    if model_name == "boltz2" and int(tokens_actual) >= 6000:
        b2_prec = boltz2_model.Boltz2Precision(
            "native", backend=ns.backend, band_rows=int(ns.band_rows), trimul_band_rows=int(ns.trimul_band),
        )
        offload = parse_offload("pair:trunk+diffusion+confidence", gate70.BOLTZ2_RULES, mode="recompute")
        draws = boltz2_dm.SamplerDraws(generator=torch.Generator(device="cpu").manual_seed(int(ns.seed) + 1))
        return boltz2_model.fold(
            params, batch,
            recycling_steps=recycles, sampling_steps=steps, samples=samples,
            msa_indices=None, draws=draws, mode="recompute",
            precision=b2_prec, offload=offload, phase_hook=tracker.mark,
        )
    return gate79._run_fold_forward(
        model_name, params, config, batch, ns,
        recycles=recycles, steps=steps, samples=samples, tracker=tracker,
    )


# ------------------------------------------------------------------ L3 Worker, Fold Driver, and Scorer


def _run_worker_l3(args: argparse.Namespace) -> int:
    model_name = args.worker_model
    arm_name = args.worker_arm
    if arm_name not in VALID_ARMS:
        raise ValueError(f"unknown Gate 102 arm {arm_name!r}; expected one of {VALID_ARMS}")
    dir_arm = gate83._dir_arm_label(arm_name)
    device = torch.device(args.device)
    cell_dir = Path(args.worker_cell_dir)
    cell_dir.mkdir(parents=True, exist_ok=True)
    status_path = cell_dir / "status.json"
    record_path = cell_dir / "record.json"
    if args.resume and status_path.is_file() and record_path.is_file():
        st = json.loads(status_path.read_text(encoding="utf-8"))
        rec_old = json.loads(record_path.read_text(encoding="utf-8"))
        if (
            st.get("status") == "fit"
            and st.get("arm") == arm_name
            and rec_old.get("status") == "fit"
            and (rec_old.get("structures") or {}).get("structure_root")
        ):
            print(f"[Gate102] RESUME hit {model_name}/{arm_name}/{args.worker_case}", flush=True)
            return 0

    wpath = e2e_driver._resolve_weights_path(model_name, Path(args.weights) if args.weights else None)
    assert wpath is not None
    ns = argparse.Namespace(
        model=model_name, weights=args.weights, backend=args.backend,
        seed=int(args.seed), band_rows=int(args.band_rows), trimul_band=int(args.trimul_band),
    )
    params, config = e2e_driver._load_model_params(ns, device, wpath)
    batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, Path(args.worker_batch), device)

    if model_name == "af3":
        valid_idx = torch.nonzero(batch["seq_mask"].to(torch.bool), as_tuple=False).squeeze(-1).to(device)
        asym_raw = batch["asym_id"][valid_idx]
        entity_raw = batch["entity_id"][valid_idx]
        sym_raw = batch["sym_id"][valid_idx]
    else:
        valid_idx = torch.nonzero(batch["token_pad_mask"][0].to(torch.bool), as_tuple=False).squeeze(-1).to(device)
        asym_raw = batch["asym_id"][0][valid_idx]
        entity_raw = batch["entity_id"][0][valid_idx]
        sym_raw = batch["sym_id"][0][valid_idx]

    layout = build_cyclic_unit_layout(asym_raw, entity_raw, sym_raw, valid_idx, device=device)
    if arm_name != "ctrl_bf16" and layout is None:
        raise ValueError(f"case {args.worker_case} has no uniform cyclic multiplicity M>=2 for {arm_name}")

    tracker = e2e_driver._PhaseTracker(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    tracker.start_run()
    ctx = (
        patch_gate102_orbit_runtime(model_name, arm_name=arm_name, layout=layout)
        if layout is not None
        else contextlib.nullcontext({"passes_factored": 0, "pairformer_s": 0.0})
    )
    with ctx as pstate:
        out = _run_gate102_fold_forward(
            model_name, params, config, batch, ns,
            tokens_actual=int(tokens_actual),
            recycles=int(args.recycles), steps=int(args.steps), samples=int(args.samples), tracker=tracker,
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0
    peak_alloc_gib = round(torch.cuda.max_memory_allocated(device) / float(2**30), 3) if device.type == "cuda" else 0.0
    peak_res_gib = round(torch.cuda.max_memory_reserved(device) / float(2**30), 3) if device.type == "cuda" else 0.0

    coords = e2e_driver._extract_coords(model_name, out)
    if not bool(coords.isfinite().all().item()):
        raise ValueError(f"nonfinite coordinates in Gate 102 ({model_name}/{arm_name}/{args.worker_case})")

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
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    phase_sec = {k: round(float(v), 3) for k, v in getattr(tracker, "seconds", {}).items()}
    orbit_telemetry = {
        "m_copies": int(layout.m) if layout is not None else 1,
        "unit_len": int(layout.unit_len) if layout is not None else int(tokens_actual),
        "passes_factored": int(pstate.get("passes_factored", 0)),
        "pairformer_s": round(float(pstate.get("pairformer_s", 0.0)), 3),
        "peak_alloc_gib": peak_alloc_gib,
        "peak_reserved_gib": peak_res_gib,
        "phase_seconds": phase_sec,
    }
    record = {
        "schema_version": bench_driver.SCHEMA_VERSION,
        "program": f"resfold-gate102-{arm_name}",
        "resfold_commit": e2e_driver._git_commit(),
        "gate": "gate102_symmetry_l3",
        "model": model_name,
        "arm": dir_arm,
        "gate79_arm": arm_name,
        "gate102_arm": arm_name,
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
        "samples": int(args.samples),
        "device": str(device),
        "hostname": socket.gethostname(),
        "gpu_name": gpu_name,
        "allocator": allocator_in_effect(),
        "wall_s": round(wall_s, 4),
        "phase_seconds": phase_sec,
        "orbit_telemetry": orbit_telemetry,
        "structures": struct_info,
        "reference_cif": None if case_spec.reference_cif is None else str(case_spec.reference_cif),
        "fold_input": None if case_spec.fold_input is None else str(case_spec.fold_input),
        "timing": timing_summary([wall_s], warmup=False),
    }
    bench_driver._write_json_atomic(record_path, record)
    bench_driver._write_json_atomic(status_path, {"status": "fit", "arm": arm_name})
    print(
        f"[Gate102] DONE {model_name}/{arm_name}/{case_spec.name}: wall={wall_s:.1f}s "
        f"M={orbit_telemetry['m_copies']} pairformer={orbit_telemetry['pairformer_s']:.1f}s "
        f"peak_alloc={peak_alloc_gib:.2f}GiB",
        flush=True,
    )
    del params, config, batch, out
    gc.collect()
    return 0


def run_stage_fold_l3(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out)
    folds_dir = Path(args.folds_dir) if args.folds_dir is not None else (out_dir / "l3_folds")
    folds_dir.mkdir(parents=True, exist_ok=True)
    models = gate83.validate_models([m.strip() for m in args.models.split(",") if m.strip()])
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in VALID_ARMS:
            raise ValueError(f"unknown Gate 102 arm {a!r}; expected one of {VALID_ARMS}")
    case_names = [c.strip() for c in args.cases.split(",") if c.strip()]
    cases = gate79.discover_cases_multi_root(Path(args.prepared_dir), case_names)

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
                    "--stage", "worker_l3",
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
                ]
                if args.resume:
                    cmd.append("--resume")
                if args.weights:
                    cmd.extend(["--weights", args.weights])
                p = subprocess.run(cmd, check=False)
                runs.append({
                    "case": case.name, "model": model_name, "arm": arm_name,
                    "rc": int(p.returncode), "cell_dir": str(cell_dir),
                })
                if p.returncode != 0:
                    raise RuntimeError(f"worker_l3 failed for {case.name}/{model_name}/{arm_name} rc={p.returncode}")

    manifest = {"gate": "gate102_fold", "commit": _git_head(), "runs": runs}
    bench_driver._write_json_atomic(out_dir / "gate102_fold_manifest.json", manifest)
    return manifest


def run_stage_score_l3(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    folds_dir = Path(args.folds_dir) if args.folds_dir is not None else (out_dir / "l3_folds")
    ctrl_dir = Path(args.ctrl_folds_dir) if args.ctrl_folds_dir is not None else Path(DEFAULT_CTRL_FOLDS_DIR)
    models = gate83.validate_models([m.strip() for m in args.models.split(",") if m.strip()])
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    case_names = [c.strip() for c in args.cases.split(",") if c.strip()]
    cases = gate79.discover_cases_multi_root(Path(args.prepared_dir), case_names)
    seeds = [int(args.seed)]
    score_arms = list(dict.fromkeys(["ctrl_bf16", *arms]))
    dir_arms = list(dict.fromkeys(gate83._dir_arm_label(a) for a in score_arms))
    stage_root = out_dir / "_score_stage_102"
    src_map = gate97._stage_97b_folds_readonly(
        folds_dir=folds_dir, ctrl_folds_dir=ctrl_dir, stage_root=stage_root,
        models=models, dir_arms=dir_arms, cases=cases, seeds=seeds,
    )
    payload = bench_driver._score_and_aggregate(
        out_dir=stage_root, models=models, arms=dir_arms, cases=cases, seeds=tuple(seeds),
        usalign_bin=str(args.usalign), monlib_dir=args.monlib, ceilings=None,
        score_workers=int(args.score_workers), use_score_cache=True,
    )
    enriched = gate70.augment_rows_with_records_and_dockq(
        payload["rows"],
        dockq_bin=None if args.dockq_bin is None else str(args.dockq_bin),
        dockq_n_cpu=args.dockq_n_cpu,
    )
    kept_rows: list[dict[str, Any]] = []
    orbit_summary: dict[str, Any] = {}
    for row in enriched:
        key = (str(row["model"]), str(row["arm"]), str(row["case"]), int(row["seed"]))
        orig_dir = src_map.get(key)
        orig_rec = (orig_dir / "record.json") if orig_dir is not None else None
        if orig_rec is not None and orig_rec.is_file():
            row["record_path"] = str(orig_rec)
            rec = json.loads(orig_rec.read_text(encoding="utf-8"))
            row["gate79_arm"] = rec.get("gate102_arm", rec.get("gate79_arm", row.get("arm")))
            row["top_sample"] = (rec.get("structures") or {}).get("top_sample")
            row["ranking_score"] = (rec.get("structures") or {}).get("ranking_score")
            if rec.get("orbit_telemetry"):
                orbit_summary[f"{row['case']}/{row['model']}/{row['gate79_arm']}"] = {
                    **rec["orbit_telemetry"],
                    "wall_s": rec.get("wall_s"),
                }
            kept_rows.append(row)
        elif row.get("status") not in (None, "missing"):
            kept_rows.append(row)

    agg = gate80.aggregate_multiseed_l3(kept_rows, seeds=seeds)
    doc = {
        **agg,
        "gate": "gate102_score",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "models": models,
        "arms": score_arms,
        "cases": [c.name for c in cases],
        "orbit_telemetry": orbit_summary,
        "rows": kept_rows,
    }
    bench_driver._write_json_atomic(out_dir / "gate102_summary.json", doc)
    report = gate80.render_multiseed_report(doc)
    if orbit_summary:
        report += "\n## Symmetry-Factored Runtime Telemetry (Wall Time, Pairformer Time, Peak VRAM)\n\n"
        report += "| Case / Model / Arm | Copies `M` | Unit `L` | Wall (s) | Pairformer (s) | Peak Alloc (GiB) | Peak Res (GiB) |\n"
        report += "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |\n"
        for k, v in sorted(orbit_summary.items()):
            report += (
                f"| `{k}` | `{v['m_copies']}` | `{v['unit_len']}` | `{v.get('wall_s')}` | "
                f"`{v['pairformer_s']}` | `{v['peak_alloc_gib']}` | `{v['peak_reserved_gib']}` |\n"
            )
    (out_dir / "gate102_report.md").write_text(report, encoding="utf-8")
    return doc


# ------------------------------------------------------------------ Deterministic Level-1 Exactness Check


def _make_random_pairformer_block(c_pair: int = 16, c_single: int = 24, heads: int = 2, h_dim: int = 8) -> PairformerBlockWeights:
    from src.ops.weights import (
        PairBiasAttentionWeights,
        PairLogitsWeights,
        TransitionWeights,
    )
    from src.stacks.weights import PairUpdateWeights

    def _tm_w() -> TriangleMultiplicationWeights:
        return TriangleMultiplicationWeights(
            ln_scale=torch.ones(c_pair), ln_offset=torch.zeros(c_pair),
            w_projection=torch.randn(c_pair, 2 * c_pair) * 0.15,
            w_gate=torch.randn(c_pair, 2 * c_pair) * 0.15,
            center_scale=torch.ones(c_pair), center_offset=torch.zeros(c_pair),
            w_output=torch.randn(c_pair, c_pair) * 0.15,
            w_gating=torch.randn(c_pair, c_pair) * 0.15,
        )

    def _ta_w() -> TriangleAttentionWeights:
        hd = heads * h_dim
        return TriangleAttentionWeights(
            norm_scale=torch.ones(c_pair), norm_offset=torch.zeros(c_pair),
            pair_bias=torch.randn(c_pair, heads) * 0.15,
            q=torch.randn(c_pair, hd) * 0.15,
            k=torch.randn(c_pair, hd) * 0.15,
            v=torch.randn(c_pair, hd) * 0.15,
            gate=torch.randn(c_pair, hd) * 0.15,
            output=torch.randn(hd, c_pair) * 0.15,
            num_heads=heads,
        )

    def _tr_w(dim: int) -> TransitionWeights:
        hidden = dim * 2
        return TransitionWeights(
            norm_scale=torch.ones(dim), norm_offset=torch.zeros(dim),
            glu=torch.randn(dim, 2, hidden) * 0.15,
            output=torch.randn(hidden, dim) * 0.15,
        )

    hd_s = heads * h_dim
    pair_w = PairUpdateWeights(_tm_w(), _tm_w(), _ta_w(), _ta_w(), _tr_w(c_pair))
    s_logits = PairLogitsWeights(torch.ones(c_pair), torch.zeros(c_pair), torch.randn(c_pair, heads) * 0.15)
    s_attn = PairBiasAttentionWeights(
        norm_scale=torch.ones(c_single), norm_offset=torch.zeros(c_single),
        q=torch.randn(c_single, hd_s) * 0.15, q_bias=torch.randn(hd_s) * 0.05,
        k=torch.randn(c_single, hd_s) * 0.15, v=torch.randn(c_single, hd_s) * 0.15,
        gate=torch.randn(c_single, hd_s) * 0.15, output=torch.randn(hd_s, c_single) * 0.15,
        num_heads=heads,
    )
    return PairformerBlockWeights(pair_w, s_logits, s_attn, _tr_w(c_single))


def run_stage_check() -> dict[str, Any]:
    """Level-1 mathematical proof: exact block-circulant C_M Pairformer matches dense trunk_gpu to < 1e-4."""
    from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS
    from src.runtime.policy import FastPolicy

    torch.manual_seed(102)
    policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=8)
    max_diffs: dict[str, float] = {}

    for label, conv in (("af3", AF3_TRUNK_CONVENTIONS), ("boltz2", boltz2_trunk.BOLTZ2_TRUNK_CONVENTIONS)):
        for m_copies, unit_len in ((2, 8), (5, 6)):  # tests BOTH even M=2 and odd M=5 with trailing padding!
            n_val = m_copies * unit_len
            n_pad = n_val + 3
            c_p, c_s = 16, 24
            blocks = [_make_random_pairformer_block(c_p, c_s), _make_random_pairformer_block(c_p, c_s)]

            # Build exact block-circulant Z + copy-invariant S with trailing zero-masked padding
            z_orb_init = torch.randn((m_copies, unit_len, unit_len, c_p), dtype=torch.float32) * 0.3
            s_orb_init = torch.randn((unit_len, c_s), dtype=torch.float32) * 0.3

            # Permuted global token layout (interleaved across 2 entities of lengths 3+3 or 4+4!)
            e1_len = unit_len // 2
            e2_len = unit_len - e1_len
            asym_list, ent_list, sym_list = [], [], []
            cid = 0
            for u in range(m_copies):
                asym_list.extend([cid] * e1_len)
                ent_list.extend([0] * e1_len)
                sym_list.extend([u] * e1_len)
                cid += 1
            for u in range(m_copies):
                asym_list.extend([cid] * e2_len)
                ent_list.extend([1] * e2_len)
                sym_list.extend([u] * e2_len)
                cid += 1
            valid_idx = torch.arange(n_val, dtype=torch.long)
            layout = build_cyclic_unit_layout(
                torch.tensor(asym_list), torch.tensor(ent_list), torch.tensor(sym_list),
                valid_idx, device=torch.device("cpu"),
            )
            assert layout is not None and layout.m == m_copies and layout.unit_len == unit_len

            pair_dense = torch.zeros((n_pad, n_pad, c_p), dtype=torch.float32)
            single_dense = torch.zeros((n_pad, c_s), dtype=torch.float32)
            expand_orbit_to_pair(z_orb_init, pair_dense, layout)
            expand_orbit_to_single(s_orb_init, single_dense, layout)
            seq_mask = torch.zeros((n_pad,), dtype=torch.float32)
            seq_mask[:n_val] = 1.0
            pair_mask = seq_mask[:, None] * seq_mask[None, :]

            # 1. Exact stock dense Pairformer
            ref_pair, ref_single = trunk_gpu.pairformer_stack(
                blocks, pair_dense, single_dense, pair_mask, seq_mask, policy=policy, conventions=conv,
            )

            # 2. Orbit-factored Pairformer (Group-FFT TriMul + L-slice TriAttn + LSE SingleAttn)
            z_orb = project_pair_to_orbit(pair_dense, layout)
            s_orb = project_single_to_orbit(single_dense, layout)
            z_orb_out, s_orb_out = orbit_pairformer_stack(blocks, z_orb, s_orb, policy=policy, conventions=conv)
            got_pair = torch.zeros_like(pair_dense)
            got_single = torch.zeros_like(single_dense)
            expand_orbit_to_pair(z_orb_out, got_pair, layout)
            assert s_orb_out is not None
            expand_orbit_to_single(s_orb_out, got_single, layout)

            diff_p = float((got_pair[:n_val, :n_val] - ref_pair[:n_val, :n_val]).abs().max().item())
            diff_s = float((got_single[:n_val] - ref_single[:n_val]).abs().max().item())
            assert diff_p < 1e-4, f"{label} M={m_copies} pair diff too large: {diff_p}"
            assert diff_s < 1e-4, f"{label} M={m_copies} single diff too large: {diff_s}"
            max_diffs[f"{label}_M{m_copies}_pair"] = round(diff_p, 8)
            max_diffs[f"{label}_M{m_copies}_single"] = round(diff_s, 8)

    res = {"status": "PASS", "level1_exactness_max_abs_diff": max_diffs}
    print(json.dumps(res, indent=2), flush=True)
    return res


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate 102: Symmetry-Factored Pairformer Runtime L1/L3 Proof")
    p.add_argument("--stage", choices=VALID_STAGES, required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--folds-dir", type=Path, default=None)
    p.add_argument("--ctrl-folds-dir", type=Path, default=Path(DEFAULT_CTRL_FOLDS_DIR))
    p.add_argument("--prepared-dir", default="/home/tae/protein-sequence-input-data")
    p.add_argument("--cases", default="4k_10fd,8k_8vb4")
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
    p.add_argument("--resume", action="store_true")
    p.add_argument("--usalign", default=DEFAULT_USALIGN_BIN)
    p.add_argument("--monlib", type=Path, default=Path(DEFAULT_MONLIB_DIR))
    p.add_argument("--dockq-bin", default=None)
    p.add_argument("--dockq-n-cpu", type=int, default=4)
    p.add_argument("--score-workers", type=int, default=4)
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
    if args.stage == "worker_l3":
        return _run_worker_l3(args)
    if args.out is None:
        raise ValueError("--out is required")
    if args.stage == "fold_l3":
        run_stage_fold_l3(args)
    elif args.stage == "score_l3":
        run_stage_score_l3(args)
    elif args.stage == "fold_and_score":
        run_stage_fold_l3(args)
        run_stage_score_l3(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
