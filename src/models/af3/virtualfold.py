"""Pure-CS VirtualFold end-to-end inference for AlphaFold 3 (Layer 5 model wiring).

Executes exact AF3 inference over PR 1 Layers 1-4 (zero ``torch.fft``, zero Butterfly/DFT):

1. **Entry Guard (Algorithm 1):** :func:`~src.runtime.block_table.detect_block_table` inspects
   ``(asym_id, entity_id, sym_id)`` and ``seq_mask``. When ``M == 1`` (or any non-``pure_am``
   layout), delegates cleanly to exact dense :class:`~src.models.af3.model.Model` with
   ``bypassed_m1=True``.
2. **Virtual Trunk (Algorithm 2, ``M >= 2``):** keeps the trunk pair grid in compact cyclic
   :class:`~src.runtime.block_table.VirtualPairTable` (GPU-resident or pinned
   :class:`~src.runtime.block_table.HostOrbitTable` per :func:`~src.runtime.virtualfold.plan_virtualfold`)
   across recycles, factored templates (``ring_window``), :func:`~src.stacks.virtual.virtual_msa_stack`,
   and :func:`~src.stacks.virtual.virtual_pairformer_stack`.
3. **Virtual Diffusion (Algorithm 3):** computes banded ``pair_cond`` (never allocating dense
   ``[N, N, C]`` or full ``pair_cond_orb`` on GPU), gathers atom pair conditioning directly per
   band, stores factored ``L_orb`` in GPU memory or pinned double-buffered
   :class:`~src.runtime.host_orbit_logits.HostOrbitLogits`, and runs the 24-layer token transformer
   via :func:`~src.kernels.offset_bias_attention.offset_bias_attention` with no silent fallback.
4. **Distogram & Confidence Heads:** runs the distogram directly on :class:`VirtualPairTable` and
   un-shares per-sample confidence inputs via :class:`~src.runtime.block_table.VirtualBandReader`
   (GPU-resident or streamed :class:`~src.runtime.host_grid.HostGrid` + :class:`HostSlabs` per plan).
"""

from __future__ import annotations

import dataclasses
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from src.kernels._cute_common import check_cute_device
from src.kernels.constants import ADDITIVE_MASK_VALUE
from src.kernels.offset_bias_attention import offset_bias_attention
from src.kernels.primitives import full_float32_matmul, layer_norm, linear
from src.kernels.triattn_cute import CHAMPION_PRESET
from src.models.af3 import atom_attention as af3_atom_attn
from src.models.af3 import blocks as af3_blocks
from src.models.af3 import diffusion as af3_dm
from src.models.af3 import evoformer as af3_evo
from src.models.af3 import fast_trunk as af3_fast_trunk
from src.models.af3 import features as af3_features
from src.models.af3 import heads as af3_heads
from src.models.af3 import stream_trunk as af3_stream_trunk
from src.models.af3 import templates as af3_templates
from src.models.af3 import trunk as af3_trunk
from src.models.af3.config import OfficialAF3Config, PrecisionPolicy
from src.models.af3.model import (
    CONFIDENCE_OUTPUT_KEYS,
    MODEL_SCOPE,
    Model,
    msa_pass_permutations,
    stack_samples,
)
from src.models.af3.weights import OfficialParams, ParamScope
from src.ops import attention as attention_ops
from src.runtime.block_table import (
    BlockTableLayout,
    HostOrbitTable,
    VirtualBandReader,
    VirtualPairTable,
    copy_consistency_rmse,
    detect_block_table,
    expand_unit_to_1d,
    project_1d_to_unit,
    project_dense_to_table,
    wrap_entity_cyclic_rel_sym,
)
from src.runtime.constants import GIB
from src.runtime.cuda_graph import graphed_denoiser
from src.runtime.host_grid import HostGrid, HostSlabs, active_pinned_bytes, band_bounds, lockstep
from src.runtime.host_orbit_logits import (
    DEFAULT_ORBIT_LOGITS_WRITE_BAND_ROWS,
    HostOrbitLogits,
    build_host_orbit_logits,
)
from src.runtime.pair_stream import PairStream
from src.runtime.policy import FastPolicy
from src.runtime.virtualfold import (
    VirtualFoldConfig,
    VirtualFoldPlan,
    detect_device_memory_bytes,
    plan_virtualfold,
)
from src.stacks.virtual import virtual_msa_stack, virtual_pair_updates, virtual_pairformer_stack

__all__ = ["virtualfold_fold"]

_STREAM_CONFIDENCE_TILE_A_BUDGET_GIB: float = 12.0


def _dtype_label(dt: torch.dtype) -> str:
    return str(dt).removeprefix("torch.")


def _sync_event(device: torch.device, event: Any) -> None:
    if event is None:
        return
    if device.type == "cuda":
        torch.cuda.current_stream(device).wait_event(event)
    sync_fn = getattr(event, "synchronize", None)
    if callable(sync_fn):
        sync_fn()


def _resolve_sm90_triattn_preset(
    backend: str,
    device: torch.device | str,
    pair_dtype: torch.dtype,
) -> str | None:
    """Return Hopper SM90 ``CHAMPION_PRESET`` when ``backend == 'cute'`` on SM90 CUDA with 16-bit pairs."""
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if backend != "cute" or dev.type != "cuda" or pair_dtype not in (torch.bfloat16, torch.float16):
        return None
    cap = torch.cuda.get_device_capability(dev)
    return CHAMPION_PRESET if tuple(cap) == (9, 0) else None


def _confidence_stream_policy(
    policy: FastPolicy,
    *,
    dtype: torch.dtype,
    band_rows: int,
    n_pad: int,
    channels: int,
    v_gpu_bytes: int,
) -> tuple[FastPolicy, bool, bool]:
    """Return ``(eff_policy, use_slabs, chained)`` for the streamed AF3 confidence head.

    When running on Triton/CuTe and the dense ``[N_pad, N_pad, C]`` pair grid fits within
    ``0.55 * v_gpu_bytes`` (12k tier on 80 GiB H100), skips ``HostSlabs`` and uses
    ``trimul_contraction='cublas'`` with ``chained=True``. Above that threshold (16k/32k tier),
    keeps ``HostSlabs`` tile scheduling with ``chained=False`` and a VRAM-scaled
    ``trimul_tile_a_budget_gib``.
    """
    use_tiles = policy.backend in ("triton", "cute")
    if not use_tiles:
        eff_policy = dataclasses.replace(policy, dtype=dtype, band_rows=band_rows, stream_pair_logits=True)
        return eff_policy, False, False
    elem_bytes = int(torch.empty((), dtype=dtype).element_size())
    dense_pair_bytes = int(n_pad) * int(n_pad) * int(channels) * elem_bytes
    if dense_pair_bytes <= 0.55 * float(v_gpu_bytes):
        eff_policy = dataclasses.replace(
            policy,
            dtype=dtype,
            band_rows=band_rows,
            trimul_contraction="cublas",
            stream_pair_logits=True,
        )
        return eff_policy, False, True
    tile_a_budget_gib = max(
        _STREAM_CONFIDENCE_TILE_A_BUDGET_GIB,
        0.55 * max(0.0, (float(v_gpu_bytes) / float(GIB)) - 22.0),
    )
    eff_policy = dataclasses.replace(
        policy,
        dtype=dtype,
        band_rows=band_rows,
        trimul_band_rows=None,
        trimul_contraction="triton",
        stream_pair_logits=True,
        trimul_tile_a_budget_gib=tile_a_budget_gib,
    )
    return eff_policy, True, False


def _should_capture_cuda_graph(
    device: torch.device,
    diff_static: _AF3VirtualDiffusionStatic,
    cfg: VirtualFoldConfig,
    eff_steps: int,
    *,
    l_orb_backend: str,
) -> bool:
    return (
        device.type == "cuda"
        and l_orb_backend == "cute"
        and diff_static.host_l_orb is None
        and cfg.use_cuda_graph
        and eff_steps > 1
    )


def _resolve_backends(cfg: VirtualFoldConfig, device: torch.device) -> tuple[str, str]:
    """Validate requested trunk/head and offset-bias attention backends with zero silent fallback."""
    if cfg.backend == "cute":
        check_cute_device(device)
    elif cfg.backend == "triton" and device.type != "cuda" and os.environ.get("TRITON_INTERPRET") != "1":
        raise RuntimeError(
            f"VirtualFold backend='triton' requires a CUDA device (or TRITON_INTERPRET=1), got {device}; no fallback"
        )
    if cfg.l_orb_backend is None:
        if cfg.backend == "cute":
            l_orb_backend = "cute"
        elif cfg.backend == "triton" and device.type == "cuda":
            raise RuntimeError(
                "VirtualFold on CUDA with backend='triton' requires backend='cute' (fused CuTe offset-bias "
                "attention) or explicit l_orb_backend='torch' (no silent fallback to unfused PyTorch)"
            )
        else:
            l_orb_backend = "torch"
    else:
        l_orb_backend = cfg.l_orb_backend
    if l_orb_backend == "cute":
        check_cute_device(device)
    return cfg.backend, l_orb_backend


def _read_table_row_band(
    pair_table: VirtualPairTable,
    h: int,
    r0: int,
    r1: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Read ``[r1 - r0, L, C]`` from physical slice ``h`` without materializing the full table."""
    if not pair_table.is_host_backed:
        return pair_table.z_table[h, r0:r1].to(device=device, dtype=dtype)
    rows_idx = torch.arange(r0, r1, dtype=torch.long)
    gathered = pair_table.host_table.gather_local_rows_cpu(rows_idx)  # [K_phys, rb, L, C]
    out = gathered[h].to(device=device, dtype=dtype).contiguous()
    del gathered
    return out


# ------------------------------------------------------------------ Relative Encoding & Sparse Contacts


@torch.no_grad()
def _af3_relative_encoding_slice_band(
    batch: Mapping[str, torch.Tensor],
    layout: BlockTableLayout,
    u_rep: int,
    v_rep: int,
    r0: int,
    r1: int,
    *,
    max_relative_idx: int = 32,
    max_relative_chain: int = 2,
    use_cyclic_relsym: bool = True,
) -> torch.Tensor:
    """Compute AF3 relative encoding ``[r1 - r0, L, 139]`` for one representative pair ``(u_rep, v_rep)``."""
    dev = batch["token_index"].device
    ri = layout.unit_idx[u_rep, r0:r1].to(device=dev)
    ci = layout.unit_idx[v_rep].to(device=dev)
    far = 2 * max_relative_idx + 1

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
        rel_sym = wrap_entity_cyclic_rel_sym(rel_sym, ent_q, entity_same, layout)
    clipped_chain = torch.clamp(rel_sym + max_relative_chain, 0, 2 * max_relative_chain)
    far_chain = torch.full_like(clipped_chain, 2 * max_relative_chain + 1)
    rel_chain = af3_features.one_hot(
        torch.where(entity_same, clipped_chain, far_chain), 2 * max_relative_chain + 2,
    )
    return torch.cat([rel_pos, rel_token, entity_same.to(rel_pos.dtype)[..., None], rel_chain], dim=-1)


@torch.no_grad()
def _af3_relative_encoding_trunk_band(
    batch: Mapping[str, torch.Tensor],
    layout: BlockTableLayout,
    h: int,
    r0: int,
    r1: int,
    *,
    max_relative_idx: int = 32,
    max_relative_chain: int = 2,
    use_cyclic_relsym: bool = True,
) -> torch.Tensor:
    """Cyclic trunk relative encoding ``[r1 - r0, L, 139]`` (exact orbit mean when ``use_cyclic_relsym=False``)."""
    if use_cyclic_relsym or h == 0:
        return _af3_relative_encoding_slice_band(
            batch, layout, 0, h, r0, r1,
            max_relative_idx=max_relative_idx,
            max_relative_chain=max_relative_chain,
            use_cyclic_relsym=use_cyclic_relsym,
        )
    m = layout.m
    pos = _af3_relative_encoding_slice_band(
        batch, layout, 0, h, r0, r1,
        max_relative_idx=max_relative_idx,
        max_relative_chain=max_relative_chain,
        use_cyclic_relsym=False,
    )
    neg = _af3_relative_encoding_slice_band(
        batch, layout, m - h, 0, r0, r1,
        max_relative_idx=max_relative_idx,
        max_relative_chain=max_relative_chain,
        use_cyclic_relsym=False,
    )
    return (float(m - h) * pos + float(h) * neg) / float(m)


def _extract_af3_contact_entries(
    batch: Mapping[str, torch.Tensor],
    layout: BlockTableLayout,
) -> dict[int, list[tuple[int, int, float]]]:
    """Extract sparse orbit contact entries ``h -> [(li, lj, weight), ...]`` without ``[N, N]``."""
    m = layout.m
    n_pad = layout.n_pad
    tok_copy = layout.tok_to_copy.detach().cpu()
    tok_local = layout.tok_to_local.detach().cpu()

    unique_pairs: set[tuple[int, int]] = set()
    for prefix in ("tokens_to_polymer_ligand_bonds", "tokens_to_ligand_ligand_bonds"):
        idx_key = f"{prefix}:gather_idxs"
        mask_key = f"{prefix}:gather_mask"
        if idx_key not in batch or mask_key not in batch:
            continue
        gather = batch[idx_key].detach().cpu().long()
        valid = batch[mask_key].detach().cpu().long().prod(dim=1)
        for row_idx in range(int(gather.shape[0])):
            if int(valid[row_idx].item()) == 0:
                continue
            i_g, j_g = int(gather[row_idx, 0].item()), int(gather[row_idx, 1].item())
            if i_g == 0 and j_g == 0:
                continue  # features.py:454 forces contact[0, 0] = 0.0
            if 0 <= i_g < n_pad and 0 <= j_g < n_pad:
                unique_pairs.add((i_g, j_g))

    acc: dict[tuple[int, int, int], float] = {}
    if unique_pairs:
        inv_m = 1.0 / float(m)
        for i_g, j_g in unique_pairs:
            u = int(tok_copy[i_g].item())
            v = int(tok_copy[j_g].item())
            if u < 0 or v < 0:
                continue
            key = ((v - u) % m, int(tok_local[i_g].item()), int(tok_local[j_g].item()))
            acc[key] = acc.get(key, 0.0) + inv_m

    by_h: dict[int, list[tuple[int, int, float]]] = {}
    for (h, li, lj), val in acc.items():
        by_h.setdefault(h, []).append((li, lj, val))
    return by_h


def _af3_contact_band(
    contact_entries: Mapping[int, list[tuple[int, int, float]]],
    h: int,
    r0: int,
    r1: int,
    unit_len: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    out = torch.zeros((r1 - r0, unit_len, 1), device=device, dtype=torch.float32)
    entries = contact_entries.get(h)
    if entries:
        for li, lj, val in entries:
            if r0 <= li < r1:
                out[li - r0, lj, 0] = val
    return out.to(dtype=dtype)


# ------------------------------------------------------------------ Factored Templates (Ring-Window, zero FFT)


@torch.no_grad()
def _af3_unit_se3_features(
    aatype_u: torch.Tensor,
    atom_positions_u: torch.Tensor,
    atom_mask_u: torch.Tensor,
    mc_u: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    positions = atom_positions_u * atom_mask_u.to(atom_positions_u.dtype)[..., None]
    pb_pos, pb_mask = af3_templates.pseudo_beta(aatype_u, positions, atom_mask_u)
    pb_mask_2d = (pb_mask[:, None] * pb_mask[None, :]) * mc_u.to(pb_mask.dtype)
    dgram = af3_templates.dgram_from_positions(pb_pos) * pb_mask_2d[..., None]
    rot, trans, bb_mask = af3_templates.backbone_frames(aatype_u, positions, atom_mask_u)
    unit_vec = af3_templates._backbone_unit_vectors(rot, trans)
    bb_mask_2d = (bb_mask[:, None] * bb_mask[None, :]) * mc_u.to(bb_mask.dtype)
    return dgram, pb_mask_2d, unit_vec * bb_mask_2d[..., None], bb_mask_2d


@torch.no_grad()
def _check_af3_template_copy_invariance(
    aatype: torch.Tensor,
    atom_positions: torch.Tensor,
    atom_mask: torch.Tensor,
    asym_id: torch.Tensor,
    layout: BlockTableLayout,
    *,
    slots: Sequence[tuple[int, int]],
    atol: float = 1e-4,
) -> dict[str, Any]:
    m, unit_len = layout.m, layout.unit_len
    u_idx = layout.unit_idx.to(device=aatype.device)
    all_asym = asym_id.index_select(0, u_idx.reshape(-1)).view(m, unit_len)
    copy_chain_sets = [set(all_asym[u].tolist()) for u in range(m)]
    if sum(len(s) for s in copy_chain_sets) != len(set().union(*copy_chain_sets)):
        return {"invariant": False, "mode": "shared_asym_across_copies", "max_se3_diff": None}

    mc_0 = all_asym[0, :, None] == all_asym[0, None, :]
    for u in range(1, m):
        if not torch.equal(all_asym[u, :, None] == all_asym[u, None, :], mc_0):
            return {"invariant": False, "mode": "intra_unit_chain_mismatch", "max_se3_diff": None}

    used_se3 = False
    max_se3_diff = 0.0
    for t, _count in slots:
        aa_0 = aatype[t].index_select(0, u_idx[0])
        am_0 = atom_mask[t].index_select(0, u_idx[0])
        ap_0 = atom_positions[t].index_select(0, u_idx[0])
        se3_0 = None
        for u in range(1, m):
            aa_u = aatype[t].index_select(0, u_idx[u])
            am_u = atom_mask[t].index_select(0, u_idx[u])
            if not (torch.equal(aa_u, aa_0) and torch.equal(am_u, am_0)):
                return {"invariant": False, "mode": "aatype_or_mask_mismatch", "max_se3_diff": None}
            ap_u = atom_positions[t].index_select(0, u_idx[u])
            if torch.equal(ap_u, ap_0):
                continue
            used_se3 = True
            if se3_0 is None:
                se3_0 = _af3_unit_se3_features(aa_0, ap_0, am_0, mc_0)
            se3_u = _af3_unit_se3_features(aa_u, ap_u, am_u, mc_0)
            diff = max(
                float((se3_u[0] - se3_0[0]).abs().max().item()),
                float((se3_u[2] - se3_0[2]).abs().max().item()),
            )
            max_se3_diff = max(max_se3_diff, diff)
            if diff > atol:
                return {"invariant": False, "mode": "se3_geometry_mismatch", "max_se3_diff": diff}
    return {
        "invariant": True,
        "mode": "se3_invariant" if used_se3 else "raw_bit_identical",
        "max_se3_diff": round(max_se3_diff, 8),
    }


@torch.no_grad()
def _af3_single_template_virtual(
    p_single: ParamScope,
    pair_table: VirtualPairTable,
    aatype_t: torch.Tensor,
    atom_positions_t: torch.Tensor,
    atom_mask_t: torch.Tensor,
    asym_id: torch.Tensor,
    *,
    plan: VirtualFoldPlan,
    policy: FastPolicy,
    bmm_dtype: torch.dtype | None,
) -> VirtualPairTable:
    """Exact AF3 ``SingleTemplateEmbedding`` on compact ``[M, L, L, 64]`` using PR 1 ``virtual_pair_updates``."""
    layout = pair_table.layout
    m, unit_len = layout.m, layout.unit_len
    device = pair_table.device
    dtype = pair_table.dtype
    u0 = layout.unit_idx[0].to(device=device)

    aa_0 = aatype_t.index_select(0, u0)
    ap_0 = atom_positions_t.index_select(0, u0)
    am_0 = atom_mask_t.index_select(0, u0)
    asym_0 = asym_id.index_select(0, u0)
    mc_0 = (asym_0[:, None] == asym_0[None, :]).to(dtype)

    num_channels = int(p_single.get("output_layer_norm", "scale").shape[0])
    qn_scale = p_single.get("query_embedding_norm", "scale")
    qn_offset = p_single.get("query_embedding_norm", "offset")
    w2 = p_single.get("template_pair_embedding_2", "weights")
    w3 = p_single.get("template_pair_embedding_3", "weights")
    w8 = p_single.get("template_pair_embedding_8", "weights")
    geom_weights = [(idx, p_single.get(f"template_pair_embedding_{idx}", "weights")) for idx in (0, 1, 4, 5, 6, 7)]

    pin = device.type == "cuda"
    if pair_table.is_host_backed:
        act_host = HostOrbitTable(m, unit_len, num_channels, dtype, row_band=plan.ooc_row_band, pin=pin)
        act_table = VirtualPairTable(act_host, layout, device=device)
        bounds = act_host.slabs.bounds
    else:
        act_tensor = torch.empty((m, unit_len, unit_len, num_channels), device=device, dtype=dtype)
        act_table = VirtualPairTable(act_tensor, layout, device=device)
        bounds = band_bounds(unit_len, max(1, min(unit_len, policy.band_rows)))

    try:
        for r0, r1 in bounds:
            rb = r1 - r0
            feats_band = af3_templates.template_pair_features(aa_0, ap_0, am_0, mc_0, dtype=dtype, rows=slice(r0, r1))
            aa_base = linear(feats_band[2][0], w2, num_input_dims=1) + linear(feats_band[3][0], w3, num_input_dims=1)
            geom_h0: torch.Tensor | None = None
            for idx, w_idx in geom_weights:
                x_f, n_dims = feats_band[idx]
                term = linear(x_f, w_idx, num_input_dims=n_dims)
                geom_h0 = term if geom_h0 is None else (geom_h0 + term)
            assert geom_h0 is not None
            del feats_band

            # Load the [M, rb, L, C] pair slab once outside the slice loop (eliminates M-fold host read amplification).
            if pair_table.is_host_backed:
                host_src = pair_table.host_table
                if (r0, r1) in host_src.slabs.bounds and host_src.dtype == dtype:
                    z_slab = torch.empty((m, rb, unit_len, pair_table.channels), device=device, dtype=dtype)
                    _sync_event(device, host_src.slabs.load(r0, r1, z_slab))
                else:
                    rows_idx = torch.arange(r0, r1, dtype=torch.long)
                    z_slab = host_src.gather_local_rows_cpu(rows_idx).to(device=device, dtype=dtype).contiguous()
            else:
                z_slab = pair_table.z_table[:, r0:r1].to(device=device, dtype=dtype)

            slab_act = torch.empty((m, rb, unit_len, num_channels), device=device, dtype=dtype)
            for h in range(m):
                q_proj = linear(layer_norm(z_slab[h], qn_scale, qn_offset, fast_variance=True), w8, num_input_dims=1)
                slab_act[h] = (geom_h0 + aa_base + q_proj) if h == 0 else (aa_base + q_proj)
                del q_proj
            del z_slab, geom_h0, aa_base

            if act_table.is_host_backed:
                ev = act_table.host_table.slabs.store(r0, r1, slab_act)
                _sync_event(device, ev)
            else:
                act_table.z_table[:, r0:r1].copy_(slab_act)
            del slab_act

        stack = p_single.full_scope(af3_templates.TEMPLATE_ITERATION_SUBSCOPE)
        depth = af3_trunk.stack_depth(p_single.params, stack)
        tmpl_policy = dataclasses.replace(policy, dtype=dtype)
        for layer in range(depth):
            blk = af3_fast_trunk.pairformer_block(ParamScope(p_single.params, stack, layer), single=False)
            virtual_pair_updates(
                blk.pair,
                act_table,
                plan=plan,
                policy=tmpl_policy,
                conventions=af3_fast_trunk.AF3_TRUNK_CONVENTIONS,
                bmm_dtype=bmm_dtype,
            )

        # Apply output_layer_norm in place per band/slab.
        for r0, r1 in bounds:
            rb = r1 - r0
            if act_table.is_host_backed:
                slab = torch.empty((m, rb, unit_len, num_channels), device=device, dtype=dtype)
                _sync_event(device, act_table.host_table.slabs.load(r0, r1, slab))
                slab.copy_(af3_templates._output_layer_norm(p_single, slab))
                _sync_event(device, act_table.host_table.slabs.store(r0, r1, slab))
                del slab
            else:
                act_table.z_table[:, r0:r1].copy_(af3_templates._output_layer_norm(p_single, act_table.z_table[:, r0:r1]))
        return act_table
    except BaseException:
        act_table.close()
        raise


@torch.no_grad()
def _af3_add_templates_virtual(
    p_tmpl: ParamScope,
    pair_table: VirtualPairTable,
    batch: Mapping[str, torch.Tensor],
    *,
    plan: VirtualFoldPlan,
    policy: FastPolicy,
    bmm_dtype: torch.dtype | None,
    telemetry: dict[str, Any],
) -> None:
    """Add AF3 template embedding into ``pair_table`` in place (factored Pure-CS or clean dense fallback)."""
    aatype = batch["template_aatype"]
    atom_positions = batch["template_atom_positions"]
    atom_mask = batch["template_atom_mask"]
    asym_id = batch["asym_id"]
    num_templates = int(aatype.shape[0])
    if num_templates == 0:
        telemetry["template_factored"] = True
        telemetry["template_slot_runs"] = []
        return

    layout = pair_table.layout
    device = pair_table.device
    dtype = pair_table.dtype
    runs = af3_templates.template_slot_runs(aatype, atom_positions, atom_mask)
    slots: list[tuple[int, int]] = []
    pos = 0
    for count in runs:
        slots.append((pos, count))
        pos += count

    inv = _check_af3_template_copy_invariance(aatype, atom_positions, atom_mask, asym_id, layout, slots=slots)
    telemetry["template_slot_runs"] = list(runs)
    telemetry["template_invariance"] = inv

    if not inv["invariant"]:
        telemetry["template_factored"] = False
        telemetry["template_copy_asymmetric"] = True
        dense_pair = pair_table.to_dense(device=device, dtype=dtype)
        seq_m = layout.tok_valid.to(device=device, dtype=dtype)
        pair_mask = seq_m[:, None] * seq_m[None, :]
        mc_mask = (asym_id[:, None] == asym_id[None, :]).to(dtype)
        ops = af3_fast_trunk.fast_trunk_ops(dataclasses.replace(policy, dtype=dtype))
        tmpl_dense = af3_templates.template_embedding(
            p_tmpl, dense_pair, aatype, atom_positions, atom_mask, pair_mask, mc_mask, ops=ops,
        )
        del dense_pair, pair_mask, mc_mask
        delta_table = project_dense_to_table(tmpl_dense, layout, device=device, dtype=dtype)
        del tmpl_dense
        if pair_table.is_host_backed:
            m, unit_len, c = pair_table.m, pair_table.unit_len, pair_table.channels
            for r0, r1 in pair_table.host_table.slabs.bounds:
                slab = torch.empty((m, r1 - r0, unit_len, c), device=device, dtype=dtype)
                _sync_event(device, pair_table.host_table.slabs.load(r0, r1, slab))
                slab.add_(delta_table[:, r0:r1])
                _sync_event(device, pair_table.host_table.slabs.store(r0, r1, slab))
                del slab
        else:
            pair_table.z_table.add_(delta_table)
        del delta_table
        return

    telemetry["template_factored"] = True
    telemetry["template_copy_asymmetric"] = False

    single = p_tmpl.child("single_template_embedding")
    num_channels = int(single.get("output_layer_norm", "scale").shape[0])
    m, unit_len, cz = layout.m, layout.unit_len, pair_table.channels
    pin = device.type == "cuda"
    scale = af3_templates.TEMPLATE_COUNT_EPS + num_templates
    w_out = p_tmpl.get("output_linear", "weights")

    if pair_table.is_host_backed:
        sum_host = HostOrbitTable(m, unit_len, num_channels, dtype, row_band=plan.ooc_row_band, pin=pin)
        try:
            for r0, r1 in sum_host.slabs.bounds:
                zeros_s = torch.zeros((m, r1 - r0, unit_len, num_channels), device=device, dtype=dtype)
                _sync_event(device, sum_host.slabs.store(r0, r1, zeros_s))
                del zeros_s
            for t, count in slots:
                emb_table = _af3_single_template_virtual(
                    single, pair_table, aatype[t], atom_positions[t], atom_mask[t], asym_id,
                    plan=plan, policy=policy, bmm_dtype=bmm_dtype,
                )
                try:
                    for r0, r1 in sum_host.slabs.bounds:
                        rb = r1 - r0
                        s_slab = torch.empty((m, rb, unit_len, num_channels), device=device, dtype=dtype)
                        e_slab = torch.empty((m, rb, unit_len, num_channels), device=device, dtype=dtype)
                        _sync_event(device, sum_host.slabs.load(r0, r1, s_slab))
                        _sync_event(device, emb_table.host_table.slabs.load(r0, r1, e_slab))
                        for _ in range(count):
                            s_slab.add_(e_slab)
                        _sync_event(device, sum_host.slabs.store(r0, r1, s_slab))
                        del s_slab, e_slab
                finally:
                    emb_table.close()

            for r0, r1 in pair_table.host_table.slabs.bounds:
                rb = r1 - r0
                s_slab = torch.empty((m, rb, unit_len, num_channels), device=device, dtype=dtype)
                z_slab = torch.empty((m, rb, unit_len, cz), device=device, dtype=dtype)
                _sync_event(device, sum_host.slabs.load(r0, r1, s_slab))
                _sync_event(device, pair_table.host_table.slabs.load(r0, r1, z_slab))
                upd = linear(torch.relu(s_slab / scale), w_out)
                z_slab.add_(upd)
                del s_slab, upd
                _sync_event(device, pair_table.host_table.slabs.store(r0, r1, z_slab))
                del z_slab
        finally:
            sum_host.close()
        return

    summed = torch.zeros((m, unit_len, unit_len, num_channels), device=device, dtype=dtype)
    for t, count in slots:
        emb_table = _af3_single_template_virtual(
            single, pair_table, aatype[t], atom_positions[t], atom_mask[t], asym_id,
            plan=plan, policy=policy, bmm_dtype=bmm_dtype,
        )
        try:
            for _ in range(count):
                summed = summed + emb_table.z_table
        finally:
            emb_table.close()
    band_step = max(1, min(unit_len, policy.band_rows))
    for r0, r1 in band_bounds(unit_len, band_step):
        upd = linear(torch.relu(summed[:, r0:r1] / scale), w_out)
        pair_table.z_table[:, r0:r1].add_(upd)
        del upd
    del summed


# ------------------------------------------------------------------ Algorithm 2: AF3 Virtual Trunk


@torch.no_grad()
def _af3_virtual_trunk(
    p: ParamScope,
    batch: Mapping[str, torch.Tensor],
    target_feat: torch.Tensor,
    permutations: Sequence[torch.Tensor],
    *,
    layout: BlockTableLayout,
    plan: VirtualFoldPlan,
    cfg: VirtualFoldConfig,
    policy: FastPolicy,
    model_cfg: OfficialAF3Config,
    telemetry: dict[str, Any],
) -> tuple[torch.Tensor, VirtualPairTable]:
    """Run AF3 recycled trunk directly on :class:`VirtualPairTable` (GPU-res or pinned ``HostOrbitTable``)."""
    m, unit_len = layout.m, layout.unit_len
    device = target_feat.device
    dtype = cfg.pair_dtype
    pair_channel = int(p.get("left_single", "weights").shape[-1])
    seq_channel = model_cfg.seq_channel

    telemetry["target_feat_copy_rmse"] = round(copy_consistency_rmse(target_feat, layout), 8)
    target_feat_unit = project_1d_to_unit(target_feat, layout)  # [L, 447]
    left_s = linear(target_feat_unit, p.get("left_single", "weights"))[:, None]
    right_s = linear(target_feat_unit, p.get("right_single", "weights"))[None]
    seq_pair_unit = (left_s + right_s).contiguous()
    del left_s, right_s

    contact_entries = _extract_af3_contact_entries(batch, layout)
    w_prev = p.get("prev_embedding", "weights")
    w_rel = p.get("~_relative_encoding/position_activations", "weights")
    w_bond = p.get("bond_embedding", "weights")

    msa_scope = p.full_scope(af3_evo.MSA_STACK_SUBSCOPE)
    msa_blocks = [
        af3_fast_trunk.msa_block(ParamScope(p.params, msa_scope, layer))
        for layer in af3_trunk._layers(p.params, msa_scope, None)
    ]
    pf_scope = p.full_scope(af3_evo.PAIRFORMER_SUBSCOPE)
    pf_blocks = [
        af3_fast_trunk.pairformer_block(ParamScope(p.params, pf_scope, layer), single=True)
        for layer in af3_trunk._layers(p.params, pf_scope, None)
    ]
    msa_obj = af3_features.MSA.from_batch(batch)
    pin = device.type == "cuda"

    if plan.trunk_on_host:
        host_tbl = HostOrbitTable(m, unit_len, pair_channel, dtype, row_band=plan.ooc_row_band, pin=pin)
        pair_table = VirtualPairTable(host_tbl, layout, device=device, meta={"model": "af3"})
        embed_bounds = host_tbl.slabs.bounds
    else:
        z_gpu = torch.zeros((m, unit_len, unit_len, pair_channel), device=device, dtype=dtype)
        pair_table = VirtualPairTable(z_gpu, layout, device=device, meta={"model": "af3"})
        embed_bounds = band_bounds(unit_len, max(1, min(unit_len, cfg.band_rows)))

    prev_s_unit = torch.zeros((unit_len, seq_channel), dtype=torch.float32, device=device)

    try:
        for pass_idx, permutation in enumerate(permutations):
            recycled = pass_idx > 0
            # 1. Embed sequence pair + recycled pair + rel encoding + bonds in bounded row bands.
            for r0, r1 in embed_bounds:
                rb = r1 - r0
                if pair_table.is_host_backed:
                    if recycled:
                        prev_slab = torch.empty((m, rb, unit_len, pair_channel), device=device, dtype=dtype)
                        _sync_event(device, pair_table.host_table.slabs.load(r0, r1, prev_slab))
                    else:
                        prev_slab = torch.zeros((m, rb, unit_len, pair_channel), device=device, dtype=dtype)
                else:
                    prev_slab = (
                        pair_table.z_table[:, r0:r1]
                        if recycled
                        else torch.zeros((m, rb, unit_len, pair_channel), device=device, dtype=dtype)
                    )

                z_slab = seq_pair_unit[r0:r1].unsqueeze(0).expand(m, rb, unit_len, pair_channel).clone()
                prev_ln = af3_evo._ln(p, "prev_embedding_layer_norm", prev_slab.to(dtype))
                del prev_slab
                z_slab.add_(linear(prev_ln, w_prev))
                del prev_ln
                for h in range(m):
                    rel_h = _af3_relative_encoding_trunk_band(
                        batch, layout, h, r0, r1,
                        max_relative_idx=model_cfg.max_relative_idx,
                        max_relative_chain=model_cfg.max_relative_chain,
                        use_cyclic_relsym=cfg.use_cyclic_relsym,
                    ).to(dtype=dtype)
                    z_slab[h].add_(linear(rel_h, w_rel))
                    del rel_h
                    c_h = _af3_contact_band(contact_entries, h, r0, r1, unit_len, device=device, dtype=dtype)
                    z_slab[h].add_(linear(c_h, w_bond))
                    del c_h

                if pair_table.is_host_backed:
                    _sync_event(device, pair_table.host_table.slabs.store(r0, r1, z_slab))
                else:
                    pair_table.z_table[:, r0:r1].copy_(z_slab)
                del z_slab

            # 2. Factored templates (Pure-CS ring_window).
            _af3_add_templates_virtual(
                p.child("template_embedding"), pair_table, batch,
                plan=plan, policy=policy, bmm_dtype=cfg.bmm_dtype, telemetry=telemetry,
            )

            # 3. Full-N pure-spatial MSA stack on VirtualPairTable.
            msa_act, msa_mask = af3_features.embed_msa(
                p, msa_obj, target_feat, permutation=permutation, num_msa=model_cfg.num_msa,
            )
            held_msa = [msa_act]
            del msa_act
            _, pair_table = virtual_msa_stack(
                msa_blocks,
                held_msa,
                pair_table,
                msa_mask,
                plan=plan,
                policy=policy,
                conventions=af3_fast_trunk.AF3_TRUNK_CONVENTIONS,
                bmm_dtype=cfg.bmm_dtype,
                inplace=True,
            )
            del held_msa, msa_mask

            # 4. Single embedding + Virtual Pairformer stack (exact LSE unit-single attention).
            s_unit = af3_evo.embed_single(p, target_feat_unit, prev_s_unit)
            pair_table, s_out = virtual_pairformer_stack(
                pf_blocks,
                pair_table,
                s_unit,
                plan=plan,
                policy=policy,
                conventions=af3_fast_trunk.AF3_TRUNK_CONVENTIONS,
                bmm_dtype=cfg.bmm_dtype,
                inplace=True,
            )
            assert s_out is not None
            prev_s_unit = s_out.to(torch.float32)
            del s_unit, s_out

        single_full = expand_unit_to_1d(prev_s_unit, layout, dtype=torch.float32)
        return single_full, pair_table
    except BaseException:
        pair_table.close()
        raise


# ------------------------------------------------------------------ Algorithm 3: AF3 Virtual Diffusion


@dataclass
class _AF3VirtualDiffusionStatic:
    atoms: af3_atom_attn.AtomCrossAttStatic
    layout: BlockTableLayout
    u_flat: torch.Tensor
    lut: torch.Tensor
    mask_u_1: torch.Tensor
    l_orb: torch.Tensor | None = None
    host_l_orb: HostOrbitLogits | None = None

    def close(self) -> None:
        if self.host_l_orb is not None:
            self.host_l_orb.close()


@torch.no_grad()
def _af3_build_virtual_diffusion_static(
    p: ParamScope,
    batch: Mapping[str, torch.Tensor],
    single_full: torch.Tensor,
    pair_table: VirtualPairTable,
    *,
    layout_diff: BlockTableLayout,
    plan: VirtualFoldPlan,
    cfg: VirtualFoldConfig,
    gathers: af3_features.AtomCrossAtt | None,
) -> _AF3VirtualDiffusionStatic:
    """Banded AF3 diffusion static build: zero dense ``[N, N, C]`` and zero full ``pair_cond_orb`` on GPU."""
    device = batch["pred_dense_atom_mask"].device
    k_orb, unit_len, l_stride = layout_diff.k_phys, layout_diff.unit_len, plan.l_stride
    c_pair = pair_table.channels
    g = af3_features.AtomCrossAtt.from_batch(batch) if gathers is None else gathers

    # 1. Atom encoder per-atom & single-to-pair conditioning (position-free).
    token_atoms_single_cond, _ = af3_atom_attn.per_atom_conditioning(p, batch, "diffusion", with_pair=False)
    token_atoms_mask = batch["pred_dense_atom_mask"]
    queries_single_cond = af3_features.convert(g.token_atoms_to_queries, token_atoms_single_cond, layout_axes=(-3, -2))
    queries_mask = af3_features.convert(g.token_atoms_to_queries, token_atoms_mask, layout_axes=(-2, -1))
    tsc = af3_atom_attn._linear(
        p, "diffusion_embed_trunk_single_cond",
        af3_atom_attn._ln(p, "diffusion_lnorm_trunk_single_cond", single_full),
        highest=True,
    )
    queries_single_cond = queries_single_cond + af3_features.convert(g.tokens_to_queries, tsc, layout_axes=(-2,))
    del tsc
    keys_single_cond = af3_features.convert(g.queries_to_keys, queries_single_cond, layout_axes=(-3, -2))
    keys_mask = af3_features.convert(g.queries_to_keys, queries_mask, layout_axes=(-2, -1))

    row_act = af3_atom_attn._linear(p, "diffusion_single_to_pair_cond_row_1", torch.relu(queries_single_cond))
    pair_cond_keys_input = af3_features.convert(g.queries_to_keys, queries_single_cond, layout_axes=(-3, -2))
    col_act = af3_atom_attn._linear(p, "diffusion_single_to_pair_cond_col_1", torch.relu(pair_cond_keys_input))
    pair_act = row_act[:, :, None, :] + col_act[:, None, :, :]
    del row_act, pair_cond_keys_input, col_act

    # Pre-index atom subset query/key tokens for exact banded atom_z scatter (zero [K_orb, L, L, 16] allocation).
    tq, tk = g.tokens_to_queries, g.tokens_to_keys
    max_tok = layout_diff.n_pad - 1
    qi_all = tq.gather_idxs.to(device=device, dtype=torch.long).clamp(0, max_tok)
    ki_all = tk.gather_idxs.to(device=device, dtype=torch.long).clamp(0, max_tok)
    qm_all = tq.gather_mask.to(device=device, dtype=torch.bool)
    km_all = tk.gather_mask.to(device=device, dtype=torch.bool)
    tok_to_copy = layout_diff.tok_to_copy.to(device=device)
    tok_to_local = layout_diff.tok_to_local.to(device=device)
    lut = layout_diff.block_lut.to(device=device, dtype=torch.long)
    uq_all, iq_all = tok_to_copy[qi_all], tok_to_local[qi_all]
    uk_all, ik_all = tok_to_copy[ki_all], tok_to_local[ki_all]
    del qi_all, ki_all

    # Cyclic slot index in pair_table for each representative pair of layout_diff.
    lut_src = pair_table.layout.block_lut.detach().cpu().long()
    h_of_k = [int(lut_src[u_rep, v_rep].item()) for (u_rep, v_rep) in layout_diff.rep_pairs]

    transformer = p.child("transformer")
    num_super = af3_dm.NUM_BLOCKS // af3_dm.SUPER_BLOCK_SIZE
    num_head = int(af3_dm.super_block_weights(transformer, 0, super_block_size=af3_dm.SUPER_BLOCK_SIZE).shape[-1])
    layer_weights = [
        af3_dm.super_block_weights(
            transformer, sb, super_block_size=af3_dm.SUPER_BLOCK_SIZE, num_head=num_head,
        )[:, blk, :].contiguous()
        for sb in range(num_super)
        for blk in range(af3_dm.SUPER_BLOCK_SIZE)
    ]

    band_step = max(1, min(unit_len, DEFAULT_ORBIT_LOGITS_WRITE_BAND_ROWS if plan.diffusion_on_host else cfg.band_rows))
    eff_proj_backend = cfg.backend if cfg.backend in ("torch", "triton", "cute") else "torch"

    def _pair_cond_band(k: int, r0: int, r1: int) -> torch.Tensor:
        u_rep, v_rep = layout_diff.rep_pairs[k]
        z_band = _read_table_row_band(pair_table, h_of_k[k], r0, r1, device=device, dtype=torch.float32)
        rel_band = _af3_relative_encoding_slice_band(
            batch, layout_diff, u_rep, v_rep, r0, r1, use_cyclic_relsym=cfg.use_cyclic_relsym,
        ).to(dtype=torch.float32)
        f2d = torch.cat([z_band, rel_band], dim=-1)
        del z_band, rel_band
        pc = af3_dm._linear(
            p, "pair_cond_initial_projection", af3_dm._ln(p, "pair_cond_initial_norm", f2d), highest=True,
        )
        del f2d
        for idx in range(2):
            pc = pc + af3_blocks.transition_block(p, pc, 2, name=f"pair_transition_{idx}")
        return pc

    def _accumulate_atom_z_band(
        k: int,
        r0: int,
        r1: int,
        pc_band: torch.Tensor,
        target_pair_act: torch.Tensor,
        idx_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> None:
        uq_t, iq_t, qm_t, uk_t, ik_t, km_t = idx_tensors
        rb = r1 - r0
        sub_mask = ((iq_t >= r0) & (iq_t < r1) & qm_t & (uq_t >= 0)).any(dim=1)
        active = torch.nonzero(sub_mask, as_tuple=False).squeeze(-1)
        if active.numel() == 0:
            return
        atom_z_band = af3_atom_attn._linear(
            p, "diffusion_embed_trunk_pair_cond",
            af3_atom_attn._ln(p, "diffusion_lnorm_trunk_pair_cond", pc_band),
            highest=True,
        )
        uq_s, iq_s, qm_s = uq_t[active], iq_t[active], qm_t[active]
        uk_s, ik_s, km_s = uk_t[active], ik_t[active], km_t[active]
        in_band = (
            qm_s[:, :, None]
            & km_s[:, None, :]
            & (uq_s[:, :, None] >= 0)
            & (uk_s[:, None, :] >= 0)
            & (iq_s[:, :, None] >= r0)
            & (iq_s[:, :, None] < r1)
        )
        orb_s = lut[uq_s.clamp(min=0)[:, :, None], uk_s.clamp(min=0)[:, None, :]]
        hit = in_band & (orb_s == k)
        if bool(hit.any()):
            loc_i = (iq_s[:, :, None] - r0).clamp(0, rb - 1)
            loc_j = ik_s[:, None, :].clamp(0, unit_len - 1)
            target_pair_act[active] = target_pair_act[active] + atom_z_band[loc_i, loc_j] * hit[..., None].to(atom_z_band.dtype)
        del atom_z_band

    atom_idx_bundle = (uq_all, iq_all, qm_all, uk_all, ik_all, km_all)
    del uq_all, iq_all, qm_all, uk_all, ik_all, km_all

    l_orb_gpu: torch.Tensor | None = None
    host_l_orb: HostOrbitLogits | None = None
    pair_act_host: HostOrbitTable | None = None
    pin = device.type == "cuda"

    try:
        if plan.diffusion_on_host:
            # Store only normalized pair_act bands in temporary HostOrbitTable (zero GPU pair_cond_orb).
            pair_act_host = HostOrbitTable(k_orb, unit_len, c_pair, cfg.l_orb_dtype, row_band=band_step, pin=pin)
            for r0, r1 in pair_act_host.slabs.bounds:
                rb = r1 - r0
                norm_slab = torch.empty((k_orb, rb, unit_len, c_pair), device=device, dtype=cfg.l_orb_dtype)
                for k in range(k_orb):
                    pc_band = _pair_cond_band(k, r0, r1)
                    _accumulate_atom_z_band(k, r0, r1, pc_band, pair_act, atom_idx_bundle)
                    norm_band = af3_dm._ln(transformer, "pair_input_layer_norm", pc_band)
                    del pc_band
                    norm_slab[k].copy_(norm_band.to(dtype=cfg.l_orb_dtype))
                    del norm_band
                _sync_event(device, pair_act_host.slabs.store(r0, r1, norm_slab))
                del norm_slab
        else:
            l_orb_gpu = torch.zeros(
                (af3_dm.NUM_BLOCKS, num_head, k_orb, unit_len, l_stride),
                device=device, dtype=cfg.l_orb_dtype,
            )
            for r0, r1 in band_bounds(unit_len, band_step):
                for k in range(k_orb):
                    pc_band = _pair_cond_band(k, r0, r1)
                    _accumulate_atom_z_band(k, r0, r1, pc_band, pair_act, atom_idx_bundle)
                    norm_band = af3_dm._ln(transformer, "pair_input_layer_norm", pc_band)
                    del pc_band
                    x_proj = norm_band.to(dtype=cfg.l_orb_dtype)
                    del norm_band
                    for layer_idx in range(af3_dm.NUM_BLOCKS):
                        proj = attention_ops.project_pair_bias(x_proj, layer_weights[layer_idx], backend=eff_proj_backend)
                        l_orb_gpu[layer_idx, :, k, r0:r1, :unit_len].copy_(proj)
                        del proj
                    del x_proj

        del atom_idx_bundle

        # 2. Complete atom encoder static (exact AF3 official quirk on keys_ref_space_uid).
        ref_pos = batch["ref_pos"].to(torch.float32)
        ref_space_uid = batch["ref_space_uid"]
        queries_ref_pos = af3_features.convert(g.token_atoms_to_queries, ref_pos, layout_axes=(-3, -2))
        queries_ref_space_uid = af3_features.convert(g.token_atoms_to_queries, ref_space_uid, layout_axes=(-2, -1))
        keys_ref_pos = af3_features.convert(g.queries_to_keys, queries_ref_pos, layout_axes=(-3, -2))
        keys_ref_space_uid = af3_features.convert(g.queries_to_keys, ref_space_uid, layout_axes=(-2, -1))

        offsets_valid = (queries_ref_space_uid[:, :, None] == keys_ref_space_uid[:, None, :])[..., None]
        offsets = queries_ref_pos[:, :, None, :] - keys_ref_pos[:, None, :, :]
        pair_act = pair_act + af3_atom_attn._linear(p, "diffusion_embed_pair_offsets_1", offsets, highest=True) * offsets_valid
        sq_dists = offsets.square().sum(-1)
        pair_act = (
            pair_act
            + af3_atom_attn._linear(p, "diffusion_embed_pair_distances_1", 1.0 / (1 + sq_dists[:, :, :, None])) * offsets_valid
        )
        pair_act = pair_act + af3_atom_attn._linear(p, "diffusion_embed_pair_offsets_valid", offsets_valid.to(torch.float32))
        pair_act2 = af3_atom_attn._linear(p, "diffusion_pair_mlp_1", torch.relu(pair_act))
        pair_act2 = af3_atom_attn._linear(p, "diffusion_pair_mlp_2", torch.relu(pair_act2))
        pair_act = pair_act + af3_atom_attn._linear(p, "diffusion_pair_mlp_3", torch.relu(pair_act2))
        del pair_act2

        cond_args = (queries_mask, keys_mask, queries_single_cond, keys_single_cond)
        encoder = p.child("diffusion_atom_transformer_encoder")
        encoder_logits = af3_atom_attn.atom_pair_logits(encoder, pair_act, num_blocks=3, num_head=4)
        encoder_blocks = af3_atom_attn.atom_transformer_static(encoder, *cond_args, num_blocks=3)
        decoder = p.child("diffusion_atom_transformer_decoder")
        decoder_logits = af3_atom_attn.atom_pair_logits(decoder, pair_act, num_blocks=3, num_head=4)
        decoder_blocks = af3_atom_attn.atom_transformer_static(decoder, *cond_args, num_blocks=3)
        atoms = af3_atom_attn.AtomCrossAttStatic(
            queries_single_cond, queries_mask, keys_single_cond, keys_mask, pair_act,
            encoder_logits, decoder_logits, encoder_blocks, decoder_blocks,
        )

        # 3. Build pinned double-buffered HostOrbitLogits if diffusion is STREAM.
        if plan.diffusion_on_host:
            assert pair_act_host is not None
            cached_key: list[tuple[int, int] | None] = [None]
            cached_slab: list[torch.Tensor | None] = [None]

            def _project_af3_band(layer: int, k: int, r0: int, r1: int) -> torch.Tensor:
                if cached_key[0] != (r0, r1) or cached_slab[0] is None:
                    cached_slab[0] = None
                    slab = torch.empty((k_orb, r1 - r0, unit_len, c_pair), device=device, dtype=cfg.l_orb_dtype)
                    _sync_event(device, pair_act_host.slabs.load(r0, r1, slab))
                    cached_slab[0] = slab
                    cached_key[0] = (r0, r1)
                return attention_ops.project_pair_bias(
                    cached_slab[0][k], layer_weights[layer], backend=eff_proj_backend,
                )

            try:
                host_l_orb = build_host_orbit_logits(
                    num_layers=af3_dm.NUM_BLOCKS,
                    num_heads=num_head,
                    k_orb=k_orb,
                    unit_len=unit_len,
                    l_stride=l_stride,
                    dtype=cfg.l_orb_dtype,
                    device=device,
                    project_layer_k_band=_project_af3_band,
                    prefetch_depth=plan.prefetch_depth,
                    write_band_rows=band_step,
                    pin=pin,
                    allocate_buffers=False,
                )
            finally:
                cached_slab[0] = None
                pair_act_host.close()
                pair_act_host = None
            host_l_orb.ensure_buffers(device)

        u_flat = layout_diff.unit_idx.reshape(-1).to(device=device)
        lut_i32 = layout_diff.block_lut.to(device=device, dtype=torch.int32)
        mask_u_1 = (batch["seq_mask"].index_select(0, u_flat) != 0).to(torch.uint8).view(1, layout_diff.m, unit_len).contiguous()
        return _AF3VirtualDiffusionStatic(
            atoms=atoms,
            layout=layout_diff,
            u_flat=u_flat,
            lut=lut_i32,
            mask_u_1=mask_u_1,
            l_orb=l_orb_gpu,
            host_l_orb=host_l_orb,
        )
    except BaseException:
        if pair_act_host is not None:
            pair_act_host.close()
        if host_l_orb is not None:
            host_l_orb.close()
        raise


@torch.no_grad()
def _af3_virtual_diffusion_transformer(
    p: ParamScope,
    act: torch.Tensor,
    mask: torch.Tensor | None,
    single_cond: torch.Tensor,
    static: _AF3VirtualDiffusionStatic,
    *,
    l_orb_backend: str,
    allow_tf32: bool | None = None,
    num_blocks: int = af3_dm.NUM_BLOCKS,
    super_block_size: int = af3_dm.SUPER_BLOCK_SIZE,
    num_head: int = 16,
    num_intermediate_factor: int = 2,
) -> torch.Tensor:
    """AF3 24-layer token transformer using :func:`~src.kernels.offset_bias_attention.offset_bias_attention`."""
    layout = static.layout
    m, unit_len = layout.m, layout.unit_len
    lead = act.shape[:-2]
    n_pad = int(act.shape[-2])
    width = int(act.shape[-1])
    bsz = math.prod(lead) if lead else 1
    u_flat = static.u_flat
    lut = static.lut

    act_flat = act.reshape(bsz, n_pad, width)
    act_u = act_flat.index_select(1, u_flat).contiguous()
    sc_u = single_cond.index_select(-2, u_flat)
    sc_u_b = sc_u[None] if sc_u.ndim == 2 else sc_u.reshape(bsz, m * unit_len, sc_u.shape[-1])
    if mask is None:
        mask_u = static.mask_u_1.expand(bsz, m, unit_len)
    else:
        mask_u = (mask.reshape(bsz, n_pad).index_select(1, u_flat) != 0).to(torch.uint8).view(bsz, m, unit_len).contiguous()

    eff_allow_tf32 = attention_ops._tf32_allowed() if allow_tf32 is None else bool(allow_tf32)
    name = p.scope.rsplit("/", 1)[-1]

    if static.host_l_orb is not None:
        layer_iter = static.host_l_orb.iter_layers(act.device)
    else:
        assert static.l_orb is not None
        layer_iter = ((blk_idx, static.l_orb[blk_idx]) for blk_idx in range(num_blocks))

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

            o_5d = offset_bias_attention(
                q_5d, k_5d, v_5d, l_orb_blk, lut,
                key_mask=mask_u,
                scale=key_dim ** (-0.5),
                mask_value=ADDITIVE_MASK_VALUE,
                mask_mode="additive",
                allow_tf32=eff_allow_tf32,
                backend=l_orb_backend,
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


@torch.no_grad()
def _af3_virtual_diffusion_head(
    p: ParamScope,
    positions_noisy: torch.Tensor,
    noise_level: Any,
    batch: Mapping[str, torch.Tensor],
    single_full: torch.Tensor,
    target_feat: torch.Tensor,
    static: _AF3VirtualDiffusionStatic,
    *,
    gathers: af3_features.AtomCrossAtt | None,
    l_orb_backend: str,
    allow_tf32: bool | None = None,
) -> torch.Tensor:
    noise_t = af3_dm._level(noise_level, positions_noisy)
    trunk_single_cond = af3_dm.single_conditioning(p, single_full, target_feat, noise_t, use_conditioning=True)
    atom_mask = batch["pred_dense_atom_mask"].to(positions_noisy.dtype)

    act = (positions_noisy * atom_mask[..., None]) / torch.sqrt(noise_t**2 + af3_dm.SIGMA_DATA**2)
    enc = af3_atom_attn.atom_cross_att_encoder(
        p, batch, "diffusion",
        token_atoms_act=act,
        trunk_single_cond=single_full,
        trunk_pair_cond=None,
        gathers=gathers,
        static=static.atoms,
    )
    act = enc.token_act.to(torch.float32)
    act = act + af3_dm._linear(
        p, "single_cond_embedding_projection",
        af3_dm._ln(p, "single_cond_embedding_norm", trunk_single_cond),
        highest=True,
    )
    act = _af3_virtual_diffusion_transformer(
        p.child("transformer"),
        act,
        None,
        trunk_single_cond.to(torch.float32),
        static,
        l_orb_backend=l_orb_backend,
        allow_tf32=allow_tf32,
    )
    act = af3_dm._ln(p, "output_norm", act)
    position_update = af3_atom_attn.atom_cross_att_decoder(
        p, act, enc, batch, "diffusion",
        gathers=gathers,
        pair_logits=static.atoms.decoder_pair_logits,
        block_statics=static.atoms.decoder_blocks,
    )
    skip_scaling = af3_dm.SIGMA_DATA**2 / (noise_t**2 + af3_dm.SIGMA_DATA**2)
    out_scaling = noise_t * af3_dm.SIGMA_DATA / torch.sqrt(noise_t**2 + af3_dm.SIGMA_DATA**2)
    return (skip_scaling * positions_noisy + out_scaling * position_update) * atom_mask[..., None]


# ------------------------------------------------------------------ Distogram & Confidence Heads


@torch.no_grad()
def _af3_distogram_virtual(
    p: ParamScope,
    pair_table: VirtualPairTable,
    seq_mask: torch.Tensor,
    *,
    band_rows: int,
    return_distogram: bool = False,
) -> dict[str, torch.Tensor]:
    """Exact AF3 ``distogram_head`` directly on :class:`VirtualPairTable` (never allocates ``[N, N, C]``)."""
    layout = pair_table.layout
    m, unit_len, n_pad = layout.m, layout.unit_len, layout.n_pad
    device = seq_mask.device
    weights = p.get("half_logits", "weights")
    num_bins = int(weights.shape[-1])
    breaks = af3_heads.distogram_bin_edges(num_bins=num_bins, device=device)
    is_contact_bin = af3_heads.contact_bin_mask(breaks).to(torch.float32)

    step = max(1, min(unit_len, band_rows))
    contact_orb = torch.empty((m, unit_len, unit_len), device=device, dtype=torch.float32)
    logits_orb = (
        torch.empty((m, unit_len, unit_len, num_bins), device=device, dtype=torch.float32)
        if return_distogram
        else None
    )
    # Stream row/col bands per slice h without materializing [M, L, L, 64] half-logits on GPU.
    for r0, r1 in band_bounds(unit_len, step):
        r_all_cpu: torch.Tensor | None = None
        c_all_cpu: torch.Tensor | None = None
        if pair_table.is_host_backed:
            idx = torch.arange(r0, r1, dtype=torch.long)
            r_all_cpu = pair_table.host_table.gather_local_rows_cpu(idx)
            c_all_cpu = pair_table.host_table.gather_local_cols_cpu(idx)
        for h in range(m):
            h_neg = (-h) % m
            if pair_table.is_host_backed:
                assert r_all_cpu is not None and c_all_cpu is not None
                r_b = r_all_cpu[h].to(device=device, dtype=torch.float32).contiguous()
                c_b = c_all_cpu[h_neg].to(device=device, dtype=torch.float32).transpose(0, 1).contiguous()
            else:
                r_b = pair_table.z_table[h, r0:r1].to(device=device, dtype=torch.float32)
                c_b = pair_table.z_table[h_neg, :, r0:r1].to(device=device, dtype=torch.float32).transpose(0, 1).contiguous()
            logits_b = linear(r_b, weights) + linear(c_b, weights)
            del r_b, c_b
            if logits_orb is not None:
                logits_orb[h, r0:r1] = logits_b
            probs_b = torch.softmax(logits_b, dim=-1)
            del logits_b
            with full_float32_matmul():
                contact_orb[h, r0:r1] = torch.einsum("ijk,k->ij", probs_b, is_contact_bin)
            del probs_b
        del r_all_cpu, c_all_cpu

    contact_probs = torch.zeros((n_pad, n_pad), device=device, dtype=torch.float32)
    u_idx = layout.unit_idx.to(device=device)
    for u in range(m):
        for v in range(m):
            h = (v - u) % m
            contact_probs[u_idx[u][:, None], u_idx[v][None, :]] = contact_orb[h]
    del contact_orb
    sm = seq_mask.to(torch.bool)
    out: dict[str, torch.Tensor] = {"bin_edges": breaks, "contact_probs": (sm[:, None] & sm[None, :]) * contact_probs}
    if logits_orb is not None:
        logits_full = torch.zeros((n_pad, n_pad, num_bins), device=device, dtype=torch.float32)
        for u in range(m):
            for v in range(m):
                h = (v - u) % m
                logits_full[u_idx[u][:, None], u_idx[v][None, :]] = logits_orb[h]
        out["distogram"] = logits_full
    return out


@torch.no_grad()
def _af3_confidence_heads_virtual(
    p: ParamScope,
    batch: Mapping[str, torch.Tensor],
    single_full: torch.Tensor,
    target_feat: torch.Tensor,
    pair_table: VirtualPairTable,
    atom_positions: torch.Tensor,
    *,
    plan: VirtualFoldPlan,
    cfg: VirtualFoldConfig,
    policy: FastPolicy,
    v_gpu_bytes: int | None = None,
) -> dict[str, torch.Tensor]:
    """Run AF3 confidence head across all samples reading ``VirtualPairTable`` via :class:`VirtualBandReader`."""
    device = single_full.device
    dtype = cfg.pair_dtype
    seq_mask = batch["seq_mask"]
    asym_id = batch["asym_id"]
    pb_gather = af3_features.GatherInfo.from_batch(batch, "token_atoms_to_pseudo_beta")
    seq_mask_cast = seq_mask.to(dtype)
    pair_mask = (seq_mask_cast[:, None] * seq_mask_cast[None, :]).to(dtype)
    single_cast = single_full.to(dtype)
    target_cast = target_feat.to(dtype)
    reader = VirtualBandReader(pair_table)
    n_pad, channels = reader.n, reader.channels
    band_rows = max(1, min(n_pad, cfg.band_rows))

    per_sample: list[dict[str, torch.Tensor]] = []
    if not plan.confidence_on_host:
        for pos in atom_positions:
            embed = af3_heads._feature_rows(p, pos, pb_gather, pair_mask, target_cast, dtype)
            pair_act = torch.empty((n_pad, n_pad, channels), dtype=dtype, device=device)
            for start, stop, band in reader.read_row_bands(band_rows, device=device, dtype=dtype):
                torch.add(band, embed(slice(start, stop)), out=pair_act[start:stop])
                del band
            pair_act, s_out = af3_fast_trunk.fast_pairformer_stack(
                p.params, pair_act, single_cast, pair_mask, seq_mask,
                scope=af3_heads.CONFIDENCE_PAIRFORMER_SCOPE, policy=policy, inplace=True,
            )
            row_outputs = af3_heads._row_outputs_to_host(p, pair_act, seq_mask, asym_id, band_rows)
            pde, average_pde = af3_heads._pde_by_rows(p, pair_act, pair_mask, band_rows)
            del pair_act
            out_s = {
                **af3_heads._single_outputs(p, s_out),
                "full_pde": af3_heads._to_host(pde),
                "average_pde": average_pde,
                **row_outputs,
            }
            per_sample.append({key: out_s[key] for key in CONFIDENCE_OUTPUT_KEYS})
        return stack_samples(per_sample)

    # Streamed confidence via HostGrid (chained cuBLAS when dense pair <= 0.55*VRAM, else HostSlabs tile schedule).
    eff_v_gpu = plan.v_gpu_bytes if v_gpu_bytes is None else int(v_gpu_bytes)
    eff_policy, use_slabs, chained = _confidence_stream_policy(
        policy,
        dtype=dtype,
        band_rows=band_rows,
        n_pad=n_pad,
        channels=channels,
        v_gpu_bytes=eff_v_gpu,
    )
    pin = device.type == "cuda"
    grid = HostGrid(n_pad, channels, dtype, pin=pin)
    slabs: HostSlabs | None = None
    try:
        if use_slabs:
            slabs = HostSlabs(n_pad, channels, dtype, pin=pin)
        for pos in atom_positions:
            embed = af3_heads._feature_rows(p, pos, pb_gather, pair_mask, target_cast, dtype)
            stream = PairStream(grid, device, band_rows, prefetch_depth=plan.prefetch_depth, slabs=slabs)
            for (start, stop, band), (_, _, pair_rows) in lockstep(
                reader.read_row_bands(band_rows, device=device, dtype=dtype),
                stream.write(),
            ):
                torch.add(band, embed(slice(start, stop)), out=pair_rows)
                del band
            del pair_rows
            stream, s_out = af3_stream_trunk.stream_pairformer_stack(
                p.params, stream, single_cast, pair_mask, seq_mask,
                scope=af3_heads.CONFIDENCE_PAIRFORMER_SCOPE, policy=eff_policy, chained=chained,
            )
            row_outputs = af3_heads._row_outputs_to_host(p, stream, seq_mask, asym_id, band_rows)
            del stream
            pde, average_pde = af3_heads._pde_by_rows(p, grid, pair_mask, band_rows, plan.prefetch_depth)
            out_s = {
                **af3_heads._single_outputs(p, s_out),
                "full_pde": af3_heads._to_host(pde),
                "average_pde": average_pde,
                **row_outputs,
            }
            per_sample.append({key: out_s[key] for key in CONFIDENCE_OUTPUT_KEYS})
        return stack_samples(per_sample)
    finally:
        if slabs is not None:
            slabs.close()
        grid.close()


def _af3_confidence_scores(batch: Mapping[str, torch.Tensor], confidence: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    num_tokens = int(batch["seq_length"])
    asym_id = batch["asym_id"].cpu()
    frames_mask = batch["frames_mask"].cpu()
    per_sample = [
        af3_heads.ptm_iptm(tm_global, tm_interface, asym_id, frames_mask, num_tokens)
        for tm_global, tm_interface in zip(
            confidence["tmscore_adjusted_pae_global"].cpu(),
            confidence["tmscore_adjusted_pae_interface"].cpu(),
            strict=True,
        )
    ]
    scores = stack_samples(per_sample)
    multichain = torch.unique(asym_id[:num_tokens]).numel() > 1
    scores["ranking_confidence"] = scores["ptm_iptm_average"] if multichain else scores["ptm"]
    return scores


# ------------------------------------------------------------------ Public Entrypoint


@torch.no_grad()
def virtualfold_fold(
    params: OfficialParams,
    batch: Mapping[str, torch.Tensor],
    cfg: VirtualFoldConfig = VirtualFoldConfig(),
    *,
    config: OfficialAF3Config | None = None,
    num_recycles: int | None = None,
    num_samples: int | None = None,
    steps: int | None = None,
    msa_permutations=None,
    msa_gumbel=None,
    draws: af3_dm.SamplerDraws | None = None,
    generator: torch.Generator | None = None,
    atom_layout: str = af3_features.ATOM_LAYOUTS[1],
    v_gpu_bytes: int | None = None,
    v_host_bytes: int | None = None,
    return_embeddings: bool = False,
    return_distogram: bool = False,
    on_phase: Callable[[str], None] | None = None,
    phase_hook: Callable[[str], None] | None = None,
    telemetry_out: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run Pure-CS VirtualFold end-to-end inference for AlphaFold 3 (zero ``torch.fft``)."""
    if on_phase is not None and phase_hook is not None:
        raise ValueError("pass at most one of on_phase or phase_hook")
    if atom_layout not in af3_features.ATOM_LAYOUTS:
        raise ValueError(
            f"atom_layout is one of {', '.join(af3_features.ATOM_LAYOUTS)}, not {atom_layout!r}"
        )
    mark = on_phase or phase_hook or (lambda _name: None)
    model_cfg = config or OfficialAF3Config()
    eff_recycles = model_cfg.num_recycles if num_recycles is None else int(num_recycles)
    if eff_recycles < 0:
        raise ValueError(f"num_recycles must be >= 0, got {eff_recycles}")
    eff_steps = (draws.num_steps if draws is not None else model_cfg.diffusion_steps) if steps is None else int(steps)
    eff_samples = (draws.num_samples if draws is not None else model_cfg.num_samples) if num_samples is None else int(num_samples)

    seq_mask = batch["seq_mask"].to(torch.bool)
    device = seq_mask.device
    n_pad = int(seq_mask.shape[0])
    backend, l_orb_backend = _resolve_backends(cfg, device)
    triattn_cute_preset = _resolve_sm90_triattn_preset(backend, device, cfg.pair_dtype)
    diffusion_allow_tf32 = (
        cfg.diffusion_allow_tf32 if cfg.diffusion_allow_tf32 is not None else attention_ops._tf32_allowed()
    )
    num_real_atoms = int(batch["pred_dense_atom_mask"].to(torch.bool).sum().item())
    eff_atom_layout = (
        af3_features.ATOM_LAYOUTS[0]
        if (atom_layout == af3_features.ATOM_LAYOUTS[1] and num_real_atoms < af3_features.MIN_PACKED_ATOMS)
        else atom_layout
    )

    det_gpu, det_host = detect_device_memory_bytes(device)
    eff_v_gpu = det_gpu if v_gpu_bytes is None else int(v_gpu_bytes)
    eff_v_host = det_host if v_host_bytes is None else int(v_host_bytes)

    # Algorithm 1 Entry Guard.
    layout_cyc = detect_block_table(
        batch["asym_id"],
        batch["entity_id"],
        batch["sym_id"],
        valid_mask=seq_mask,
        n_pad=n_pad,
        device=device,
        use_cyclic_relsym=True,
    )
    if layout_cyc.is_virtual and not cfg.use_cyclic_relsym:
        layout_diff = detect_block_table(
            batch["asym_id"],
            batch["entity_id"],
            batch["sym_id"],
            valid_mask=seq_mask,
            n_pad=n_pad,
            device=device,
            use_cyclic_relsym=False,
        )
    else:
        layout_diff = layout_cyc

    pair_channel = int(params.get(f"{MODEL_SCOPE}/evoformer/left_single", "weights").shape[-1])
    diff_heads = int(af3_dm.super_block_weights(ParamScope(params, af3_dm.HEAD_SCOPE).child("transformer"), 0).shape[-1])
    plan_cfg = dataclasses.replace(
        cfg,
        channels=pair_channel,
        diffusion_layers=af3_dm.NUM_BLOCKS,
        diffusion_heads=diff_heads,
    )
    plan = plan_virtualfold(layout_diff, eff_v_gpu, eff_v_host, cfg=plan_cfg)

    bypassed = not layout_cyc.is_virtual
    telemetry: dict[str, Any] = {
        "model": "af3",
        "m_copies": int(layout_cyc.m),
        "k_phys": int(layout_diff.k_phys),
        "unit_len": int(layout_cyc.unit_len),
        "n_valid": int(layout_cyc.n_valid),
        "n_pad": n_pad,
        "layout_mode": layout_cyc.mode,
        "group_type": layout_diff.group_type,
        "bypassed_m1": bypassed,
        "trunk_tier": plan.trunk,
        "diffusion_tier": plan.diffusion,
        "confidence_tier": plan.confidence,
        "l_orb_offloaded": bool(plan.diffusion_on_host),
        "l_orb_dtype": _dtype_label(cfg.l_orb_dtype),
        "pair_dtype": _dtype_label(cfg.pair_dtype),
        "backend": backend,
        "l_orb_backend": l_orb_backend,
        "atom_layout": eff_atom_layout,
        "diffusion_allow_tf32": bool(diffusion_allow_tf32),
        "use_cuda_graph": bool(cfg.use_cuda_graph),
        "cuda_graph_captured": False,
        "use_cyclic_relsym": bool(cfg.use_cyclic_relsym),
        "force_ooc": bool(cfg.force_ooc),
        "pure_cs": True,
        "trimul_engine": "dense_bypass" if bypassed else "ring_window",
        "msa_engine": "dense_bypass" if bypassed else "spatial",
        "opm_mode": "dense_bypass" if bypassed else "exact_per_copy",
        "detect_ms": round(float(layout_cyc.detect_ms), 4),
        "plan": dataclasses.asdict(plan),
    }

    # Entry Guard fallback: M == 1 (or unsupported partial_am_b1) delegates to exact dense AF3 Model.
    if bypassed:
        prec = PrecisionPolicy("official") if cfg.pair_dtype == torch.bfloat16 else PrecisionPolicy("fp32")
        stream_trunk = plan.trunk_on_host
        use_tiles = bool(stream_trunk and backend in ("triton", "cute"))
        offload_whole_sampling = bool(stream_trunk or plan.diffusion_on_host or plan.confidence_on_host)
        if return_distogram and offload_whole_sampling:
            raise ValueError(
                "return_distogram=True is unsupported when M == 1 STREAM bypass offloads the pair grid "
                "(offload_whole=True)"
            )
        fast_pol = FastPolicy(
            backend=backend,
            dtype=cfg.pair_dtype,
            band_rows=cfg.band_rows,
            trimul_band_rows=None if use_tiles else cfg.trimul_band_rows,
            triangle_attention_cute=triattn_cute_preset,
        )
        model = Model(
            params,
            model_cfg,
            prec,
            fast_policy=fast_pol,
            offload_whole_trunk=stream_trunk,
            offload_whole_template=stream_trunk,
            offload_whole_chained=(stream_trunk and not use_tiles),
            msa_placement="pinned" if (stream_trunk and device.type == "cuda") else "device",
            trimul_tiles=use_tiles,
            template_sum_in_host=stream_trunk,
            atom_layout=eff_atom_layout,
        )
        sampling: dict[str, Any] = {
            "num_steps": eff_steps,
            "num_samples": eff_samples,
            "attention_backend": backend,
            "token_bias_projection": "triton",
            "band_rows": cfg.band_rows,
            "cache_dtype": cfg.l_orb_dtype,
            "offload_whole": offload_whole_sampling,
            "host_logits": bool(plan.diffusion_on_host),
            "draws": draws,
            "generator": generator,
        }
        out = model._forward(
            batch,
            num_recycles=eff_recycles,
            msa_permutations=msa_permutations,
            msa_gumbel=msa_gumbel,
            generator=generator,
            sampling=sampling,
            return_embeddings=return_embeddings,
            return_distogram=return_distogram,
            on_phase=mark,
        )
        telemetry["active_pinned_bytes_after"] = active_pinned_bytes()
        out["virtualfold_telemetry"] = telemetry
        if telemetry_out is not None:
            telemetry_out.update(telemetry)
        return out

    # Pure-CS VirtualFold M >= 2 path.
    model_scope = ParamScope(params, MODEL_SCOPE)
    evo_scope = model_scope.child("evoformer")
    diff_scope = ParamScope(params, af3_dm.HEAD_SCOPE)
    conf_scope = ParamScope(params, af3_heads.CONFIDENCE_HEAD_SCOPE)
    dist_scope = ParamScope(params, af3_heads.DISTOGRAM_HEAD_SCOPE)

    raw_gathers = af3_features.AtomCrossAtt.from_batch(batch)
    gathers = (
        raw_gathers
        if eff_atom_layout == af3_features.ATOM_LAYOUTS[0]
        else af3_features.pack_atom_gathers(raw_gathers, batch["pred_dense_atom_mask"])
    )
    target_feat = af3_atom_attn.create_target_feat_embedding(model_scope, batch, dtype=cfg.pair_dtype, gathers=gathers)
    permutations = msa_pass_permutations(
        batch["msa_mask"],
        eff_recycles + 1,
        permutations=msa_permutations,
        gumbel=msa_gumbel,
        generator=generator,
    )
    trunk_policy = FastPolicy(
        backend=backend,
        dtype=cfg.pair_dtype,
        band_rows=cfg.band_rows,
        trimul_band_rows=cfg.trimul_band_rows,
        triangle_attention_cute=triattn_cute_preset,
    )

    pair_table: VirtualPairTable | None = None
    try:
        single_full, pair_table = _af3_virtual_trunk(
            evo_scope,
            batch,
            target_feat,
            permutations,
            layout=layout_cyc,
            plan=plan,
            cfg=cfg,
            policy=trunk_policy,
            model_cfg=model_cfg,
            telemetry=telemetry,
        )
        mark("trunk")

        # Algorithm 3 Virtual Diffusion (always closes HostOrbitLogits in finally).
        diff_static = _af3_build_virtual_diffusion_static(
            diff_scope,
            batch,
            single_full,
            pair_table,
            layout_diff=layout_diff,
            plan=plan,
            cfg=cfg,
            gathers=gathers,
        )
        try:
            def _denoise_step(
                positions_noisy: torch.Tensor,
                noise_level: Any,
                _static: _AF3VirtualDiffusionStatic = diff_static,
            ) -> torch.Tensor:
                return _af3_virtual_diffusion_head(
                    diff_scope,
                    positions_noisy,
                    noise_level,
                    batch,
                    single_full,
                    target_feat,
                    _static,
                    gathers=gathers,
                    l_orb_backend=l_orb_backend,
                    allow_tf32=diffusion_allow_tf32,
                )

            denoise_fn: Callable[[torch.Tensor, Any], torch.Tensor] = _denoise_step
            use_graph = _should_capture_cuda_graph(
                device, diff_static, cfg, eff_steps, l_orb_backend=l_orb_backend,
            )
            if use_graph:
                graph_shape = (eff_samples, *batch["pred_dense_atom_mask"].shape, 3)
                denoise_fn = graphed_denoiser(_denoise_step, graph_shape, device)
                telemetry["cuda_graph_captured"] = True

            samples = af3_dm.sample(
                denoise_fn,
                batch["pred_dense_atom_mask"],
                num_steps=eff_steps,
                num_samples=eff_samples,
                draws=draws,
                generator=generator,
                batch_samples=True,
            )
            del denoise_fn, _denoise_step
        finally:
            diff_static.close()
        del diff_static
        mark("diffusion")

        # Confidence & distogram heads.
        confidence = _af3_confidence_heads_virtual(
            conf_scope,
            batch,
            single_full,
            target_feat,
            pair_table,
            samples["atom_positions"],
            plan=plan,
            cfg=cfg,
            policy=trunk_policy,
            v_gpu_bytes=eff_v_gpu,
        )
        distogram = _af3_distogram_virtual(
            dist_scope,
            pair_table,
            batch["seq_mask"],
            band_rows=cfg.band_rows,
            return_distogram=return_distogram,
        )
        output: dict[str, Any] = {"diffusion_samples": samples, "distogram": distogram, **confidence}
        output.update(_af3_confidence_scores(batch, confidence))
        if return_embeddings:
            output["single_embeddings"] = single_full
            output["pair_embeddings"] = pair_table.to_dense(device=device, dtype=torch.float32)
        mark("heads")
    finally:
        if pair_table is not None:
            pair_table.close()

    telemetry["active_pinned_bytes_after"] = active_pinned_bytes()
    output["virtualfold_telemetry"] = telemetry
    if telemetry_out is not None:
        telemetry_out.update(telemetry)
    return output
