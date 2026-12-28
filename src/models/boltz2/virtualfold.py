"""Pure-CS VirtualFold end-to-end inference for Boltz-2 (Layer 5 model wiring).

Executes exact Boltz-2 inference over PR 1 Layers 1-4 (zero ``torch.fft``, zero Butterfly/DFT):

1. **Entry Guard (Algorithm 1):** :func:`~src.runtime.block_table.detect_block_table` inspects
   ``(asym_id, entity_id, sym_id)`` and ``token_pad_mask``. When ``M == 1`` (or any non-``pure_am``
   layout), delegates cleanly to exact dense :func:`~src.models.boltz2.model.fold` with
   ``bypassed_m1=True``.
2. **Virtual Trunk (Algorithm 2, ``M >= 2``):** runs Boltz-2 input embedder, recycles, optional
   factored templates (``ring_window``), :func:`~src.stacks.virtual.virtual_msa_stack` (preserving
   Boltz-2's doubled MSA residual ``z_before + z_msa``), and
   :func:`~src.stacks.virtual.virtual_pairformer_stack` with exact Boltz-2 mixed precision
   (BF16 pair / FP32 single when ``cfg.pair_dtype == torch.bfloat16``) and ``BOLTZ2_TRUNK_CONVENTIONS``.
3. **Virtual Diffusion (Algorithm 3):** computes banded ``pair_cond`` (never materializing dense
   ``[N, N, C]`` or dense ``pair_norm`` on GPU), gathers atom pair conditioning directly per band,
   stores factored ``L_orb`` in GPU memory or pinned double-buffered
   :class:`~src.runtime.host_orbit_logits.HostOrbitLogits`, and dispatches the token transformer via
   :func:`~src.kernels.offset_bias_attention.offset_bias_attention` with no silent fallback.
4. **Distogram & Confidence Heads:** runs distogram contact mass directly on :class:`VirtualPairTable`
   and un-shares per-sample confidence inputs via :class:`~src.runtime.block_table.VirtualBandReader`
   (GPU-resident or streamed :class:`~src.runtime.host_grid.HostGrid` + :class:`HostSlabs` per plan).
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812

from src.kernels._cute_common import check_cute_device
from src.kernels.offset_bias_attention import offset_bias_attention
from src.models.boltz2 import atom_attention as boltz2_atom_attn
from src.models.boltz2 import bind as boltz2_bind
from src.models.boltz2 import diffusion as boltz2_dm
from src.models.boltz2 import embedders as boltz2_embedders
from src.models.boltz2 import heads as boltz2_heads
from src.models.boltz2 import model as boltz2_model
from src.models.boltz2 import trunk as boltz2_trunk
from src.models.boltz2.compact import (
    atom_to_token_indices,
    gather_rep_atoms,
    gather_tokens_to_atoms,
)
from src.models.boltz2.config import Boltz2Config
from src.models.boltz2.offload_rules import RULES as BOLTZ2_OFFLOAD_RULES
from src.models.boltz2.weights import native_boundaries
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
from src.runtime.host_grid import HostGrid, HostSlabs, active_pinned_bytes, band_bounds, lockstep
from src.runtime.host_orbit_logits import (
    DEFAULT_ORBIT_LOGITS_WRITE_BAND_ROWS,
    HostOrbitLogits,
    build_host_orbit_logits,
)
from src.runtime.legacy.offload_list import Offload
from src.runtime.legacy.offload_list import parse as parse_offload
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
_HOST_LOGITS_MAX_TOKENS: int = 1024


class _NullLogitsSink:
    """Discard sink avoiding multi-hundred-GiB unused 64-bin PAE/PDE host buffers on large inputs."""

    def __setitem__(self, _idx: Any, _val: Any) -> None:
        return None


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
    if not pair_table.is_host_backed:
        return pair_table.z_table[h, r0:r1].to(device=device, dtype=dtype)
    rows_idx = torch.arange(r0, r1, dtype=torch.long)
    gathered = pair_table.host_table.gather_local_rows_cpu(rows_idx)
    out = gathered[h].to(device=device, dtype=dtype).contiguous()
    del gathered
    return out


# ------------------------------------------------------------------ Relative Encoding & Sparse Bonds


@torch.no_grad()
def _boltz2_relative_encoding_slice_band(
    p_rel_pos: Any,
    feats: Mapping[str, torch.Tensor],
    layout: BlockTableLayout,
    u_rep: int,
    v_rep: int,
    r0: int,
    r1: int,
    *,
    fix_sym_check: bool = True,
    cyclic_pos_enc: bool = True,
    use_cyclic_relsym: bool = True,
) -> torch.Tensor:
    """Boltz-2 relative position encoding ``[r1 - r0, L, Cz]`` for one representative ``(u_rep, v_rep)``."""
    dev = feats["token_index"].device
    ri = layout.unit_idx[u_rep, r0:r1].to(device=dev)
    ci = layout.unit_idx[v_rep].to(device=dev)
    r_max = boltz2_embedders.R_MAX
    s_max = boltz2_embedders.S_MAX

    asym_q, asym_k = feats["asym_id"][:, ri, None], feats["asym_id"][:, None, ci]
    res_q, res_k = feats["residue_index"][:, ri, None], feats["residue_index"][:, None, ci]
    tok_q, tok_k = feats["token_index"][:, ri, None], feats["token_index"][:, None, ci]
    ent_q, ent_k = feats["entity_id"][:, ri, None], feats["entity_id"][:, None, ci]
    sym_q, sym_k = feats["sym_id"][:, ri, None], feats["sym_id"][:, None, ci]

    same_chain = asym_q == asym_k
    same_residue = res_q == res_k
    same_entity = ent_q == ent_k
    d_residue = res_q - res_k
    if cyclic_pos_enc and torch.any(feats["cyclic_period"] > 0):
        cp = feats["cyclic_period"]
        period = torch.where(cp > 0, cp, torch.zeros_like(cp) + boltz2_embedders.CYCLIC_PERIOD_UNSET)
        period_k = period[:, None, ci]
        d_residue = (d_residue - period_k * torch.round(d_residue / period_k)).long()
    d_residue = torch.clip(d_residue + r_max, 0, 2 * r_max)
    d_residue = torch.where(same_chain, d_residue, torch.zeros_like(d_residue) + 2 * r_max + 1)
    d_token = torch.clip((tok_q - tok_k) + r_max, 0, 2 * r_max)
    d_token = torch.where(same_chain & same_residue, d_token, torch.zeros_like(d_token) + 2 * r_max + 1)
    d_sym = sym_q - sym_k
    if use_cyclic_relsym:
        d_sym = wrap_entity_cyclic_rel_sym(d_sym, ent_q, same_entity, layout)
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
    return boltz2_embedders._linear(p_rel_pos, "linear_layer", encoding)[0]


@torch.no_grad()
def _boltz2_relative_encoding_trunk_band(
    p_rel_pos: Any,
    feats: Mapping[str, torch.Tensor],
    layout: BlockTableLayout,
    h: int,
    r0: int,
    r1: int,
    *,
    use_cyclic_relsym: bool = True,
) -> torch.Tensor:
    if use_cyclic_relsym or h == 0:
        return _boltz2_relative_encoding_slice_band(
            p_rel_pos, feats, layout, 0, h, r0, r1, use_cyclic_relsym=use_cyclic_relsym,
        )
    m = layout.m
    pos = _boltz2_relative_encoding_slice_band(p_rel_pos, feats, layout, 0, h, r0, r1, use_cyclic_relsym=False)
    neg = _boltz2_relative_encoding_slice_band(p_rel_pos, feats, layout, m - h, 0, r0, r1, use_cyclic_relsym=False)
    return (float(m - h) * pos + float(h) * neg) / float(m)


def _extract_boltz2_sparse_bonds(
    feats: Mapping[str, torch.Tensor],
    layout: BlockTableLayout,
) -> dict[int, list[tuple[int, int, int]]] | None:
    """Return sparse orbit bond edges ``h -> [(li, lj, bond_type), ...]`` when ``token_bond_edges`` is used."""
    if "token_bonds" in feats or "token_bond_edges" not in feats:
        return None
    m = layout.m
    tok_copy = layout.tok_to_copy.detach().cpu()
    tok_local = layout.tok_to_local.detach().cpu()
    edges = feats["token_bond_edges"][0].detach().cpu().long()
    by_h: dict[int, list[tuple[int, int, int]]] = {}
    for e_i in range(int(edges.shape[0])):
        i_g, j_g, b_type = int(edges[e_i, 0].item()), int(edges[e_i, 1].item()), int(edges[e_i, 2].item())
        u = int(tok_copy[i_g].item())
        v = int(tok_copy[j_g].item())
        if u < 0 or v < 0:
            continue
        by_h.setdefault((v - u) % m, []).append((int(tok_local[i_g].item()), int(tok_local[j_g].item()), b_type))
    return by_h


@torch.no_grad()
def _boltz2_token_bonds_band(
    p_root: Any,
    feats: Mapping[str, torch.Tensor],
    layout: BlockTableLayout,
    sparse_edges: Mapping[int, list[tuple[int, int, int]]] | None,
    h: int,
    r0: int,
    r1: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Boltz-2 token bonds ``[r1 - r0, L, Cz]`` in FP32 without allocating ``[N, N, Cz]``."""
    m, unit_len = layout.m, layout.unit_len
    rb = r1 - r0
    type_w = p_root.get("token_bonds_type.weight").to(device=device, dtype=torch.float32)
    base_emb = type_w[0]
    cz = int(base_emb.shape[-1])

    if sparse_edges is not None:
        out = base_emb.view(1, 1, cz).expand(rb, unit_len, cz).clone()
        entries = sparse_edges.get(h)
        if entries:
            bond_one = boltz2_atom_attn._linear(
                p_root, "token_bonds", torch.ones((1, 1), device=device, dtype=torch.float32),
            ).squeeze(0)
            inv_m = 1.0 / float(m)
            for li, lj, b_type in entries:
                if r0 <= li < r1:
                    out[li - r0, lj].add_((bond_one + type_w[b_type] - base_emb) * inv_m)
        return out

    u_idx = layout.unit_idx.to(device=device)
    tb = feats["token_bonds"][0].to(device=device, dtype=torch.float32)
    ty = feats["type_bonds"][0].to(device=device, dtype=torch.long)
    out = torch.zeros((rb, unit_len, cz), device=device, dtype=torch.float32)
    for u in range(m):
        v = (u + h) % m
        ri = u_idx[u, r0:r1]
        ci = u_idx[v]
        b_uv = tb.index_select(0, ri).index_select(1, ci)
        t_uv = ty.index_select(0, ri).index_select(1, ci)
        out.add_(boltz2_atom_attn._linear(p_root, "token_bonds", b_uv) + F.embedding(t_uv, type_w))
    out.div_(float(m))
    return out


# ------------------------------------------------------------------ Factored Templates (Ring-Window, zero FFT)


@torch.no_grad()
def _boltz2_template_geom_band(
    feats: Mapping[str, torch.Tensor],
    u_tok: torch.Tensor,
    t: int,
    r0: int,
    r1: int,
    boundaries: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Boltz-2 SE(3) template pair features strictly for one template ``t`` and row band ``[r0, r1)``."""
    cb_all = feats["template_cb"][0, t, u_tok].float()
    ca_rows = feats["template_ca"][0, t, u_tok[r0:r1]].float()
    cb_mask_all = feats["template_mask_cb"][0, t, u_tok].float()
    fr_mask_all = feats["template_mask_frame"][0, t, u_tok].float()
    vis_all = feats["visibility_ids"][0, t, u_tok]
    f_rot = feats["template_frame_rot"][0, t, u_tok].float().transpose(-1, -2).unsqueeze(0)  # [1, L, 3, 3]
    f_t = feats["template_frame_t"][0, t, u_tok].float().unsqueeze(0).unsqueeze(-1)  # [1, L, 3, 1]

    cb_dists = torch.cdist(cb_all[r0:r1], cb_all)  # [rb, L]
    distogram = F.one_hot(
        (cb_dists.unsqueeze(-1) > boundaries).sum(dim=-1).long(),
        num_classes=boltz2_embedders.TEMPLATE_BINS,
    ).float()
    b_cb_mask = (cb_mask_all[r0:r1, None] * cb_mask_all[None, :]).unsqueeze(-1)
    b_fr_mask = (fr_mask_all[r0:r1, None] * fr_mask_all[None, :]).unsqueeze(-1)
    tmlp_pair_mask = (vis_all[r0:r1, None] == vis_all[None, :]).float().unsqueeze(-1)
    vector = torch.matmul(f_rot, ca_rows.unsqueeze(1).unsqueeze(-1) - f_t)  # [rb, L, 3, 1]
    norm = torch.norm(vector, dim=-1, keepdim=True)
    unit_vec = torch.where(norm > 0, vector / norm, torch.zeros_like(vector)).squeeze(-1)
    return distogram * tmlp_pair_mask, b_cb_mask * tmlp_pair_mask, unit_vec * tmlp_pair_mask, b_fr_mask * tmlp_pair_mask


@torch.no_grad()
def _check_boltz2_template_copy_invariance(
    feats: Mapping[str, torch.Tensor],
    layout: BlockTableLayout,
    *,
    band_rows: int = 256,
    atol: float = 1e-4,
) -> dict[str, Any]:
    m, unit_len = layout.m, layout.unit_len
    dev = feats["template_restype"].device
    u_idx = layout.unit_idx.to(device=dev)
    tmpl_mask = feats["template_mask"][0]
    num_t = int(tmpl_mask.shape[0])
    # Real Boltz-2 batches zero-pad unused template slots up to T = 4; skip inactive slots just like _boltz2_add_templates_virtual.
    active_slots = [t for t in range(num_t) if bool(tmpl_mask[t].any())]
    if not active_slots:
        return {"invariant": True, "mode": "no_active_templates", "max_se3_diff": 0.0}

    vis_all = feats["visibility_ids"][0][:, u_idx.reshape(-1)].view(num_t, m, unit_len)
    for t in active_slots:
        sets = [set(vis_all[t, u].tolist()) for u in range(m)]
        if sum(len(s) for s in sets) != len(set().union(*sets)):
            return {"invariant": False, "mode": "shared_visibility_across_copies", "max_se3_diff": None}
        mc_0 = vis_all[t, 0, :, None] == vis_all[t, 0, None, :]
        for u in range(1, m):
            if not torch.equal(vis_all[t, u, :, None] == vis_all[t, u, None, :], mc_0):
                return {"invariant": False, "mode": "intra_unit_visibility_mismatch", "max_se3_diff": None}

    active_idx = torch.tensor(active_slots, device=dev, dtype=torch.long)
    for key in ("template_mask", "template_restype", "template_mask_cb", "template_mask_frame"):
        active_feat = feats[key].index_select(1, active_idx)
        t0 = active_feat[:, :, u_idx[0]]
        for u in range(1, m):
            if not torch.equal(active_feat[:, :, u_idx[u]], t0):
                return {"invariant": False, "mode": f"{key}_mismatch", "max_se3_diff": None}

    raw_keys = ("template_cb", "template_ca", "template_frame_rot", "template_frame_t")
    if all(
        torch.equal(
            feats[k].index_select(1, active_idx)[:, :, u_idx[u]],
            feats[k].index_select(1, active_idx)[:, :, u_idx[0]],
        )
        for k in raw_keys
        for u in range(1, m)
    ):
        return {"invariant": True, "mode": "raw_bit_identical", "max_se3_diff": 0.0}

    boundaries = torch.linspace(
        boltz2_embedders.TEMPLATE_MIN_DIST,
        boltz2_embedders.TEMPLATE_MAX_DIST,
        boltz2_embedders.TEMPLATE_BINS - 1,
        device=dev,
    )
    step = max(1, min(unit_len, band_rows))
    max_diff = 0.0
    for t in active_slots:
        for r0, r1 in band_bounds(unit_len, step):
            se3_0 = _boltz2_template_geom_band(feats, u_idx[0], t, r0, r1, boundaries)
            for u in range(1, m):
                se3_u = _boltz2_template_geom_band(feats, u_idx[u], t, r0, r1, boundaries)
                diff = max(
                    float((se3_u[0] - se3_0[0]).abs().max().item()),
                    float((se3_u[2] - se3_0[2]).abs().max().item()),
                )
                max_diff = max(max_diff, diff)
                if diff > atol:
                    return {"invariant": False, "mode": "se3_geometry_mismatch", "max_se3_diff": diff}
    return {"invariant": True, "mode": "se3_invariant", "max_se3_diff": round(max_diff, 8)}


@torch.no_grad()
def _boltz2_add_templates_virtual(
    params: Any,
    kept_src: torch.Tensor | HostOrbitTable,  # FP32 [M, L, L, Cz]
    work_host: HostOrbitTable | None,         # policy.dtype [M, L, L, Cz] when STREAM
    feats: Mapping[str, torch.Tensor],
    layout: BlockTableLayout,
    *,
    num_blocks: int,
    plan: VirtualFoldPlan,
    policy: FastPolicy,
    bmm_dtype: torch.dtype | None,
    device: torch.device,
    telemetry: dict[str, Any],
) -> None:
    """Banded Pure-CS Boltz-2 ``template_module`` updating ``kept_src`` (and ``work_host`` in STREAM) in place.

    Computes template features strictly per template ``t`` and per row band ``(r0, r1)`` (never allocating
    unbanded ``[T, L, L, ...]`` tensors or staging full FP32 ``kept_host`` on GPU).
    """
    if not boltz2_embedders.has_template(feats):
        telemetry["template_factored"] = True
        telemetry["template_skipped_empty"] = True
        return

    inv = _check_boltz2_template_copy_invariance(feats, layout, band_rows=policy.band_rows)
    telemetry["template_invariance"] = inv
    if not inv["invariant"]:
        telemetry["template_factored"] = False
        telemetry["template_copy_asymmetric"] = True
        if isinstance(kept_src, HostOrbitTable):
            raise NotImplementedError(
                f"copy-asymmetric Boltz-2 templates ({inv.get('mode')}) are unsupported in STREAM host-table mode"
            )
        dense_z = VirtualPairTable(kept_src, layout, device=device).to_dense(
            device=device, dtype=kept_src.dtype,
        ).unsqueeze(0)
        tok = feats["token_pad_mask"].float()
        pm = tok[:, :, None] * tok[:, None, :]
        out_dense = boltz2_trunk.template_module(params, dense_z, feats, pm, num_blocks=num_blocks, policy=policy)
        del dense_z, pm
        kept_src.add_(project_dense_to_table(out_dense, layout, device=device, dtype=kept_src.dtype))
        return

    telemetry["template_factored"] = True
    telemetry["template_copy_asymmetric"] = False

    p = params.scope(boltz2_trunk.TEMPLATE_MODULE)
    m, unit_len = layout.m, layout.unit_len
    c_tmpl = int(p.get("z_proj.weight").shape[0])
    u0 = layout.unit_idx[0].to(device=device)
    res_u = feats["template_restype"][0, :, u0].float()  # [T, L, 33]
    num_t = int(res_u.shape[0])
    template_mask = feats["template_mask"][0].any(dim=1).float()  # [T]
    num_valid_t = template_mask.sum().clamp(min=1.0)
    boundaries = torch.linspace(
        boltz2_embedders.TEMPLATE_MIN_DIST,
        boltz2_embedders.TEMPLATE_MAX_DIST,
        boltz2_embedders.TEMPLATE_BINS - 1,
        device=device,
    )
    blocks = boltz2_trunk._blocks(params, f"{boltz2_trunk.TEMPLATE_MODULE}.pairformer", num_blocks, single=False)

    def _a_proj_band(t: int, r0: int, r1: int) -> tuple[torch.Tensor, torch.Tensor]:
        rb = r1 - r0
        dgram, cb_m, uv, fr_m = _boltz2_template_geom_band(feats, u0, t, r0, r1, boundaries)
        a_geom = torch.cat([dgram, cb_m, uv, fr_m], dim=-1)
        del dgram, cb_m, uv, fr_m
        res_i = res_u[t, r0:r1, None, :].expand(rb, unit_len, -1)
        res_j = res_u[t, None, :, :].expand(rb, unit_len, -1)
        a_h0 = boltz2_atom_attn._linear(p, "a_proj", torch.cat([a_geom, res_i, res_j], dim=-1))
        a_ho = boltz2_atom_attn._linear(p, "a_proj", torch.cat([torch.zeros_like(a_geom), res_i, res_j], dim=-1))
        del a_geom, res_i, res_j
        return a_h0, a_ho

    if not isinstance(kept_src, HostOrbitTable):
        # GPU_RES mode: banded feature projection per template t and per row band (r0, r1).
        step = max(1, min(unit_len, policy.band_rows))
        z_proj_orb = torch.empty((m, unit_len, unit_len, c_tmpl), device=device, dtype=torch.float32)
        for r0, r1 in band_bounds(unit_len, step):
            z_proj_orb[:, r0:r1].copy_(
                boltz2_atom_attn._linear(p, "z_proj", boltz2_atom_attn._ln(p, "z_norm", kept_src[:, r0:r1]))
            )
        u_sum = torch.zeros((m, unit_len, unit_len, c_tmpl), device=device, dtype=torch.float32)
        tmpl_plan = dataclasses.replace(plan, trunk="GPU_RES")
        for t in range(num_t):
            if float(template_mask[t].item()) == 0.0:
                continue
            v_t = torch.empty((m, unit_len, unit_len, c_tmpl), device=device, dtype=torch.float32)
            for r0, r1 in band_bounds(unit_len, step):
                a_h0, a_ho = _a_proj_band(t, r0, r1)
                v_t[0, r0:r1].copy_(z_proj_orb[0, r0:r1] + a_h0)
                if m > 1:
                    v_t[1:, r0:r1].copy_(z_proj_orb[1:, r0:r1] + a_ho.unsqueeze(0))
                del a_h0, a_ho
            stacked_table = VirtualPairTable(v_t.to(policy.dtype).clone().contiguous(), layout, device=device)
            for blk in blocks:
                virtual_pair_updates(
                    blk.pair,
                    stacked_table,
                    plan=tmpl_plan,
                    policy=policy,
                    conventions=boltz2_trunk.BOLTZ2_TRUNK_CONVENTIONS,
                    bmm_dtype=bmm_dtype,
                )
            # Boltz-2 doubled template residual: v + (v + sum_delta), processed in row bands.
            t_weight = template_mask[t].to(torch.float32)
            for r0, r1 in band_bounds(unit_len, step):
                out_b = v_t[:, r0:r1] + stacked_table.z_table[:, r0:r1].to(torch.float32)
                vr_b = boltz2_atom_attn._ln(p, "v_norm", out_b)
                del out_b
                u_sum[:, r0:r1].add_(vr_b * t_weight)
                del vr_b
            del v_t, stacked_table
        del z_proj_orb
        inv_valid = 1.0 / num_valid_t.to(torch.float32)
        for r0, r1 in band_bounds(unit_len, step):
            kept_src[:, r0:r1].add_(boltz2_atom_attn._linear(p, "u_proj", F.relu(u_sum[:, r0:r1] * inv_valid)))
        del u_sum
        return

    # STREAM mode: all template working tensors stay in pinned HostOrbitTable slabs (zero GPU pair materialization).
    assert work_host is not None
    pin = device.type == "cuda"
    bounds = kept_src.slabs.bounds
    cz = kept_src.channels
    u_sum_host = HostOrbitTable(m, unit_len, c_tmpl, torch.float32, row_band=kept_src.row_band, pin=pin)
    v_kept_host = HostOrbitTable(m, unit_len, c_tmpl, torch.float32, row_band=kept_src.row_band, pin=pin)
    v_work_host = HostOrbitTable(m, unit_len, c_tmpl, policy.dtype, row_band=kept_src.row_band, pin=pin)
    try:
        wrote_any = False
        for t in range(num_t):
            if float(template_mask[t].item()) == 0.0:
                continue
            for r0, r1 in bounds:
                rb = r1 - r0
                z_slab = torch.empty((m, rb, unit_len, cz), device=device, dtype=torch.float32)
                _sync_event(device, kept_src.slabs.load(r0, r1, z_slab))
                zp_slab = boltz2_atom_attn._linear(p, "z_proj", boltz2_atom_attn._ln(p, "z_norm", z_slab))
                del z_slab
                a_h0, a_ho = _a_proj_band(t, r0, r1)
                zp_slab[0].add_(a_h0)
                if m > 1:
                    zp_slab[1:].add_(a_ho.unsqueeze(0))
                del a_h0, a_ho
                _sync_event(device, v_kept_host.slabs.store(r0, r1, zp_slab))
                v_w = zp_slab.to(policy.dtype).contiguous()
                del zp_slab
                _sync_event(device, v_work_host.slabs.store(r0, r1, v_w))
                del v_w

            stacked_table = VirtualPairTable(v_work_host, layout, device=device)
            for blk in blocks:
                virtual_pair_updates(
                    blk.pair,
                    stacked_table,
                    plan=plan,
                    policy=policy,
                    conventions=boltz2_trunk.BOLTZ2_TRUNK_CONVENTIONS,
                    bmm_dtype=bmm_dtype,
                )
            del stacked_table

            t_weight = template_mask[t].to(torch.float32)
            for r0, r1 in bounds:
                rb = r1 - r0
                vk = torch.empty((m, rb, unit_len, c_tmpl), device=device, dtype=torch.float32)
                vw = torch.empty((m, rb, unit_len, c_tmpl), device=device, dtype=policy.dtype)
                _sync_event(device, v_kept_host.slabs.load(r0, r1, vk))
                _sync_event(device, v_work_host.slabs.load(r0, r1, vw))
                vr = boltz2_atom_attn._ln(p, "v_norm", vk + vw.float()) * t_weight
                del vk, vw
                if wrote_any:
                    u_slab = torch.empty((m, rb, unit_len, c_tmpl), device=device, dtype=torch.float32)
                    _sync_event(device, u_sum_host.slabs.load(r0, r1, u_slab))
                    u_slab.add_(vr)
                    del vr
                    _sync_event(device, u_sum_host.slabs.store(r0, r1, u_slab))
                    del u_slab
                else:
                    _sync_event(device, u_sum_host.slabs.store(r0, r1, vr))
                    del vr
            wrote_any = True

        if wrote_any:
            inv_valid = 1.0 / num_valid_t.to(torch.float32)
            for r0, r1 in bounds:
                rb = r1 - r0
                u_slab = torch.empty((m, rb, unit_len, c_tmpl), device=device, dtype=torch.float32)
                z_slab = torch.empty((m, rb, unit_len, cz), device=device, dtype=torch.float32)
                _sync_event(device, u_sum_host.slabs.load(r0, r1, u_slab))
                _sync_event(device, kept_src.slabs.load(r0, r1, z_slab))
                delta = boltz2_atom_attn._linear(p, "u_proj", F.relu(u_slab * inv_valid))
                del u_slab
                z_slab.add_(delta)
                del delta
                _sync_event(device, kept_src.slabs.store(r0, r1, z_slab))
                z_w = z_slab.to(policy.dtype).contiguous()
                del z_slab
                _sync_event(device, work_host.slabs.store(r0, r1, z_w))
                del z_w
    finally:
        v_work_host.close()
        v_kept_host.close()
        u_sum_host.close()


# ------------------------------------------------------------------ Algorithm 2: Boltz-2 Virtual Trunk


@torch.no_grad()
def _boltz2_virtual_trunk(
    params: Any,
    feats: Mapping[str, torch.Tensor],
    s_inputs: torch.Tensor,
    msa_indices: Sequence[torch.Tensor | None],
    *,
    layout: BlockTableLayout,
    plan: VirtualFoldPlan,
    cfg: VirtualFoldConfig,
    policy: FastPolicy,
    config: Boltz2Config,
    telemetry: dict[str, Any],
) -> tuple[torch.Tensor, VirtualPairTable]:
    """Run Boltz-2 recycled trunk directly on :class:`VirtualPairTable` (GPU-res or pinned ``HostOrbitTable``)."""
    m, unit_len = layout.m, layout.unit_len
    device = s_inputs.device
    p_root = params.scope("")
    p_rel = p_root.child("rel_pos")
    cz = config.token_z

    telemetry["s_inputs_copy_rmse"] = round(copy_consistency_rmse(s_inputs, layout), 8)
    s_inputs_unit = project_1d_to_unit(s_inputs, layout)  # [1, L, token_s]
    s_init_unit = boltz2_atom_attn._linear(p_root, "s_init", s_inputs_unit)
    z_left = boltz2_atom_attn._linear(p_root, "z_init_1", s_inputs_unit)[0]
    z_right = boltz2_atom_attn._linear(p_root, "z_init_2", s_inputs_unit)[0]
    contact_enc = p_root.child("contact_conditioning").get("encoding_unspecified").to(device=device, dtype=torch.float32)
    sparse_edges = _extract_boltz2_sparse_bonds(feats, layout)

    msa_blocks = [
        boltz2_trunk.msa_block(params.scope(f"{boltz2_trunk.MSA_MODULE}.layers.{i}"))
        for i in range(config.msa_blocks)
    ]
    pf_blocks = boltz2_trunk._blocks(params, boltz2_trunk.PAIRFORMER, config.pairformer_blocks)
    has_tmpl = boltz2_embedders.has_template(feats)

    def _z_init_slab(r0: int, r1: int) -> torch.Tensor:
        rb = r1 - r0
        base = (z_left[r0:r1, None] + z_right[None] + contact_enc.view(1, 1, cz)).unsqueeze(0).expand(m, rb, unit_len, cz).clone()
        for h in range(m):
            base[h].add_(
                _boltz2_relative_encoding_trunk_band(
                    p_rel, feats, layout, h, r0, r1, use_cyclic_relsym=cfg.use_cyclic_relsym,
                )
            )
            base[h].add_(_boltz2_token_bonds_band(p_root, feats, layout, sparse_edges, h, r0, r1, device=device))
        return base

    s_unit = torch.zeros_like(s_init_unit)  # [1, L, token_s] FP32
    pin = device.type == "cuda"

    if not plan.trunk_on_host:
        step = max(1, min(unit_len, cfg.band_rows))
        z_init_orb = torch.empty((m, unit_len, unit_len, cz), device=device, dtype=torch.float32)
        for r0, r1 in band_bounds(unit_len, step):
            z_init_orb[:, r0:r1].copy_(_z_init_slab(r0, r1))

        z_orb = torch.zeros_like(z_init_orb)
        for indices in msa_indices:
            s_unit = boltz2_embedders.recycle_single(params, s_init_unit, s_unit)
            for r0, r1 in band_bounds(unit_len, step):
                z_orb[:, r0:r1].copy_(boltz2_embedders.recycle_rows(params, z_init_orb[:, r0:r1], z_orb[:, r0:r1]))

            if has_tmpl:
                _boltz2_add_templates_virtual(
                    params, z_orb, None, feats, layout, num_blocks=config.template_blocks,
                    plan=plan, policy=policy, bmm_dtype=cfg.bmm_dtype, device=device, telemetry=telemetry,
                )

            m_emb, msa_mask = boltz2_embedders.msa_embedding(
                params.scope(boltz2_trunk.MSA_MODULE), s_inputs, feats, indices, dtype=policy.dtype,
            )
            held_m = [m_emb[0]]
            del m_emb
            # Clone so in-place virtual_msa_stack never clobbers z_orb when policy.dtype == float32.
            msa_in = VirtualPairTable(z_orb.to(policy.dtype).clone().contiguous(), layout, device=device)
            _, msa_out = virtual_msa_stack(
                msa_blocks, held_m, msa_in, msa_mask[0].float(),
                plan=plan, policy=policy, conventions=boltz2_trunk.BOLTZ2_TRUNK_CONVENTIONS,
                bmm_dtype=cfg.bmm_dtype, inplace=True,
            )
            del held_m, msa_mask
            # Exact Boltz-2 doubled MSA residual: z_before + z_msa.
            z_pf_in = (z_orb.float() + msa_out.z_table.float()).to(policy.dtype).contiguous()
            del msa_in, msa_out

            pf_in = VirtualPairTable(z_pf_in, layout, device=device)
            pf_out, s_pf = virtual_pairformer_stack(
                pf_blocks, pf_in, s_unit[0],
                plan=plan, policy=policy, conventions=boltz2_trunk.BOLTZ2_TRUNK_CONVENTIONS,
                bmm_dtype=cfg.bmm_dtype, inplace=True,
            )
            assert s_pf is not None
            s_unit = s_pf.float().unsqueeze(0)
            z_orb = pf_out.z_table.float()
            del pf_in, pf_out, s_pf

        del z_init_orb
        s_full = expand_unit_to_1d(s_unit, layout, dtype=torch.float32)
        z_final = z_orb.to(dtype=policy.dtype).contiguous() if policy.dtype != torch.float32 else z_orb
        return s_full, VirtualPairTable(z_final, layout, device=device, meta={"model": "boltz2"})

    # STREAM mode: pinned HostOrbitTable pair state + temporary FP32 kept_host for doubled MSA residual.
    work_host = HostOrbitTable(m, unit_len, cz, policy.dtype, row_band=plan.ooc_row_band, pin=pin)
    kept_host = HostOrbitTable(m, unit_len, cz, torch.float32, row_band=plan.ooc_row_band, pin=pin)
    pair_table = VirtualPairTable(work_host, layout, device=device, meta={"model": "boltz2"})
    bounds = work_host.slabs.bounds
    try:
        try:
            for pass_idx, indices in enumerate(msa_indices):
                s_unit = boltz2_embedders.recycle_single(params, s_init_unit, s_unit)
                for r0, r1 in bounds:
                    rb = r1 - r0
                    if pass_idx > 0:
                        prev_w = torch.empty((m, rb, unit_len, cz), device=device, dtype=policy.dtype)
                        _sync_event(device, work_host.slabs.load(r0, r1, prev_w))
                        prev_f32 = prev_w.float()
                        del prev_w
                    else:
                        prev_f32 = torch.zeros((m, rb, unit_len, cz), device=device, dtype=torch.float32)
                    z_rec = boltz2_embedders.recycle_rows(params, _z_init_slab(r0, r1), prev_f32)
                    del prev_f32
                    _sync_event(device, kept_host.slabs.store(r0, r1, z_rec))
                    z_rec_w = z_rec.to(policy.dtype).contiguous()
                    del z_rec
                    _sync_event(device, work_host.slabs.store(r0, r1, z_rec_w))
                    del z_rec_w

                if has_tmpl:
                    _boltz2_add_templates_virtual(
                        params, kept_host, work_host, feats, layout, num_blocks=config.template_blocks,
                        plan=plan, policy=policy, bmm_dtype=cfg.bmm_dtype, device=device, telemetry=telemetry,
                    )

                m_emb, msa_mask = boltz2_embedders.msa_embedding(
                    params.scope(boltz2_trunk.MSA_MODULE), s_inputs, feats, indices, dtype=policy.dtype,
                )
                held_m = [m_emb[0]]
                del m_emb
                _, pair_table = virtual_msa_stack(
                    msa_blocks, held_m, pair_table, msa_mask[0].float(),
                    plan=plan, policy=policy, conventions=boltz2_trunk.BOLTZ2_TRUNK_CONVENTIONS,
                    bmm_dtype=cfg.bmm_dtype, inplace=True,
                )
                del held_m, msa_mask

                # Exact Boltz-2 doubled MSA residual slab-by-slab: kept (FP32) + work.float().
                for r0, r1 in bounds:
                    rb = r1 - r0
                    k_slab = torch.empty((m, rb, unit_len, cz), device=device, dtype=torch.float32)
                    w_slab = torch.empty((m, rb, unit_len, cz), device=device, dtype=policy.dtype)
                    _sync_event(device, kept_host.slabs.load(r0, r1, k_slab))
                    _sync_event(device, work_host.slabs.load(r0, r1, w_slab))
                    w_slab.copy_((k_slab + w_slab.float()).to(policy.dtype))
                    del k_slab
                    _sync_event(device, work_host.slabs.store(r0, r1, w_slab))
                    del w_slab

                pair_table, s_pf = virtual_pairformer_stack(
                    pf_blocks, pair_table, s_unit[0],
                    plan=plan, policy=policy, conventions=boltz2_trunk.BOLTZ2_TRUNK_CONVENTIONS,
                    bmm_dtype=cfg.bmm_dtype, inplace=True,
                )
                assert s_pf is not None
                s_unit = s_pf.float().unsqueeze(0)
                del s_pf
        finally:
            kept_host.close()
        s_full = expand_unit_to_1d(s_unit, layout, dtype=torch.float32)
        return s_full, pair_table
    except BaseException:
        pair_table.close()
        raise


# ------------------------------------------------------------------ Algorithm 3: Boltz-2 Virtual Diffusion


@dataclass
class _Boltz2VirtualDiffusionCond:
    q: torch.Tensor
    c: torch.Tensor
    windows: boltz2_atom_attn.AtomWindows
    atom_enc_bias: torch.Tensor
    atom_dec_bias: torch.Tensor
    fold: boltz2_bind.TokenBiasFold
    layout: BlockTableLayout
    backend: str
    l_orb: torch.Tensor | None = None
    host_l_orb: HostOrbitLogits | None = None

    @property
    def num_heads(self) -> int:
        return self.fold.projection.shape[1] // self.fold.num_layers

    def close(self) -> None:
        if self.host_l_orb is not None:
            self.host_l_orb.close()


@torch.no_grad()
def _boltz2_build_virtual_diffusion_cond(
    params: Any,
    s_trunk: torch.Tensor,
    pair_table: VirtualPairTable,
    feats: Mapping[str, torch.Tensor],
    *,
    layout_diff: BlockTableLayout,
    plan: VirtualFoldPlan,
    cfg: VirtualFoldConfig,
    config: Boltz2Config,
) -> _Boltz2VirtualDiffusionCond:
    """Banded Boltz-2 diffusion conditioning: zero dense ``[N, N, C]`` and zero dense ``pair_norm``."""
    p = params.scope(boltz2_dm.CONDITIONING)
    conditioner = p.child("pairwise_conditioner")
    p_ae = p.child("atom_encoder")
    p_rel = params.scope("rel_pos")
    fold = boltz2_bind.token_bias_fold(params.scope(""))
    num_layers = int(fold.num_layers)
    heads = int(fold.projection.shape[1] // num_layers)
    device = s_trunk.device
    k_orb, unit_len, l_stride = layout_diff.k_phys, layout_diff.unit_len, plan.l_stride
    c_pair = pair_table.channels

    # 1. Atom encoder geometry & single conditioning.
    atom_mask = feats["atom_pad_mask"].bool()
    ref_pos = feats["ref_pos"]
    batch, num_atoms, _ = ref_pos.shape
    if batch != 1:
        raise NotImplementedError(f"Boltz-2 VirtualFold requires batch == 1, got {batch}")
    atom_feats = torch.cat(
        [
            ref_pos,
            feats["ref_charge"].unsqueeze(-1),
            feats["ref_element"],
            feats["ref_atom_name_chars"].reshape(batch, num_atoms, 4 * 64),
        ],
        dim=-1,
    )
    c = boltz2_atom_attn._linear(p_ae, "embed_atom_features", atom_feats, bias=True)
    windows = boltz2_atom_attn.atom_windows(
        num_atoms, config.atoms_per_window_queries, config.atoms_per_window_keys, device=device,
    )
    count = windows.count
    queries, keys = config.atoms_per_window_queries, config.atoms_per_window_keys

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
    pair = boltz2_atom_attn._linear(p_ae, "embed_atompair_ref_pos", d) * v
    pair = pair + boltz2_atom_attn._linear(p_ae, "embed_atompair_ref_dist", d_norm) * v
    pair = pair + boltz2_atom_attn._linear(p_ae, "embed_atompair_mask", v) * v

    q = c
    s_to_c = boltz2_atom_attn._linear(
        p_ae, "s_to_c_trans.1", boltz2_atom_attn._ln(p_ae, "s_to_c_trans.0", s_trunk.float()),
    )
    if "atom_to_token_idx" in feats:
        c = c + gather_tokens_to_atoms(feats, s_to_c).to(c)
        token, has_token, _n = atom_to_token_indices(feats)
        token = token.to(device)
        has_token = has_token.to(device)
    else:
        atom_to_token = feats["atom_to_token"].float()
        c = c + torch.bmm(atom_to_token, s_to_c).to(c)
        token, has_token = boltz2_atom_attn._token_of_atom(atom_to_token)

    token_q = token.view(1, count, queries)[0]
    token_k = windows.to_keys(token.unsqueeze(-1)).view(1, count, keys)[0]
    qm_all = has_token.view(1, count, queries)[0].bool()
    km_all = (windows.to_keys(has_token.unsqueeze(-1).float()).view(1, count, keys)[0] > 0)
    max_tok = layout_diff.n_pad - 1
    tok_to_copy = layout_diff.tok_to_copy.to(device=device)
    tok_to_local = layout_diff.tok_to_local.to(device=device)
    lut = layout_diff.block_lut.to(device=device, dtype=torch.long)
    uq_all, iq_all = tok_to_copy[token_q.long().clamp(0, max_tok)], tok_to_local[token_q.long().clamp(0, max_tok)]
    uk_all, ik_all = tok_to_copy[token_k.long().clamp(0, max_tok)], tok_to_local[token_k.long().clamp(0, max_tok)]

    lut_src = pair_table.layout.block_lut.detach().cpu().long()
    h_of_k = [int(lut_src[u_rep, v_rep].item()) for (u_rep, v_rep) in layout_diff.rep_pairs]
    layer_cols = [fold.projection[:, layer * heads : (layer + 1) * heads] for layer in range(num_layers)]
    band_step = max(1, min(unit_len, DEFAULT_ORBIT_LOGITS_WRITE_BAND_ROWS if plan.diffusion_on_host else cfg.band_rows))

    def _pair_cond_band(k: int, r0: int, r1: int) -> torch.Tensor:
        u_rep, v_rep = layout_diff.rep_pairs[k]
        z_band = _read_table_row_band(pair_table, h_of_k[k], r0, r1, device=device, dtype=torch.float32)
        rel_band = _boltz2_relative_encoding_slice_band(
            p_rel, feats, layout_diff, u_rep, v_rep, r0, r1, use_cyclic_relsym=cfg.use_cyclic_relsym,
        )
        zk = boltz2_dm.pairwise_input_rows(conditioner, z_band, rel_band)
        del z_band, rel_band
        return boltz2_dm._transitions(conditioner, zk, 2, cfg.backend)

    def _accumulate_atom_z_band(
        k: int,
        r0: int,
        r1: int,
        pc_band: torch.Tensor,
        target_pair: torch.Tensor,
        idx_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> None:
        uq_t, iq_t, qm_t, uk_t, ik_t, km_t = idx_tensors
        rb = r1 - r0
        win_mask = ((iq_t >= r0) & (iq_t < r1) & qm_t & (uq_t >= 0)).any(dim=1)
        active = torch.nonzero(win_mask, as_tuple=False).squeeze(-1)
        if active.numel() == 0:
            return
        atom_z_band = boltz2_atom_attn._linear(
            p_ae, "z_to_p_trans.1", boltz2_atom_attn._ln(p_ae, "z_to_p_trans.0", pc_band.float()),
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
            g_chunk = atom_z_band[loc_i, loc_j] * hit[..., None].to(atom_z_band.dtype)
            target_pair[0, active] = target_pair[0, active] + g_chunk.to(target_pair.dtype)
        del atom_z_band

    atom_idx_bundle = (uq_all, iq_all, qm_all, uk_all, ik_all, km_all)
    del uq_all, iq_all, qm_all, uk_all, ik_all, km_all

    l_orb_gpu: torch.Tensor | None = None
    host_l_orb: HostOrbitLogits | None = None
    pair_norm_host: HostOrbitTable | None = None
    pin = device.type == "cuda"
    norm_shape = (c_pair,)

    try:
        if plan.diffusion_on_host:
            pair_norm_host = HostOrbitTable(k_orb, unit_len, c_pair, cfg.l_orb_dtype, row_band=band_step, pin=pin)
            for r0, r1 in pair_norm_host.slabs.bounds:
                rb = r1 - r0
                norm_slab = torch.empty((k_orb, rb, unit_len, c_pair), device=device, dtype=cfg.l_orb_dtype)
                for k in range(k_orb):
                    pc_band = _pair_cond_band(k, r0, r1)
                    _accumulate_atom_z_band(k, r0, r1, pc_band, pair, atom_idx_bundle)
                    norm_band = F.layer_norm(pc_band, norm_shape).float()
                    del pc_band
                    norm_slab[k].copy_(norm_band.to(dtype=cfg.l_orb_dtype))
                    del norm_band
                _sync_event(device, pair_norm_host.slabs.store(r0, r1, norm_slab))
                del norm_slab
        else:
            l_orb_gpu = torch.zeros(
                (num_layers, heads, k_orb, unit_len, l_stride),
                device=device, dtype=cfg.l_orb_dtype,
            )
            for r0, r1 in band_bounds(unit_len, band_step):
                for k in range(k_orb):
                    pc_band = _pair_cond_band(k, r0, r1)
                    _accumulate_atom_z_band(k, r0, r1, pc_band, pair, atom_idx_bundle)
                    norm_band = F.layer_norm(pc_band, norm_shape).float().contiguous()
                    del pc_band
                    x_proj = norm_band.to(dtype=cfg.l_orb_dtype)
                    del norm_band
                    for layer_idx in range(num_layers):
                        proj = attention_ops.project_pair_bias(x_proj, layer_cols[layer_idx], backend=cfg.backend)
                        l_orb_gpu[layer_idx, :, k, r0:r1, :unit_len].copy_(proj)
                        del proj
                    del x_proj

        del atom_idx_bundle

        pair = pair + boltz2_atom_attn._linear(
            p_ae, "c_to_p_trans_q.1", F.relu(c.view(batch, count, queries, 1, c.shape[-1])),
        )
        pair = pair + boltz2_atom_attn._linear(
            p_ae, "c_to_p_trans_k.1", F.relu(windows.to_keys(c).view(batch, count, 1, keys, c.shape[-1])),
        )
        hidden = boltz2_atom_attn._linear(p_ae, "p_mlp.1", F.relu(pair))
        hidden = boltz2_atom_attn._linear(p_ae, "p_mlp.3", F.relu(hidden))
        pair = pair + boltz2_atom_attn._linear(p_ae, "p_mlp.5", F.relu(hidden))
        del hidden

        atom_enc_bias = boltz2_dm._projected(p.child("atom_enc_proj_z"), pair, config.atom_encoder_depth)
        atom_dec_bias = boltz2_dm._projected(p.child("atom_dec_proj_z"), pair, config.atom_decoder_depth)
        del pair

        if plan.diffusion_on_host:
            assert pair_norm_host is not None
            cached_key: list[tuple[int, int] | None] = [None]
            cached_slab: list[torch.Tensor | None] = [None]

            def _project_b2_band(layer: int, k: int, r0: int, r1: int) -> torch.Tensor:
                if cached_key[0] != (r0, r1) or cached_slab[0] is None:
                    cached_slab[0] = None
                    slab = torch.empty((k_orb, r1 - r0, unit_len, c_pair), device=device, dtype=cfg.l_orb_dtype)
                    _sync_event(device, pair_norm_host.slabs.load(r0, r1, slab))
                    cached_slab[0] = slab
                    cached_key[0] = (r0, r1)
                return attention_ops.project_pair_bias(
                    cached_slab[0][k], layer_cols[layer], backend=cfg.backend,
                )

            try:
                host_l_orb = build_host_orbit_logits(
                    num_layers=num_layers,
                    num_heads=heads,
                    k_orb=k_orb,
                    unit_len=unit_len,
                    l_stride=l_stride,
                    dtype=cfg.l_orb_dtype,
                    device=device,
                    project_layer_k_band=_project_b2_band,
                    prefetch_depth=plan.prefetch_depth,
                    write_band_rows=band_step,
                    pin=pin,
                    allocate_buffers=False,
                )
            finally:
                cached_slab[0] = None
                pair_norm_host.close()
                pair_norm_host = None
            host_l_orb.ensure_buffers(device)

        return _Boltz2VirtualDiffusionCond(
            q=q,
            c=c,
            windows=windows,
            atom_enc_bias=atom_enc_bias,
            atom_dec_bias=atom_dec_bias,
            fold=fold,
            layout=layout_diff,
            backend=cfg.backend,
            l_orb=l_orb_gpu,
            host_l_orb=host_l_orb,
        )
    except BaseException:
        if pair_norm_host is not None:
            pair_norm_host.close()
        if host_l_orb is not None:
            host_l_orb.close()
        raise


@torch.no_grad()
def _boltz2_virtual_token_transformer(
    p: Any,
    a: torch.Tensor,
    s: torch.Tensor,
    cond: _Boltz2VirtualDiffusionCond,
    mask: torch.Tensor,
    *,
    l_orb_backend: str,
) -> torch.Tensor:
    """Boltz-2 diffusion token transformer via :func:`~src.kernels.offset_bias_attention.offset_bias_attention`."""
    layout = cond.layout
    m, unit_len = layout.m, layout.unit_len
    bsz, _n_pad, width = (int(x) for x in a.shape)
    num_heads = cond.num_heads
    head_dim = width // num_heads
    u_flat = layout.unit_idx.reshape(-1).to(device=a.device)

    a_u = a.index_select(1, u_flat).contiguous()
    s_u = s.index_select(1, u_flat).contiguous()
    mask_u = (mask.index_select(1, u_flat) != 0).view(bsz, m, unit_len).contiguous()
    lut = layout.block_lut.to(device=a.device, dtype=torch.int32)
    allow_tf32 = boltz2_atom_attn._tf32_allowed()

    if cond.host_l_orb is not None:
        layer_iter = cond.host_l_orb.iter_layers(a.device)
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
            o = offset_bias_attention(
                q, k, v, l_orb_layer, lut,
                key_mask=mask_u,
                scale=head_dim ** (-0.5),
                mask_value=boltz2_atom_attn.ATTENTION_MASK_VALUE,
                mask_mode="additive",
                allow_tf32=allow_tf32,
                backend=l_orb_backend,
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


@torch.no_grad()
def _boltz2_virtual_denoise(
    params: Any,
    noised: torch.Tensor,
    sigma: float,
    s_inputs: torch.Tensor,
    s_trunk: torch.Tensor,
    feats: Mapping[str, torch.Tensor],
    cond: _Boltz2VirtualDiffusionCond,
    *,
    config: Boltz2Config,
    l_orb_backend: str,
) -> torch.Tensor:
    sd = config.sigma_data
    multiplicity = int(noised.shape[0])
    sigma_t = torch.full((multiplicity,), sigma, device=noised.device)
    padded = sigma_t[:, None, None]
    r_in = (1.0 / torch.sqrt(padded**2 + sd**2)) * noised
    times = boltz2_dm.c_noise(sigma_t, sd)

    p = params.scope(boltz2_dm.SCORE_MODEL)
    s, _ = boltz2_dm.single_conditioning(
        p.child("single_conditioner"),
        times,
        s_trunk.repeat_interleave(multiplicity, 0),
        s_inputs.repeat_interleave(multiplicity, 0),
        backend=cond.backend,
    )
    a, q_skip, c_skip = boltz2_atom_attn.atom_attention_encoder(
        p.child("atom_attention_encoder"),
        feats,
        cond.q.float(),
        cond.c.float(),
        cond.atom_enc_bias.float(),
        cond.windows,
        r=r_in,
        multiplicity=multiplicity,
        depth=config.atom_encoder_depth,
        num_heads=config.atom_heads,
    )
    a = a + boltz2_atom_attn._linear(p, "s_to_a_linear.1", boltz2_atom_attn._ln(p, "s_to_a_linear.0", s))
    mask = feats["token_pad_mask"].repeat_interleave(multiplicity, 0).float()
    a = _boltz2_virtual_token_transformer(
        p.child("token_transformer"), a, s, cond, mask, l_orb_backend=l_orb_backend,
    )
    a = boltz2_atom_attn._ln(p, "a_norm", a)
    r_update = boltz2_atom_attn.atom_attention_decoder(
        p.child("atom_attention_decoder"),
        a,
        q_skip,
        c_skip,
        cond.atom_dec_bias.float(),
        feats,
        cond.windows,
        multiplicity=multiplicity,
        depth=config.atom_decoder_depth,
        num_heads=config.atom_heads,
    )
    return (sd**2) / (padded**2 + sd**2) * noised + padded * sd / torch.sqrt(sd**2 + padded**2) * r_update


# ------------------------------------------------------------------ Distogram & Confidence Heads


@torch.no_grad()
def _boltz2_distogram_virtual(
    params: Any,
    pair_table: VirtualPairTable,
    device: torch.device,
    *,
    band_rows: int,
    materialize_logits: bool = False,
    host: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Exact Boltz-2 distogram directly on :class:`VirtualPairTable` (expanding only 2D ``contact``)."""
    layout = pair_table.layout
    m, unit_len, n_pad = layout.m, layout.unit_len, layout.n_pad
    p = params.scope("distogram_module")
    num_bins = int(p.get("distogram.weight").shape[0])
    step = max(1, min(unit_len, band_rows))

    contact_orb = torch.empty((m, unit_len, unit_len), device=device, dtype=torch.float32)
    logits_orb = (
        torch.empty((m, unit_len, unit_len, num_bins), device=device, dtype=torch.float32)
        if materialize_logits
        else None
    )
    for h in range(m):
        h_neg = (-h) % m
        if not pair_table.is_host_backed:
            zh = pair_table.z_table[h].to(device=device, dtype=torch.float32)
            zhn = pair_table.z_table[h_neg].to(device=device, dtype=torch.float32)
            for r0, r1 in band_bounds(unit_len, step):
                sym = (zh[r0:r1] + zhn[:, r0:r1].transpose(0, 1)).contiguous()
                part = boltz2_atom_attn._linear(p, "distogram", sym, bias=True)
                del sym
                contact_orb[h, r0:r1] = boltz2_heads.contact_mass(part)
                if logits_orb is not None:
                    logits_orb[h, r0:r1] = part
                del part
            del zh, zhn
        else:
            host_tbl = pair_table.host_table
            for r0, r1 in band_bounds(unit_len, step):
                idx = torch.arange(r0, r1, dtype=torch.long)
                r_band = host_tbl.gather_local_rows_cpu(idx)[h].to(device=device, dtype=torch.float32)
                c_band = host_tbl.gather_local_cols_cpu(idx)[h_neg].to(device=device, dtype=torch.float32)
                sym = (r_band + c_band.transpose(0, 1)).contiguous()
                del r_band, c_band
                part = boltz2_atom_attn._linear(p, "distogram", sym, bias=True)
                del sym
                contact_orb[h, r0:r1] = boltz2_heads.contact_mass(part)
                if logits_orb is not None:
                    logits_orb[h, r0:r1] = part
                del part

    contact = torch.zeros((1, n_pad, n_pad), device=device, dtype=torch.float32)
    u_idx = layout.unit_idx.to(device=device)
    for u in range(m):
        for v in range(m):
            h = (v - u) % m
            contact[0, u_idx[u][:, None], u_idx[v][None, :]] = contact_orb[h]
    del contact_orb

    pdistogram: torch.Tensor | None = None
    if logits_orb is not None:
        out_dev = torch.device("cpu") if host else device
        logits_full = torch.zeros((n_pad, n_pad, num_bins), device=out_dev, dtype=torch.float32)
        u_idx_out = layout.unit_idx.to(device=out_dev)
        logits_orb_out = logits_orb.to(device=out_dev)
        del logits_orb
        for u in range(m):
            for v in range(m):
                h = (v - u) % m
                logits_full[u_idx_out[u][:, None], u_idx_out[v][None, :]] = logits_orb_out[h]
        pdistogram = logits_full.view(1, n_pad, n_pad, 1, num_bins)
        del logits_orb_out
    return pdistogram, contact


@torch.no_grad()
def _boltz2_confidence_init_virtual(
    params: Any,
    s_inputs: torch.Tensor,
    s: torch.Tensor,
    reader: VirtualBandReader,
    x_pred: torch.Tensor,
    feats: Mapping[str, torch.Tensor],
    *,
    band_rows: int,
    dtype: torch.dtype,
    out_stream: PairStream | None = None,
) -> tuple[torch.Tensor, Any, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Boltz-2 ``confidence_init`` reading trunk pair bands directly from :class:`VirtualBandReader`."""
    p = params.scope(boltz2_heads.CONFIDENCE)
    s_inputs_n = boltz2_atom_attn._ln(p, "s_inputs_norm", s_inputs)
    s_out = boltz2_atom_attn._ln(p, "s_norm", s) + boltz2_atom_attn._linear(p, "s_input_to_s", s_inputs_n)
    x_repr = gather_rep_atoms(feats, x_pred)
    d = torch.cdist(x_repr, x_repr)
    boundaries = native_boundaries().to(d.device)
    to_z = boltz2_atom_attn._linear(p, "s_to_z", s_inputs_n)[0]
    to_z_t = boltz2_atom_attn._linear(p, "s_to_z_transpose", s_inputs_n)[0]
    prod_in1 = boltz2_atom_attn._linear(p, "s_to_z_prod_in1", s_inputs_n)[0]
    prod_in2 = boltz2_atom_attn._linear(p, "s_to_z_prod_in2", s_inputs_n)[0]

    def _rows_of(rows: slice, z_rows: torch.Tensor) -> torch.Tensor:
        out = boltz2_atom_attn._ln(p, "z_norm", z_rows.float())
        out.add_(boltz2_embedders.relative_position_encoding(p.child("rel_pos"), feats, rows=rows)[0])
        out.add_(boltz2_embedders.token_bonds(p, feats, rows)[0])
        out.add_(boltz2_embedders.contact_conditioning(p.child("contact_conditioning"), feats, rows=rows)[0])
        out.add_(to_z[rows, None])
        out.add_(to_z_t[None])
        out.add_(boltz2_atom_attn._linear(p, "s_to_z_prod_out", prod_in1[rows, None] * prod_in2[None]))
        out.add_(
            F.embedding(
                (d[0, rows].unsqueeze(-1) > boundaries).sum(dim=-1).long(),
                p.get("dist_bin_pairwise_embed.weight"),
            )
        )
        return out

    n = reader.n
    device = s_out.device
    mask = feats["token_pad_mask"]
    pair_mask = mask[:, :, None] * mask[:, None, :]
    if out_stream is not None:
        for (start, stop, band), (_, _, target) in lockstep(
            reader.read_row_bands(band_rows, device=device),
            out_stream.write(),
        ):
            target.copy_(_rows_of(slice(start, stop), band))
            del band
        return s_out, out_stream, mask, pair_mask, d

    pair = torch.empty((n, n, reader.channels), dtype=dtype, device=device)
    for start, stop, band in reader.read_row_bands(band_rows, device=device):
        rows = slice(start, stop)
        pair[rows] = _rows_of(rows, band).to(dtype=dtype)
        del band
    return s_out, pair[None], mask, pair_mask, d


@torch.no_grad()
def _boltz2_confidence_virtual(
    params: Any,
    s_inputs: torch.Tensor,
    s: torch.Tensor,
    pair_table: VirtualPairTable,
    x_pred: torch.Tensor,
    feats: Mapping[str, torch.Tensor],
    contact: torch.Tensor,
    *,
    plan: VirtualFoldPlan,
    cfg: VirtualFoldConfig,
    policy: FastPolicy,
    config: Boltz2Config,
) -> dict[str, Any]:
    """Run Boltz-2 confidence across samples reading ``pair_table`` via :class:`VirtualBandReader`."""
    reader = VirtualBandReader(pair_table)
    n, channels = reader.n, reader.channels
    device = s.device
    samples = int(x_pred.shape[0])
    band_rows = max(1, min(n, cfg.band_rows))
    streamed = plan.confidence_on_host
    use_tiles = bool(streamed and policy.backend in ("triton", "cute"))

    if streamed:
        if use_tiles:
            eff_policy = dataclasses.replace(
                policy,
                band_rows=band_rows,
                trimul_band_rows=None,
                stream_pair_logits=True,
                trimul_tile_a_budget_gib=_STREAM_CONFIDENCE_TILE_A_BUDGET_GIB,
            )
        else:
            eff_policy = dataclasses.replace(policy, band_rows=band_rows, stream_pair_logits=True)
    else:
        eff_policy = dataclasses.replace(policy, band_rows=band_rows)

    pairformer = boltz2_heads.confidence_pairformer(
        params,
        num_blocks=config.confidence_pairformer_blocks,
        policy=eff_policy,
        streamed=streamed,
        chained=False,
    )

    keep_host_logits = (not streamed) and (n <= _HOST_LOGITS_MAX_TOKENS)
    if keep_host_logits:
        num_bins = int(params.scope(f"{boltz2_heads.CONFIDENCE}.confidence_heads").get("to_pae_inter_logits.weight").shape[0])
        host_logits: dict[str, Any] = {
            key: torch.empty((samples, n, n, num_bins), device="cpu") for key in boltz2_heads.HOST_KEYS
        }
    else:
        host_logits = dict.fromkeys(boltz2_heads.HOST_KEYS)

    grid: HostGrid | None = None
    slabs: HostSlabs | None = None
    outs: list[dict[str, Any]] = []
    keys: list[str] | None = None
    try:
        if streamed:
            pin = device.type == "cuda"
            grid = HostGrid(n, channels, eff_policy.dtype, pin=pin)
            if use_tiles:
                slabs = HostSlabs(n, channels, eff_policy.dtype, pin=pin)
        for sample in range(samples):
            x = x_pred[sample : sample + 1]
            stream = None if grid is None else PairStream(
                grid, device, band_rows, prefetch_depth=plan.prefetch_depth, slabs=slabs,
            )
            s_c, z_c, mask, pair_mask, d = _boltz2_confidence_init_virtual(
                params, s_inputs, s, reader, x, feats,
                band_rows=band_rows, dtype=eff_policy.dtype, out_stream=stream,
            )
            s_c, z_c = pairformer(s_c, z_c, mask, pair_mask)
            logits_sink = (
                {key: host_logits[key][sample : sample + 1] for key in boltz2_heads.HOST_KEYS}
                if keep_host_logits
                else {key: _NullLogitsSink() for key in boltz2_heads.HOST_KEYS}
            )
            out_s = boltz2_heads.confidence_heads(
                params, s_c, z_c, x, d, feats,
                contact=contact, band_rows=band_rows, logits_out=logits_sink,
            )
            del s_c, z_c, d, stream
            keys = keys or list(out_s)
            outs.append(out_s)
    finally:
        if slabs is not None:
            slabs.close()
        if grid is not None:
            grid.close()

    assert keys is not None
    return boltz2_heads._concat(outs, keys, host_logits)


# ------------------------------------------------------------------ Public Entrypoint


@torch.no_grad()
def virtualfold_fold(
    params: Any,
    feats: Mapping[str, torch.Tensor],
    cfg: VirtualFoldConfig = VirtualFoldConfig(),
    *,
    config: Boltz2Config = Boltz2Config(),
    recycling_steps: int = 3,
    sampling_steps: int = 200,
    samples: int = 1,
    msa_indices: Sequence[torch.Tensor | None] | None = None,
    draws: boltz2_dm.SamplerDraws | None = None,
    v_gpu_bytes: int | None = None,
    v_host_bytes: int | None = None,
    phase_hook: Callable[[str], None] | None = None,
    on_phase: Callable[[str], None] | None = None,
    telemetry_out: dict[str, Any] | None = None,
    return_pair_embeddings: bool = False,
) -> dict[str, Any]:
    """Run Pure-CS VirtualFold end-to-end inference for Boltz-2 (zero ``torch.fft``)."""
    if phase_hook is not None and on_phase is not None:
        raise ValueError("pass at most one of phase_hook or on_phase")
    hook = phase_hook or on_phase or (lambda _name: None)
    boltz2_model.check_supported(feats)

    tok_mask = feats["token_pad_mask"][0].to(torch.bool)
    device = tok_mask.device
    n_pad = int(tok_mask.shape[0])
    backend, l_orb_backend = _resolve_backends(cfg, device)

    passes = int(recycling_steps) + 1
    if passes < 1:
        raise ValueError(f"recycling_steps must be >= 0, got {recycling_steps}")
    if msa_indices is None:
        msa_indices = [None] * passes
    if len(msa_indices) != passes:
        raise ValueError(f"{passes} passes need {passes} MSA subsamples, got {len(msa_indices)}")

    det_gpu, det_host = detect_device_memory_bytes(device)
    eff_v_gpu = det_gpu if v_gpu_bytes is None else int(v_gpu_bytes)
    eff_v_host = det_host if v_host_bytes is None else int(v_host_bytes)

    # Algorithm 1 Entry Guard.
    layout_cyc = detect_block_table(
        feats["asym_id"][0],
        feats["entity_id"][0],
        feats["sym_id"][0],
        valid_mask=tok_mask,
        n_pad=n_pad,
        device=device,
        use_cyclic_relsym=True,
    )
    if layout_cyc.is_virtual and not cfg.use_cyclic_relsym:
        layout_diff = detect_block_table(
            feats["asym_id"][0],
            feats["entity_id"][0],
            feats["sym_id"][0],
            valid_mask=tok_mask,
            n_pad=n_pad,
            device=device,
            use_cyclic_relsym=False,
        )
    else:
        layout_diff = layout_cyc

    fold_meta = boltz2_bind.token_bias_fold(params.scope(""))
    diff_layers = int(fold_meta.num_layers)
    diff_heads = int(fold_meta.projection.shape[1] // diff_layers)
    plan_cfg = dataclasses.replace(
        cfg,
        channels=config.token_z,
        diffusion_layers=diff_layers,
        diffusion_heads=diff_heads,
    )
    plan = plan_virtualfold(layout_diff, eff_v_gpu, eff_v_host, cfg=plan_cfg)

    bypassed = not layout_cyc.is_virtual
    telemetry: dict[str, Any] = {
        "model": "boltz2",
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
        "use_cyclic_relsym": bool(cfg.use_cyclic_relsym),
        "force_ooc": bool(cfg.force_ooc),
        "pure_cs": True,
        "trimul_engine": "dense_bypass" if bypassed else "ring_window",
        "msa_engine": "dense_bypass" if bypassed else "spatial",
        "opm_mode": "dense_bypass" if bypassed else "exact_per_copy",
        "detect_ms": round(float(layout_cyc.detect_ms), 4),
        "plan": dataclasses.asdict(plan),
    }

    # Entry Guard fallback: M == 1 (or unsupported partial_am_b1) delegates cleanly to dense Boltz-2 fold.
    if bypassed:
        prec_name = "native" if cfg.pair_dtype == torch.bfloat16 else "fp32"
        diff_mode = "recompute" if plan.diffusion_on_host else "store"
        if plan.trunk_on_host and not boltz2_embedders.has_template(feats):
            offload = parse_offload("pair:trunk+diffusion+confidence", BOLTZ2_OFFLOAD_RULES, mode=diff_mode)
            trimul_b = cfg.trimul_band_rows
        elif plan.diffusion_on_host or plan.confidence_on_host:
            offload = parse_offload("pair:diffusion+confidence", BOLTZ2_OFFLOAD_RULES, mode=diff_mode)
            trimul_b = None
        else:
            offload = Offload()
            trimul_b = None
        precision = boltz2_model.Boltz2Precision(
            prec_name, backend=backend, band_rows=cfg.band_rows, trimul_band_rows=trimul_b,
        )
        out = boltz2_model.fold(
            params,
            feats,
            recycling_steps=recycling_steps,
            sampling_steps=sampling_steps,
            samples=samples,
            msa_indices=msa_indices,
            draws=draws,
            mode=diff_mode,
            precision=precision,
            config=config,
            offload=offload,
            phase_hook=hook,
        )
        telemetry["active_pinned_bytes_after"] = active_pinned_bytes()
        out["virtualfold_telemetry"] = telemetry
        if telemetry_out is not None:
            telemetry_out.update(telemetry)
        return out

    # Pure-CS VirtualFold M >= 2 path.
    trunk_policy = FastPolicy(
        backend=backend,
        dtype=cfg.pair_dtype,
        single_dtype=torch.float32,
        band_rows=cfg.band_rows,
        trimul_band_rows=cfg.trimul_band_rows,
    )
    s_inputs = boltz2_embedders.input_embedding(params, feats, config)
    hook("embedding")

    pair_table: VirtualPairTable | None = None
    try:
        s_full, pair_table = _boltz2_virtual_trunk(
            params,
            feats,
            s_inputs,
            msa_indices,
            layout=layout_cyc,
            plan=plan,
            cfg=cfg,
            policy=trunk_policy,
            config=config,
            telemetry=telemetry,
        )
        pdistogram, contact = _boltz2_distogram_virtual(
            params,
            pair_table,
            device,
            band_rows=cfg.band_rows,
            materialize_logits=(n_pad <= _HOST_LOGITS_MAX_TOKENS),
            host=plan.confidence_on_host,
        )
        hook("trunk")

        # Algorithm 3 Virtual Diffusion (always closes HostOrbitLogits in finally).
        cond = _boltz2_build_virtual_diffusion_cond(
            params,
            s_full,
            pair_table,
            feats,
            layout_diff=layout_diff,
            plan=plan,
            cfg=cfg,
            config=config,
        )
        try:
            def _denoiser(
                noised: torch.Tensor,
                t_hat: float,
                _cond: _Boltz2VirtualDiffusionCond = cond,
            ) -> torch.Tensor:
                return _boltz2_virtual_denoise(
                    params, noised, t_hat, s_inputs, s_full, feats, _cond,
                    config=config, l_orb_backend=l_orb_backend,
                )

            eff_draws = boltz2_dm.SamplerDraws() if draws is None else draws
            coords = boltz2_dm.sample(
                _denoiser,
                feats["atom_pad_mask"].float(),
                num_steps=sampling_steps,
                multiplicity=samples,
                draws=eff_draws,
                config=config,
            )
            del _denoiser
        finally:
            cond.close()
        del cond
        hook("diffusion")

        out: dict[str, Any] = {
            "pdistogram": pdistogram,
            "s": s_full,
            "z": pair_table.to_dense(device=device, dtype=torch.float32)[None] if return_pair_embeddings else None,
            "sample_atom_coords": coords,
            "pbfactor": boltz2_embedders.bfactor(params.scope("bfactor_module"), s_full),
        }
        out |= _boltz2_confidence_virtual(
            params,
            s_inputs,
            s_full,
            pair_table,
            coords,
            feats,
            contact,
            plan=plan,
            cfg=cfg,
            policy=trunk_policy,
            config=config,
        )
        out["confidence_score"] = boltz2_heads.confidence_score(out)
        hook("confidence")
    finally:
        if pair_table is not None:
            pair_table.close()

    telemetry["active_pinned_bytes_after"] = active_pinned_bytes()
    out["virtualfold_telemetry"] = telemetry
    if telemetry_out is not None:
        telemetry_out.update(telemetry)
    return out
