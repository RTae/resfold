"""Pure-CS VirtualFold shared trunk stacks over :class:`~src.runtime.block_table.VirtualPairTable`.

Mirrors ``src/stacks/gpu.py`` and ``src/stacks/host.py`` while keeping the trunk pair state in
compact cyclic physical storage ``[M, L, L, C]`` (GPU-resident or pinned host slabs according to
:class:`~src.runtime.virtualfold.VirtualFoldPlan`), with zero ``torch.fft``, zero Butterfly/DFT
transforms, and zero dense ``[N, N, C]`` allocation:

* :func:`virtual_pair_updates`: outgoing/incoming Ring-Window TriMul (in-VRAM or OOC ``T_A = 1``),
  Row-0/Col-0 TriAttn, and fused pair transition.
* :func:`virtual_msa_stack`: full-``N`` pure-spatial MSA attention and exact per-copy outer product
  mean honoring AF3's ``opm_first``, Boltz-2's ``opm_after_msa``, and OpenFold3's masked transition
  and ``skip_last_msa_update`` conventions.
* :func:`virtual_pairformer_stack`: pair updates followed by exact ``LSE`` unit-single attention
  (for ``[L, Cs]`` single tracks) or banded :class:`~src.ops.attention.PairBiasAttentionBands` over
  :class:`~src.runtime.block_table.VirtualBandReader` (for full-``N`` ``[N_pad, Cs]`` single tracks),
  plus single transition.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from src.ops import attention as attention_ops
from src.ops import virtual_pair
from src.ops.weights import PairBiasAttentionWeights, PairLogitsWeights
from src.runtime.block_table import HostOrbitTable, VirtualBandReader, VirtualPairTable
from src.runtime.constants import GIB
from src.runtime.memory import working_copy
from src.runtime.policy import FastPolicy
from src.runtime.virtualfold import (
    DEFAULT_OOC_CHANNEL_CHUNK,
    DEFAULT_OOC_ROW_BAND,
    HostRingScratchSlabs,
    VirtualFoldPlan,
    detect_device_memory_bytes,
    ring_window_trimul_ooc,
)
from src.stacks import gpu
from src.stacks.conventions import TrunkConventions
from src.stacks.weights import MSABlockWeights, PairformerBlockWeights, PairUpdateWeights

__all__ = ["virtual_msa_stack", "virtual_pair_updates", "virtual_pairformer_stack"]

_BLOCK_STAGE_GPU_UTILIZATION: float = 0.75
_BLOCK_STAGE_OVERHEAD_BYTES: int = 4 * GIB
_DEFAULT_TRIATTN_HEADS: int = 4


def _check_virtual_pair(pair: VirtualPairTable, policy: FastPolicy) -> None:
    if not isinstance(pair, VirtualPairTable):
        raise TypeError(f"virtual stacks require a VirtualPairTable, got {type(pair).__name__}")
    if pair.closed:
        raise RuntimeError("VirtualPairTable is closed")
    if not pair.layout.is_cyclic:
        raise ValueError(
            f"virtual trunk stacks require cyclic physical indexing (k_phys == m), got "
            f"group_type={pair.layout.group_type!r}, m={pair.layout.m}, k_phys={pair.layout.k_phys}"
        )
    if pair.is_host_backed and pair.dtype != policy.dtype:
        raise ValueError(f"host-backed VirtualPairTable has dtype {pair.dtype}, policy computes in {policy.dtype}")


def _working_virtual_pair(
    pair: VirtualPairTable,
    policy: FastPolicy,
    *,
    inplace: bool,
) -> VirtualPairTable:
    if pair.is_host_backed:
        if pair.dtype != policy.dtype:
            raise ValueError(f"host-backed VirtualPairTable has dtype {pair.dtype}, policy computes in {policy.dtype}")
        return pair
    z_work = working_copy(pair.z_table, policy.dtype, inplace=inplace)
    if z_work is pair.z_table:
        return pair
    return VirtualPairTable(z_work, pair.layout, device=z_work.device, meta=pair.meta)


def _use_ooc_trimul(pair: VirtualPairTable, plan: VirtualFoldPlan | None) -> bool:
    return pair.is_host_backed or (plan is not None and plan.trunk == "STREAM")


def _ooc_params(
    pair: VirtualPairTable,
    plan: VirtualFoldPlan | None,
    channel_chunk: int | None,
) -> tuple[int, int, bool]:
    if plan is not None:
        eff_chunk = plan.ooc_channel_chunk if channel_chunk is None else int(channel_chunk)
        eff_row_band = pair.host_table.row_band if pair.is_host_backed else plan.ooc_row_band
        return eff_chunk, eff_row_band, plan.store_gate
    eff_chunk = DEFAULT_OOC_CHANNEL_CHUNK if channel_chunk is None else int(channel_chunk)
    eff_row_band = pair.host_table.row_band if pair.is_host_backed else DEFAULT_OOC_ROW_BAND
    return eff_chunk, eff_row_band, False


def _can_stage_block_in_vram(
    pair: VirtualPairTable,
    plan: VirtualFoldPlan | None,
    policy: FastPolicy,
    channel_chunk: int | None,
) -> bool:
    """Return True when a host-backed block fits 2U block-staged fusion in GPU VRAM without OOM."""
    if not pair.is_host_backed:
        return False
    v_gpu = plan.v_gpu_bytes if plan is not None else detect_device_memory_bytes(pair.device)[0]
    gpu_budget = int(_BLOCK_STAGE_GPU_UTILIZATION * v_gpu)

    elem_bytes = int(torch.empty((), dtype=policy.dtype).element_size())
    m, unit_len, c, n_pad = pair.m, pair.unit_len, pair.channels, pair.n
    u_bytes = m * unit_len * unit_len * c * elem_bytes
    ooc_chunk, _, _ = _ooc_params(pair, plan, channel_chunk)
    cc = max(1, min(c, ooc_chunk))

    # z_stage (1U) + low_memory TriMul out (1U) + chunk scratch (<= 6 * cc / C * U) vs Row-0 TriAttn.
    trimul_working = 2 * u_bytes + (6 * cc * u_bytes + c - 1) // c
    triattn_working = 2 * u_bytes + _DEFAULT_TRIATTN_HEADS * n_pad * n_pad * elem_bytes
    block_working = max(trimul_working, triattn_working) + _BLOCK_STAGE_OVERHEAD_BYTES
    return block_working <= gpu_budget


@torch.no_grad()
def _lse_single_attention_host(
    w_logits: PairLogitsWeights,
    w_attn: PairBiasAttentionWeights,
    host_table: HostOrbitTable,
    s_unit: torch.Tensor,
    *,
    policy: FastPolicy,
    conventions: TrunkConventions,
    seq_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Stream row slabs from ``host_table`` to compute ``LSE_h(logits)`` without materializing ``[M, L, L, C]``."""
    m, unit_len, c = host_table.m, host_table.unit_len, host_table.channels
    dev = s_unit.device
    s_dt = s_unit.dtype
    heads = int(w_logits.projection.shape[1])
    logits_lse = torch.empty((heads, unit_len, unit_len), device=dev, dtype=s_dt)
    max_rb = max(i1 - i0 for i0, i1 in host_table.slabs.bounds)
    # Reuse one contiguous staging buffer and synchronize each copy event so record_stream blocks never pile up.
    z_band_flat = torch.empty((m * max_rb * unit_len * c,), device=dev, dtype=host_table.dtype)
    try:
        for i0, i1 in host_table.slabs.bounds:
            rb = i1 - i0
            z_band = z_band_flat[: m * rb * unit_len * c].view(m, rb, unit_len, c)
            ev = host_table.slabs.load(i0, i1, z_band)
            if ev is not None:
                if dev.type == "cuda":
                    torch.cuda.current_stream(dev).wait_event(ev)
                sync_fn = getattr(ev, "synchronize", None)
                if callable(sync_fn):
                    sync_fn()
            z_in = z_band.reshape(m * rb, unit_len, c)
            if z_in.dtype != s_dt:
                z_in = z_in.to(dtype=s_dt)
            band_logits = attention_ops.project_pair_logits(
                z_in, w_logits, backend=policy.backend, fast_variance=conventions.single_logits_fast_variance,
            )
            logits_lse[:, i0:i1, :] = torch.logsumexp(
                band_logits.view(heads, m, rb, unit_len).float(), dim=1,
            ).to(dtype=s_dt)
            del z_in, band_logits
    finally:
        del z_band_flat

    unit_mask = (
        torch.ones((unit_len,), device=dev, dtype=s_dt)
        if seq_mask is None
        else seq_mask.to(device=dev, dtype=s_dt)
    )
    return attention_ops.pair_bias_attention(
        s_unit, unit_mask, logits_lse, w_attn,
        backend=policy.backend,
        fast_variance=conventions.single_attention_fast_variance,
        mask_mode=conventions.single_attention_mask_mode,
    )


def _row0_cute_fp16(policy: FastPolicy, conventions: TrunkConventions) -> str | dict | None:
    if (
        conventions.triangle_mask_mode == "where"
        and conventions.bias_from_untransposed
        and conventions.key_mask_swapped
    ):
        return policy.triangle_attention_cute
    return None


@torch.no_grad()
def _pair_updates_on_tensor(
    w: PairUpdateWeights,
    z: torch.Tensor,
    *,
    policy: FastPolicy,
    conventions: TrunkConventions,
    bmm_dtype: torch.dtype | None = None,
    channel_chunk: int | None = None,
    low_memory: bool = False,
) -> torch.Tensor:
    """Run all five pair updates (TriMulOut, TriMulIn, TriAttnStart, TriAttnEnd, PairTransition) in place on ``z``."""
    fv_tm = conventions.triangle_multiplication_fast_variance
    virtual_pair.ring_window_trimul(
        w.triangle_multiplication_outgoing,
        z,
        outgoing=True,
        fast_variance=fv_tm,
        backend=policy.backend,
        bmm_dtype=bmm_dtype,
        channel_chunk=channel_chunk,
        low_memory=low_memory,
    )
    virtual_pair.ring_window_trimul(
        w.triangle_multiplication_incoming,
        z,
        outgoing=False,
        fast_variance=fv_tm,
        backend=policy.backend,
        bmm_dtype=bmm_dtype,
        channel_chunk=channel_chunk,
        low_memory=low_memory,
    )
    row0_cute = _row0_cute_fp16(policy, conventions)
    virtual_pair.row0_triattn(
        w.triangle_attention_starting,
        z,
        transpose=False,
        band_rows=policy.band_rows,
        backend=policy.backend,
        cute_fp16=row0_cute,
        **conventions.triangle_attention(),
    )
    virtual_pair.row0_triattn(
        w.triangle_attention_ending,
        z,
        transpose=True,
        band_rows=policy.band_rows,
        backend=policy.backend,
        cute_fp16=row0_cute,
        **conventions.triangle_attention(),
    )
    m, unit_len, _, c = (int(x) for x in z.shape)
    gpu.transition(w.pair_transition, z.reshape(m * unit_len, unit_len, c), policy, conventions)
    return z


@torch.no_grad()
def virtual_pair_updates(
    w: PairUpdateWeights,
    pair: VirtualPairTable,
    *,
    plan: VirtualFoldPlan | None = None,
    policy: FastPolicy,
    conventions: TrunkConventions,
    bmm_dtype: torch.dtype | None = None,
    channel_chunk: int | None = None,
    scratch_slabs: HostRingScratchSlabs | None = None,
) -> VirtualPairTable:
    """Run all five pair updates (TriMulOut, TriMulIn, TriAttnStart, TriAttnEnd, PairTransition) in place.

    For host-backed :class:`VirtualPairTable` when the block working set fits in VRAM
    (:func:`_can_stage_block_in_vram`) and no explicit OOC ``scratch_slabs`` are supplied, stages
    ``z_stage [M, L, L, C]`` once (``1U`` H2D), runs chunked ``low_memory=True`` Ring-Window TriMul,
    Row-0 TriAttn, and pair transition, and writes back once (``1U`` D2H = ``2U`` total PCIe).
    When ``z_stage`` exceeds the VRAM budget, outgoing and incoming TriMul fall back to out-of-core
    :func:`ring_window_trimul_ooc` (``T_A = 1``).
    """
    _check_virtual_pair(pair, policy)

    if pair.is_host_backed and scratch_slabs is None and _can_stage_block_in_vram(pair, plan, policy, channel_chunk):
        ooc_chunk = max(1, min(pair.channels, _ooc_params(pair, plan, channel_chunk)[0]))
        z_stage = pair.to_tensor(device=pair.device, dtype=policy.dtype).contiguous()
        _pair_updates_on_tensor(
            w,
            z_stage,
            policy=policy,
            conventions=conventions,
            bmm_dtype=bmm_dtype,
            channel_chunk=ooc_chunk,
            low_memory=True,
        )
        pair.host_table.copy_from_tensor(z_stage)
        del z_stage
        return pair

    use_ooc = _use_ooc_trimul(pair, plan)
    fv_tm = conventions.triangle_multiplication_fast_variance

    if use_ooc:
        ooc_chunk, ooc_row_band, store_gate = _ooc_params(pair, plan, channel_chunk)
        ooc_chunk = max(1, min(pair.channels, ooc_chunk))
        ooc_row_band = max(1, min(pair.unit_len, ooc_row_band))
        ring_window_trimul_ooc(
            w.triangle_multiplication_outgoing,
            pair,
            outgoing=True,
            fast_variance=fv_tm,
            device=pair.device,
            bmm_dtype=bmm_dtype,
            channel_chunk=ooc_chunk,
            row_band=ooc_row_band,
            backend=policy.backend,
            store_gate=store_gate,
            scratch_slabs=scratch_slabs,
        )
        ring_window_trimul_ooc(
            w.triangle_multiplication_incoming,
            pair,
            outgoing=False,
            fast_variance=fv_tm,
            device=pair.device,
            bmm_dtype=bmm_dtype,
            channel_chunk=ooc_chunk,
            row_band=ooc_row_band,
            backend=policy.backend,
            store_gate=store_gate,
            scratch_slabs=scratch_slabs,
        )
    else:
        if channel_chunk is not None:
            eff_chunk: int | None = channel_chunk
        elif plan is not None:
            eff_chunk = plan.ring_channel_chunk
        else:
            eff_chunk = None
        _pair_updates_on_tensor(
            w,
            pair.z_table,
            policy=policy,
            conventions=conventions,
            bmm_dtype=bmm_dtype,
            channel_chunk=eff_chunk,
            low_memory=False,
        )
        return pair

    row0_cute = _row0_cute_fp16(policy, conventions)
    if pair.is_host_backed:
        z_stage = pair.to_tensor(device=pair.device, dtype=policy.dtype).contiguous()
        virtual_pair.row0_triattn(
            w.triangle_attention_starting,
            z_stage,
            transpose=False,
            band_rows=policy.band_rows,
            backend=policy.backend,
            cute_fp16=row0_cute,
            **conventions.triangle_attention(),
        )
        virtual_pair.row0_triattn(
            w.triangle_attention_ending,
            z_stage,
            transpose=True,
            band_rows=policy.band_rows,
            backend=policy.backend,
            cute_fp16=row0_cute,
            **conventions.triangle_attention(),
        )
        gpu.transition(
            w.pair_transition,
            z_stage.reshape(pair.m * pair.unit_len, pair.unit_len, pair.channels),
            policy,
            conventions,
        )
        pair.host_table.copy_from_tensor(z_stage)
        del z_stage
        return pair

    z = pair.z_table
    virtual_pair.row0_triattn(
        w.triangle_attention_starting,
        z,
        transpose=False,
        band_rows=policy.band_rows,
        backend=policy.backend,
        cute_fp16=row0_cute,
        **conventions.triangle_attention(),
    )
    virtual_pair.row0_triattn(
        w.triangle_attention_ending,
        z,
        transpose=True,
        band_rows=policy.band_rows,
        backend=policy.backend,
        cute_fp16=row0_cute,
        **conventions.triangle_attention(),
    )
    gpu.transition(
        w.pair_transition,
        z.reshape(pair.m * pair.unit_len, pair.unit_len, pair.channels),
        policy,
        conventions,
    )
    return pair


@torch.no_grad()
def virtual_msa_stack(
    blocks: Sequence[MSABlockWeights],
    msa: torch.Tensor | list[torch.Tensor],
    pair: VirtualPairTable,
    msa_mask: torch.Tensor,
    *,
    pair_mask: torch.Tensor | None = None,
    plan: VirtualFoldPlan | None = None,
    policy: FastPolicy,
    conventions: TrunkConventions,
    bmm_dtype: torch.dtype | None = None,
    channel_chunk: int | None = None,
    seq_chunk: int | None = None,
    inplace: bool = False,
) -> tuple[torch.Tensor, VirtualPairTable]:
    """Pure-CS MSA stack over :class:`VirtualPairTable` honoring AF3, Boltz-2, and OpenFold3 conventions."""
    _check_virtual_pair(pair, policy)
    pair_work = _working_virtual_pair(pair, policy, inplace=inplace)
    owned = isinstance(msa, list)
    held = gpu.msa_holder(msa)
    if not owned:
        held = [working_copy(held.pop(), policy.dtype, inplace=False)]

    stage_block = _can_stage_block_in_vram(pair_work, plan, policy, channel_chunk)
    use_ooc = _use_ooc_trimul(pair_work, plan) and not stage_block
    stage_chunk = (
        max(1, min(pair_work.channels, _ooc_params(pair_work, plan, channel_chunk)[0]))
        if stage_block
        else None
    )
    scratch: HostRingScratchSlabs | None = None
    if use_ooc and len(blocks) > 0:
        ooc_chunk, ooc_row_band, store_gate = _ooc_params(pair_work, plan, channel_chunk)
        eff_pin = pair_work.device.type == "cuda"
        scratch = HostRingScratchSlabs(
            pair_work.m,
            pair_work.unit_len,
            pair_work.channels,
            policy.dtype,
            channel_chunk=max(1, min(pair_work.channels, ooc_chunk)),
            row_band=max(1, min(pair_work.unit_len, ooc_row_band)),
            store_gate=store_gate,
            pin=eff_pin,
        )

    unit_idx = pair_work.layout.unit_idx
    try:
        for k, w in enumerate(blocks):
            skip = conventions.skip_last_msa_update and k == len(blocks) - 1
            gpu.check_msa_block_order(conventions, skip)
            opm_first = conventions.msa_block_order == "opm_first"
            msa_act = working_copy(held.pop(), policy.dtype, inplace=True)

            if stage_block:
                z_stage = pair_work.to_tensor(device=pair_work.device, dtype=policy.dtype).contiguous()
                if opm_first:
                    virtual_pair.exact_per_copy_opm(
                        w.outer_product_mean, msa_act, msa_mask, z_stage, unit_idx,
                        band_rows=policy.band_rows,
                        fast_variance=conventions.outer_product_mean_fast_variance,
                        normalization=conventions.outer_product_mean_normalization,
                        bmm_dtype=bmm_dtype,
                        seq_chunk=seq_chunk,
                    )
                if not skip:
                    msa_act = virtual_pair.spatial_msa_attention(
                        w.msa_attention,
                        msa_act,
                        msa_mask,
                        z_stage,
                        unit_idx,
                        backend=policy.backend,
                        fast_variance=conventions.msa_attention_fast_variance,
                        mask_mode=conventions.msa_mask_mode,
                        band_rows=policy.band_rows,
                        pair_mask=conventions.msa_pair_mask(pair_mask),
                        bmm_dtype=bmm_dtype,
                        seq_chunk=seq_chunk,
                        inplace=True,
                    )
                    gpu.transition(
                        w.msa_transition,
                        msa_act,
                        policy,
                        conventions,
                        update_mask=msa_mask if conventions.msa_transition_masked else None,
                        band_rows=gpu._msa_transition_band_rows(msa_act, policy, conventions),
                    )
                if not opm_first:
                    virtual_pair.exact_per_copy_opm(
                        w.outer_product_mean, msa_act, msa_mask, z_stage, unit_idx,
                        band_rows=policy.band_rows,
                        fast_variance=conventions.outer_product_mean_fast_variance,
                        normalization=conventions.outer_product_mean_normalization,
                        bmm_dtype=bmm_dtype,
                        seq_chunk=seq_chunk,
                    )
                _pair_updates_on_tensor(
                    w.pair,
                    z_stage,
                    policy=policy,
                    conventions=conventions,
                    bmm_dtype=bmm_dtype,
                    channel_chunk=stage_chunk,
                    low_memory=True,
                )
                pair_work.host_table.copy_from_tensor(z_stage)
                del z_stage
                held.append(msa_act)
                continue

            def _run_opm(w_opm, m_in: torch.Tensor) -> None:
                if pair_work.is_host_backed:
                    z_stage = pair_work.to_tensor(device=pair_work.device, dtype=policy.dtype).contiguous()
                    virtual_pair.exact_per_copy_opm(
                        w_opm, m_in, msa_mask, z_stage, unit_idx,
                        band_rows=policy.band_rows,
                        fast_variance=conventions.outer_product_mean_fast_variance,
                        normalization=conventions.outer_product_mean_normalization,
                        bmm_dtype=bmm_dtype,
                        seq_chunk=seq_chunk,
                    )
                    pair_work.host_table.copy_from_tensor(z_stage)
                    del z_stage
                else:
                    virtual_pair.exact_per_copy_opm(
                        w_opm, m_in, msa_mask, pair_work.z_table, unit_idx,
                        band_rows=policy.band_rows,
                        fast_variance=conventions.outer_product_mean_fast_variance,
                        normalization=conventions.outer_product_mean_normalization,
                        bmm_dtype=bmm_dtype,
                        seq_chunk=seq_chunk,
                    )

            if opm_first:
                _run_opm(w.outer_product_mean, msa_act)
            if not skip:
                z_for_msa = (
                    pair_work.to_tensor(device=pair_work.device, dtype=policy.dtype)
                    if pair_work.is_host_backed
                    else pair_work.z_table
                )
                msa_act = virtual_pair.spatial_msa_attention(
                    w.msa_attention,
                    msa_act,
                    msa_mask,
                    z_for_msa,
                    unit_idx,
                    backend=policy.backend,
                    fast_variance=conventions.msa_attention_fast_variance,
                    mask_mode=conventions.msa_mask_mode,
                    band_rows=policy.band_rows,
                    pair_mask=conventions.msa_pair_mask(pair_mask),
                    bmm_dtype=bmm_dtype,
                    seq_chunk=seq_chunk,
                    inplace=True,
                )
                del z_for_msa
                gpu.transition(
                    w.msa_transition,
                    msa_act,
                    policy,
                    conventions,
                    update_mask=msa_mask if conventions.msa_transition_masked else None,
                    band_rows=gpu._msa_transition_band_rows(msa_act, policy, conventions),
                )
            if not opm_first:
                _run_opm(w.outer_product_mean, msa_act)
            virtual_pair_updates(
                w.pair,
                pair_work,
                plan=plan,
                policy=policy,
                conventions=conventions,
                bmm_dtype=bmm_dtype,
                channel_chunk=channel_chunk,
                scratch_slabs=scratch,
            )
            held.append(msa_act)
    finally:
        if scratch is not None:
            scratch.close()

    return held.pop(), pair_work


@torch.no_grad()
def virtual_pairformer_stack(
    blocks: Sequence[PairformerBlockWeights],
    pair: VirtualPairTable,
    single: torch.Tensor | None,
    *,
    seq_mask: torch.Tensor | None = None,
    plan: VirtualFoldPlan | None = None,
    policy: FastPolicy,
    conventions: TrunkConventions,
    bmm_dtype: torch.dtype | None = None,
    channel_chunk: int | None = None,
    inplace: bool = False,
    extra_logit_bias: torch.Tensor | None = None,
) -> tuple[VirtualPairTable, torch.Tensor | None]:
    """Pure-CS Pairformer stack over :class:`VirtualPairTable`.

    Accepts either a unit-factored single track ``[L, Cs]`` (exact ``M^2``-faster ``LSE`` single
    attention) or a full-sequence single track ``[N_pad, Cs]`` (banded :class:`PairBiasAttentionBands`
    streaming row bands via :class:`VirtualBandReader` with zero dense ``[N, N, C]`` allocation).
    """
    _check_virtual_pair(pair, policy)
    gpu.check_extra_logit_bias(single, extra_logit_bias)
    pair_work = _working_virtual_pair(pair, policy, inplace=inplace)

    single_work: torch.Tensor | None = None
    use_unit_single = False
    if single is not None:
        if single.ndim != 2:
            raise ValueError(f"single must be 2D [L, Cs] or [N_pad, Cs], got {tuple(single.shape)}")
        single_work = working_copy(single, policy.single_track_dtype, inplace=False)
        n_s = int(single_work.shape[0])
        if n_s == pair_work.unit_len and extra_logit_bias is None:
            if seq_mask is not None and int(seq_mask.shape[0]) != pair_work.unit_len:
                if n_s != pair_work.n or int(seq_mask.shape[0]) != pair_work.n:
                    raise ValueError(
                        f"unit single track length ({n_s}) mismatches seq_mask length ({int(seq_mask.shape[0])}); "
                        f"pass seq_mask of length {pair_work.unit_len} (or None) for unit single, "
                        f"or single and seq_mask of length {pair_work.n} for full-sequence attention"
                    )
            else:
                use_unit_single = True
        if not use_unit_single:
            if n_s != pair_work.n:
                if n_s == pair_work.unit_len and extra_logit_bias is not None:
                    raise ValueError(
                        f"extra_logit_bias requires a full-sequence single track of length {pair_work.n}, "
                        f"got unit single of length {n_s}"
                    )
                raise ValueError(
                    f"single length {n_s} matches neither unit_len ({pair_work.unit_len}) nor n_pad ({pair_work.n})"
                )
            if seq_mask is None:
                raise ValueError("full-sequence single track [N_pad, Cs] requires seq_mask")
            if int(seq_mask.shape[0]) != pair_work.n:
                raise ValueError(
                    f"seq_mask length ({int(seq_mask.shape[0])}) must match full single length ({pair_work.n})"
                )
            if extra_logit_bias is not None and tuple(extra_logit_bias.shape) != (pair_work.n, pair_work.n):
                raise ValueError(
                    f"extra_logit_bias must be {(pair_work.n, pair_work.n)}, got {tuple(extra_logit_bias.shape)}"
                )

    stage_block = _can_stage_block_in_vram(pair_work, plan, policy, channel_chunk)
    use_ooc = _use_ooc_trimul(pair_work, plan) and not stage_block
    stage_chunk = (
        max(1, min(pair_work.channels, _ooc_params(pair_work, plan, channel_chunk)[0]))
        if stage_block
        else None
    )
    scratch: HostRingScratchSlabs | None = None
    if use_ooc and len(blocks) > 0:
        ooc_chunk, ooc_row_band, store_gate = _ooc_params(pair_work, plan, channel_chunk)
        eff_pin = pair_work.device.type == "cuda"
        scratch = HostRingScratchSlabs(
            pair_work.m,
            pair_work.unit_len,
            pair_work.channels,
            policy.dtype,
            channel_chunk=max(1, min(pair_work.channels, ooc_chunk)),
            row_band=max(1, min(pair_work.unit_len, ooc_row_band)),
            store_gate=store_gate,
            pin=eff_pin,
        )

    reader = (
        VirtualBandReader(pair_work)
        if (single_work is not None and not use_unit_single and not stage_block)
        else None
    )

    def _run_full_single_attn(w_blk: PairformerBlockWeights, band_reader: VirtualBandReader) -> None:
        assert single_work is not None and seq_mask is not None
        attn = attention_ops.PairBiasAttentionBands(
            single_work,
            seq_mask,
            w_blk.single_attention,
            backend=policy.backend,
            fast_variance=conventions.single_attention_fast_variance,
            mask_mode=conventions.single_attention_mask_mode,
        )
        for start, stop, band in band_reader.read_row_bands(
            policy.band_rows, device=single_work.device, dtype=single_work.dtype,
        ):
            logits_band = attention_ops.project_pair_logits(
                band,
                w_blk.single_pair_logits,
                backend=policy.backend,
                fast_variance=conventions.single_logits_fast_variance,
            )
            if extra_logit_bias is not None:
                logits_band = logits_band + extra_logit_bias[start:stop].to(
                    device=logits_band.device, dtype=logits_band.dtype,
                )
            attn.add(start, stop, logits_band)
            del logits_band
        attn.finish()

    try:
        for w in blocks:
            if stage_block:
                z_stage = pair_work.to_tensor(device=pair_work.device, dtype=policy.dtype).contiguous()
                _pair_updates_on_tensor(
                    w.pair,
                    z_stage,
                    policy=policy,
                    conventions=conventions,
                    bmm_dtype=bmm_dtype,
                    channel_chunk=stage_chunk,
                    low_memory=True,
                )
                if single_work is not None:
                    if use_unit_single:
                        virtual_pair.lse_single_attention(
                            w.single_pair_logits,
                            w.single_attention,
                            z_stage,
                            single_work,
                            backend=policy.backend,
                            logits_fast_variance=conventions.single_logits_fast_variance,
                            attention_fast_variance=conventions.single_attention_fast_variance,
                            mask_mode=conventions.single_attention_mask_mode,
                            seq_mask=seq_mask,
                        )
                    else:
                        stage_reader = VirtualBandReader(
                            VirtualPairTable(z_stage, pair_work.layout, device=z_stage.device),
                        )
                        _run_full_single_attn(w, stage_reader)
                        del stage_reader
                pair_work.host_table.copy_from_tensor(z_stage)
                del z_stage
                if single_work is not None:
                    gpu.transition(w.single_transition, single_work, policy, conventions)
                continue

            virtual_pair_updates(
                w.pair,
                pair_work,
                plan=plan,
                policy=policy,
                conventions=conventions,
                bmm_dtype=bmm_dtype,
                channel_chunk=channel_chunk,
                scratch_slabs=scratch,
            )
            if single_work is None:
                continue
            if use_unit_single:
                if pair_work.is_host_backed:
                    _lse_single_attention_host(
                        w.single_pair_logits,
                        w.single_attention,
                        pair_work.host_table,
                        single_work,
                        policy=policy,
                        conventions=conventions,
                        seq_mask=seq_mask,
                    )
                else:
                    virtual_pair.lse_single_attention(
                        w.single_pair_logits,
                        w.single_attention,
                        pair_work.z_table,
                        single_work,
                        backend=policy.backend,
                        logits_fast_variance=conventions.single_logits_fast_variance,
                        attention_fast_variance=conventions.single_attention_fast_variance,
                        mask_mode=conventions.single_attention_mask_mode,
                        seq_mask=seq_mask,
                    )
            else:
                assert reader is not None
                _run_full_single_attn(w, reader)
            gpu.transition(w.single_transition, single_work, policy, conventions)
    finally:
        if scratch is not None:
            scratch.close()

    return pair_work, single_work
