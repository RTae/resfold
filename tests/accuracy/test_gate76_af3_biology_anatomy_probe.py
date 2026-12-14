"""CPU unit tests for Gate 76 AF3-Native Biological & Geometric 4-Bit Error Anatomy + Causal Study."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from benchmarks.accuracy import gate76_af3_biology_anatomy_probe as gate76
from src.kernels.primitives import gated_linear_unit, layer_norm, linear
from src.kernels.triangle_multiplication import TriangleMultiplicationWeights
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS
from src.models.boltz2.trunk import BOLTZ2_TRUNK_CONVENTIONS
from src.ops.weights import (
    PairBiasAttentionWeights,
    PairLogitsWeights,
    TransitionWeights,
    TriangleAttentionWeights,
)
from src.runtime.policy import FastPolicy
from src.stacks import gpu as trunk_gpu
from src.stacks.weights import PairformerBlockWeights, PairUpdateWeights


def _make_synthetic_bio(
    n_v: int = 40,
    *,
    disorder_count: int = 6,
    add_interface: bool = True,
    add_ligand: bool = True,
    seed: int = 7,
) -> gate76.BioLabels:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    half = n_v // 2
    coords = torch.randn((n_v, 3), generator=gen) * 2.5
    coords[half:] += torch.tensor([50.0, 0.0, 0.0])
    # Place chain-0 tertiary contact (token 0 <-> token half-2, |i-j|>8 when half>=12) within 5 A
    tert_j = max(min(half - 2, n_v - 2), 2)
    coords[tert_j] = coords[0] + torch.tensor([4.5, 0.0, 0.0])
    if add_interface and half + 3 <= n_v:
        coords[half : half + 3] = coords[0:3] + torch.tensor([5.0, 0.0, 0.0])
    if add_ligand:
        coords[n_v - 1] = coords[min(3, half - 1)] + torch.tensor([4.0, 0.0, 0.0])

    asym = torch.zeros(n_v, dtype=torch.long)
    asym[half : n_v - (1 if add_ligand else 0)] = 1
    if add_ligand:
        asym[n_v - 1] = 2

    plddt = torch.full((n_v,), 85.0)
    if disorder_count > 0:
        d_start = min(half // 2, max(0, n_v - disorder_count))
        plddt[d_start : min(n_v, d_start + disorder_count)] = 35.0
    if half >= 8:
        plddt[5:8] = 60.0

    is_lig = torch.zeros(n_v, dtype=torch.bool)
    if add_ligand:
        is_lig[n_v - 1] = True
    is_nuc = torch.zeros(n_v, dtype=torch.bool)

    return gate76.build_bio_labels_from_tensors(
        model="af3",
        n_full=n_v + 4,
        valid_idx=torch.arange(n_v),
        asym_v=asym,
        d3d=torch.cdist(coords, coords),
        plddt_v=plddt,
        is_ligand=is_lig,
        is_nucleic=is_nuc,
        distance_source="synthetic_test",
        plddt_source="synthetic_test",
    )


def _make_synthetic_pf_block(c_pair: int = 32, c_single: int = 32, heads: int = 2, seed: int = 0) -> PairformerBlockWeights:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dtype = torch.bfloat16

    def _w(*shape: int) -> torch.Tensor:
        return (torch.randn(shape, generator=gen) * (shape[0] ** -0.5)).to(dtype)

    def _tm() -> TriangleMultiplicationWeights:
        return TriangleMultiplicationWeights(
            ln_scale=torch.ones(c_pair, dtype=dtype),
            ln_offset=torch.zeros(c_pair, dtype=dtype),
            w_projection=_w(c_pair, 2 * c_pair),
            w_gate=_w(c_pair, 2 * c_pair),
            center_scale=torch.ones(c_pair, dtype=dtype),
            center_offset=torch.zeros(c_pair, dtype=dtype),
            w_output=_w(c_pair, c_pair),
            w_gating=_w(c_pair, c_pair),
        )

    def _ta() -> TriangleAttentionWeights:
        return TriangleAttentionWeights(
            norm_scale=torch.ones(c_pair, dtype=dtype),
            norm_offset=torch.zeros(c_pair, dtype=dtype),
            pair_bias=_w(c_pair, heads),
            q=_w(c_pair, c_pair),
            k=_w(c_pair, c_pair),
            v=_w(c_pair, c_pair),
            gate=_w(c_pair, c_pair),
            output=_w(c_pair, c_pair),
            num_heads=heads,
        )

    def _tr(dim: int) -> TransitionWeights:
        return TransitionWeights(
            norm_scale=torch.ones(dim, dtype=dtype),
            norm_offset=torch.zeros(dim, dtype=dtype),
            glu=_w(dim, 2, 2 * dim),
            output=_w(2 * dim, dim),
        )

    return PairformerBlockWeights(
        pair=PairUpdateWeights(_tm(), _tm(), _ta(), _ta(), _tr(c_pair)),
        single_pair_logits=PairLogitsWeights(
            norm_scale=torch.ones(c_pair, dtype=dtype),
            norm_offset=torch.zeros(c_pair, dtype=dtype),
            projection=_w(c_pair, heads),
        ),
        single_attention=PairBiasAttentionWeights(
            norm_scale=torch.ones(c_single, dtype=dtype),
            norm_offset=torch.zeros(c_single, dtype=dtype),
            q=_w(c_single, c_single),
            q_bias=torch.zeros(c_single, dtype=dtype),
            k=_w(c_single, c_single),
            v=_w(c_single, c_single),
            gate=_w(c_single, c_single),
            output=_w(c_single, c_single),
            num_heads=heads,
        ),
        single_transition=_tr(c_single),
    )


def test_biological_six_buckets_exact_partition_and_detection() -> None:
    bio = _make_synthetic_bio(n_v=40, disorder_count=6, add_interface=True, add_ligand=True)
    masks = list(bio.buckets_6.values())
    total = sum(m.to(torch.int32) for m in masks)
    # Strictly mutually exclusive (every cell == 1) and complete (sum == 100%)
    assert bool((total == 1).all().item())
    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            assert int((masks[i] & masks[j]).sum().item()) == 0
    assert math.isclose(sum(bio.composition["bucket_area_fracs"].values()), 1.0, abs_tol=1e-5)

    # Check interface, tertiary contact, ligand pocket, and powered flags
    assert int(bio.buckets_6["inter_chain_interface_8A"].sum().item()) > 0
    assert int(bio.buckets_6["tertiary_contact_8A"].sum().item()) > 0
    assert int(bio.ligand_pocket_8A.sum().item()) > 0
    assert bio.composition["ligand_token_frac"] > 0.0
    assert not bio.composition["disorder_underpowered"]
    assert not bio.composition["interface_underpowered"]

    # pLDDT 3-bucket partition is exact 100% and mutually exclusive
    p_total = sum(m.to(torch.int32) for m in bio.plddt_buckets.values())
    assert bool((p_total == 1).all().item())
    assert math.isclose(sum(bio.composition["plddt_bucket_area_fracs"].values()), 1.0, abs_tol=1e-5)


def test_underpowered_flags_trigger_when_disorder_or_interface_absent() -> None:
    bio = _make_synthetic_bio(n_v=40, disorder_count=0, add_interface=False, add_ligand=False)
    assert bio.composition["disorder_underpowered"] is True
    assert bio.composition["interface_underpowered"] is True
    assert bio.composition["ligand_token_frac"] == 0.0


def test_plddt_normalization_and_model_extraction() -> None:
    # Boltz-2 0..1 -> 0..100
    b2_norm = gate76.normalize_plddt_0_100(torch.tensor([0.35, 0.65, 0.92]), "boltz2")
    assert torch.allclose(b2_norm, torch.tensor([35.0, 65.0, 92.0]))
    with pytest.raises(ValueError):
        gate76.normalize_plddt_0_100(torch.tensor([35.0, 90.0]), "boltz2")

    # AF3 0..100 stays 0..100; unscaled 0..1 rejected
    af3_norm = gate76.normalize_plddt_0_100(torch.tensor([35.0, 65.0, 92.0]), "af3")
    assert torch.allclose(af3_norm, torch.tensor([35.0, 65.0, 92.0]))
    with pytest.raises(ValueError):
        gate76.normalize_plddt_0_100(torch.tensor([0.35, 0.92]), "af3")

    # End-to-end extract_bio_labels on minimal AF3 batch with pseudo-beta gather + ligand + RNA
    n_tok = 8
    atom_mask = torch.zeros((n_tok, 24), dtype=torch.bool)
    atom_mask[:6, :5] = True  # polymer residues (>= 4 atoms)
    atom_mask[6, 0] = True  # single-atom ligand token
    # token 7 is padding
    seq_mask = torch.tensor([True, True, True, True, True, True, True, False])
    aatype = torch.tensor([0, 1, 2, 22, 23, 26, 20, 0])  # 3 AA, 3 nucleic (22..29), 1 ligand (20)
    asym = torch.tensor([1, 1, 1, 2, 2, 2, 3, 0])
    pos = torch.zeros((2, n_tok, 24, 3))
    for i in range(7):
        pos[1, i, 1] = torch.tensor([float(i) * 3.0, 0.0, 0.0])
        pos[1, i, 0] = torch.tensor([float(i) * 3.0, 0.0, 0.0])
    pb_idxs = torch.arange(n_tok) * 24 + torch.tensor([1, 1, 1, 1, 1, 1, 0, 0])
    batch = {
        "seq_mask": seq_mask,
        "asym_id": asym,
        "aatype": aatype,
        "pred_dense_atom_mask": atom_mask,
        "frames_mask": torch.tensor([True, True, True, True, True, True, False, False]),
        "token_atoms_to_pseudo_beta:gather_idxs": pb_idxs,
        "token_atoms_to_pseudo_beta:gather_mask": seq_mask.clone(),
        "token_atoms_to_pseudo_beta:input_shape": torch.tensor([n_tok, 24]),
    }
    out = {
        "diffusion_samples": {"atom_positions": pos},
        "predicted_lddt": torch.full((2, n_tok, 24), 82.0),
        "ranking_confidence": torch.tensor([0.4, 0.9]),
    }
    bio_af3 = gate76.extract_bio_labels("af3", batch, out)
    assert bio_af3.n_valid == 7
    assert bio_af3.top_sample_index == 1
    assert bio_af3.distance_source == "af3_token_atoms_to_pseudo_beta"
    assert int(bio_af3.is_ligand.sum().item()) == 1
    assert int(bio_af3.is_nucleic.sum().item()) == 3
    assert math.isclose(float(bio_af3.d3d[0, 1].item()), 3.0, abs_tol=1e-4)

    # Boltz-2 extraction check
    b2_batch = {
        "token_pad_mask": torch.tensor([[1.0, 1.0, 1.0, 0.0]]),
        "asym_id": torch.tensor([[0, 0, 1, 0]]),
        "mol_type": torch.tensor([[0, 2, 3, 0]]),  # protein, RNA, ligand, pad
        "token_to_rep_atom_idx": torch.tensor([[0, 1, 2, -1]]),
    }
    b2_out = {
        "sample_atom_coords": torch.tensor([[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [20.0, 0.0, 0.0]]]),
        "plddt": torch.tensor([[0.85, 0.60, 0.40, 0.0]]),
        "confidence_score": torch.tensor([0.88]),
    }
    bio_b2 = gate76.extract_bio_labels("boltz2", b2_batch, b2_out)
    assert bio_b2.n_valid == 3
    assert bio_b2.distance_source == "boltz2_token_to_rep_atom_idx"
    assert torch.allclose(bio_b2.plddt_v, torch.tensor([85.0, 60.0, 40.0]))
    assert int(bio_b2.is_ligand.sum().item()) == 1
    assert int(bio_b2.is_nucleic.sum().item()) == 1


def test_svd_effective_rank_gamma_and_peeling_error_reduction() -> None:
    gen = torch.Generator(device="cpu").manual_seed(123)
    n, c = 24, 32
    # Exact rank-4 orthogonal matrix -> effective_rank == 4.0 and cum_energy[r4] == 1.0
    q_orth, _ = torch.linalg.qr(torch.randn((n, 4), generator=gen))
    v_orth, _ = torch.linalg.qr(torch.randn((n * c, 4), generator=gen))
    x_exact_r4 = (q_orth @ v_orth.t()).reshape(n, n, c)
    svd_r4, _ = gate76.spatial_gram_svd_3d(x_exact_r4, ranks=(4, 8))
    assert math.isclose(svd_r4["effective_rank"], 4.0, abs_tol=0.05)
    assert math.isclose(svd_r4["cum_energy"]["r4"], 1.0, abs_tol=1e-4)

    # Shifted low-rank matrix: high gamma_c and large NVFP4 error drop after r=0 and r=8 peeling
    row_bias = torch.randn((n, 1, c), generator=gen) * 4.0
    col_bias = torch.randn((1, n, c), generator=gen) * 4.0
    u = torch.randn((n, 4), generator=gen) * 2.0
    v = torch.randn((4, n * c), generator=gen) * 0.5
    x_shifted = 10.0 + row_bias + col_bias + (u @ v).reshape(n, n, c) + 0.05 * torch.randn((n, n, c), generator=gen)
    g_stats, _ = gate76.compute_channel_gamma_and_anova_2d(x_shifted)
    assert g_stats["gamma_median"] > 1.5
    assert 0.5 < g_stats["row_col_mean_energy_share"] <= 1.0

    peel = gate76.measure_peeling_nvfp4_reduction(x_shifted, ranks=(8, 16))
    assert peel["r0_mean_centered"]["reduction_pct"] > 30.0
    assert peel["r8_peeled"]["reduction_pct"] > peel["r0_mean_centered"]["reduction_pct"]


def test_random_match_exact_count_and_inverted_disjointness() -> None:
    bio = _make_synthetic_bio(n_v=40, disorder_count=10, add_interface=True, add_ligand=True)
    idx = torch.arange(bio.n_valid)
    off_diag = (idx[:, None] - idx[None, :]).abs() > 1

    m12, s12 = gate76.build_arm_protect_mask("h_a_3d_contact_12A", bio, seed=1)
    mrand, srand = gate76.build_arm_protect_mask("h_a_ctrl_random_match", bio, seed=1)
    mrand_same, srand2 = gate76.build_arm_protect_mask("h_a_ctrl_random_match", bio, seed=1)
    minv, sinv = gate76.build_arm_protect_mask("h_a_ctrl_inverted_distant", bio, seed=1)
    assert m12 is not None and mrand is not None and mrand_same is not None and minv is not None
    assert s12 is None and sinv is None and srand is not None and srand == srand2
    # Deterministic seeding and exact symmetry matching contact_12A (P2-8)
    assert torch.equal(mrand, mrand_same)
    assert torch.equal(mrand, mrand.t())
    assert torch.equal(minv, minv.t())
    # Exact off-diagonal count match
    c12 = int((m12 & off_diag).sum().item())
    crand = int((mrand & off_diag).sum().item())
    cinv = int((minv & off_diag).sum().item())
    assert c12 > 0
    assert c12 == crand == cinv
    # When off-diagonal contact fraction < 50%, inverted distant mask is strictly disjoint off-diagonal
    assert c12 < int(off_diag.sum().item()) // 2
    assert int(((m12 & minv) & off_diag).sum().item()) == 0

    # Core vs inverted disorder exact count match and symmetry
    mcore, _ = gate76.build_arm_protect_mask("h_c_structured_core", bio, seed=1)
    mdis, _ = gate76.build_arm_protect_mask("h_c_ctrl_inverted_disorder", bio, seed=1)
    assert mcore is not None and mdis is not None
    assert torch.equal(mdis, mdis.t())
    assert int((mcore & off_diag).sum().item()) == int((mdis & off_diag).sum().item())


def test_pair_grid_and_operand_transforms_preserve_protected_and_padding() -> None:
    """P1-5 / P1-6: clean-vs-outlier (1e4 padding + 500.0 protected) bulk invariance for pure-mask AND combo arms."""
    bio = _make_synthetic_bio(n_v=24, disorder_count=4, add_interface=True, add_ligand=False)
    n_full, n_v, c = bio.n_full, bio.n_valid, 32
    gen = torch.Generator(device="cpu").manual_seed(42)
    pair_mask = torch.zeros((n_full, n_full), dtype=torch.bfloat16)
    pair_mask[:n_v, :n_v] = 1.0
    valid_2d = pair_mask > 0.5
    prot_v, _ = gate76.build_arm_protect_mask("h_a_3d_contact_12A", bio, seed=1)
    assert prot_v is not None
    prot_full = gate76.expand_mask_to_full(prot_v, bio, torch.device("cpu"))
    assert prot_full is not None
    bulk_v = ~prot_v
    bulk_full = valid_2d & (~prot_full)

    act_base = torch.randn((n_full, n_full, c), generator=gen, dtype=torch.bfloat16) * pair_mask.unsqueeze(-1)
    op_base = torch.randn((c, n_full, n_full), generator=gen, dtype=torch.bfloat16) * pair_mask[None]
    qkv_base = torch.randn((n_full, 2, n_full, c // 2), generator=gen, dtype=torch.bfloat16) * pair_mask[:, None, :, None]

    for arm_name in ("h_a_3d_contact_12A", "h_ab_contact12A_plus_mean_r16"):
        arm = gate76.CAUSAL_ARM_MAP[arm_name]

        # 1) Z pair grid transform: clean vs dirty (1e4 padding + 500.0 protected)
        act_clean = act_base.clone()
        act_dirty = act_base.clone()
        act_dirty[~valid_2d] = 1.0e4
        act_dirty[:n_v, :n_v][prot_v] = 500.0
        act_dirty_orig = act_dirty.clone()

        gate76.transform_pair_grid_inplace(act_clean, pair_mask, bio.valid_idx, arm, prot_v, chunk_rows=8, seed=1)
        gate76.transform_pair_grid_inplace(act_dirty, pair_mask, bio.valid_idx, arm, prot_v, chunk_rows=8, seed=1)

        assert torch.equal(act_dirty[:n_v, :n_v][bulk_v], act_clean[:n_v, :n_v][bulk_v])
        assert torch.equal(act_dirty[:n_v, :n_v][prot_v], act_dirty_orig[:n_v, :n_v][prot_v])
        assert float(act_dirty[~valid_2d].abs().max().item()) == 0.0

        # 2) TriMul operand transform for BOTH axis_k=2 (outgoing) and axis_k=1 (incoming)
        for axis_k in (2, 1):
            op_clean = op_base.clone()
            op_dirty = op_base.clone()
            op_dirty[:, ~valid_2d] = 1.0e4
            op_dirty[:, prot_full] = 500.0
            op_dirty_orig = op_dirty.clone()

            gate76.transform_trimul_operand_inplace(
                op_clean, axis_k=axis_k, mask_2d=pair_mask, prot_2d=prot_full, arm=arm, c_chunk=16, seed=1
            )
            gate76.transform_trimul_operand_inplace(
                op_dirty, axis_k=axis_k, mask_2d=pair_mask, prot_2d=prot_full, arm=arm, c_chunk=16, seed=1
            )

            assert torch.equal(op_dirty[:, bulk_full], op_clean[:, bulk_full])
            assert torch.equal(op_dirty[:, prot_full], op_dirty_orig[:, prot_full])
            assert float(op_dirty[:, ~valid_2d].abs().max().item()) == 0.0

        # 3) TriAttn QKV tensor transform: clean vs dirty (1e4 padding + 500.0 protected)
        qkv_clean = qkv_base.clone()
        qkv_dirty = qkv_base.clone()
        qkv_dirty.permute(0, 2, 1, 3)[~valid_2d] = 1.0e4
        qkv_dirty.permute(0, 2, 1, 3)[prot_full] = 500.0
        qkv_dirty_orig = qkv_dirty.clone()

        out_clean = gate76._transform_single_qkv_tensor(qkv_clean, valid_band=valid_2d, prot_band=prot_full, arm=arm, seed=1)
        out_dirty = gate76._transform_single_qkv_tensor(qkv_dirty, valid_band=valid_2d, prot_band=prot_full, arm=arm, seed=1)

        assert torch.equal(out_dirty.permute(0, 2, 1, 3)[bulk_full], out_clean.permute(0, 2, 1, 3)[bulk_full])
        assert torch.equal(out_dirty.permute(0, 2, 1, 3)[prot_full], qkv_dirty_orig.permute(0, 2, 1, 3)[prot_full])
        assert float(out_dirty.permute(0, 2, 1, 3)[~valid_2d].abs().max().item()) == 0.0


def test_all_protected_exact_parity_af3_and_boltz2() -> None:
    """P1-6: all-protected exact parity across outgoing=True/False, transpose=False/True, AF3 & Boltz-2 conventions."""
    n_v, n_full, c = 12, 16, 32
    gen = torch.Generator(device="cpu").manual_seed(77)
    blk = _make_synthetic_pf_block(c_pair=c, c_single=c, heads=2, seed=5)
    # Use non-zero LayerNorm offsets to verify padded/valid exactness against reference kernels.
    tm_w = TriangleMultiplicationWeights(
        ln_scale=blk.pair.triangle_multiplication_outgoing.ln_scale,
        ln_offset=torch.full((c,), 0.25, dtype=torch.bfloat16),
        w_projection=blk.pair.triangle_multiplication_outgoing.w_projection,
        w_gate=blk.pair.triangle_multiplication_outgoing.w_gate,
        center_scale=blk.pair.triangle_multiplication_outgoing.center_scale,
        center_offset=torch.full((c,), -0.15, dtype=torch.bfloat16),
        w_output=blk.pair.triangle_multiplication_outgoing.w_output,
        w_gating=blk.pair.triangle_multiplication_outgoing.w_gating,
    )
    ta_w = TriangleAttentionWeights(
        norm_scale=blk.pair.triangle_attention_starting.norm_scale,
        norm_offset=torch.full((c,), 0.25, dtype=torch.bfloat16),
        pair_bias=blk.pair.triangle_attention_starting.pair_bias,
        q=blk.pair.triangle_attention_starting.q,
        k=blk.pair.triangle_attention_starting.k,
        v=blk.pair.triangle_attention_starting.v,
        gate=blk.pair.triangle_attention_starting.gate,
        output=blk.pair.triangle_attention_starting.output,
        num_heads=blk.pair.triangle_attention_starting.num_heads,
    )
    act0 = torch.randn((n_full, n_full, c), generator=gen, dtype=torch.bfloat16)
    seq_mask = torch.zeros((n_full,), dtype=torch.bfloat16)
    seq_mask[:n_v] = 1.0
    pair_mask = seq_mask[:, None] * seq_mask[None, :]
    act0.mul_(pair_mask.unsqueeze(-1))
    prot_all = torch.ones((n_full, n_full), dtype=torch.bool)
    policy = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=6, trimul_band_rows=6)

    for conv in (AF3_TRUNK_CONVENTIONS, BOLTZ2_TRUNK_CONVENTIONS):
        for arm_name in ("h_a_3d_contact_12A", "h_ab_contact12A_plus_mean_r16"):
            arm = gate76.CAUSAL_ARM_MAP[arm_name]
            for outgoing in (True, False):
                ref_tm = trunk_gpu.triangle_multiplication(
                    tm_w, act0.clone(), pair_mask, outgoing=outgoing, policy=policy, conventions=conv
                )
                got_tm = gate76.bio_nvfp4_triangle_multiplication(
                    act0.clone(),
                    pair_mask,
                    tm_w,
                    outgoing=outgoing,
                    arm=arm,
                    prot_full=prot_all,
                    band_rows=6,
                    contraction="triton",
                    backend="torch",
                    fast_variance=conv.triangle_multiplication_fast_variance,
                    seed=3,
                    residual=True,
                )
                assert torch.equal(got_tm, ref_tm)

            for transpose in (False, True):
                ref_ta = trunk_gpu.triangle_attention(
                    ta_w, act0.clone(), pair_mask, transpose=transpose, policy=policy, conventions=conv
                )
                got_ta = gate76.bio_nvfp4_triangle_attention(
                    act0.clone(),
                    pair_mask,
                    ta_w,
                    transpose=transpose,
                    arm=arm,
                    prot_full=prot_all,
                    band_rows=6,
                    backend="torch",
                    seed=3,
                    **conv.triangle_attention(),
                )
                assert torch.equal(got_ta, ref_ta)


def test_asymmetric_mask_orientation_trimul_and_triattn() -> None:
    """P1-6: strictly asymmetric mask preserves exact (i, j) cells and quantizes mirror (j, i) in both orientations."""
    n, c = 16, 32
    gen = torch.Generator(device="cpu").manual_seed(19)
    pair_mask = torch.ones((n, n), dtype=torch.bfloat16)
    idx = torch.arange(n)
    # Strictly upper-triangular asymmetric mask (i < j protected, i > j bulk)
    prot_asym = idx[:, None] < idx[None, :]
    arm = gate76.CAUSAL_ARM_MAP["h_a_3d_contact_12A"]

    # TriMul: both outgoing (axis_k=2) and incoming (axis_k=1) must preserve op[:, i, j] iff prot_asym[i, j]
    for axis_k in (2, 1):
        op = torch.randn((c, n, n), generator=gen, dtype=torch.bfloat16)
        op_orig = op.clone()
        gate76.transform_trimul_operand_inplace(op, axis_k=axis_k, mask_2d=pair_mask, prot_2d=prot_asym, arm=arm, seed=2)
        assert torch.equal(op[:, prot_asym], op_orig[:, prot_asym])
        assert float((op[:, ~prot_asym] - op_orig[:, ~prot_asym]).abs().max().item()) > 0.0

    # TriAttn: verify transposed ending-node band slice preserves exact act[i, j] positions for prot_asym[i, j]
    blk = _make_synthetic_pf_block(c_pair=c, c_single=c, heads=2, seed=8)
    ta_w = blk.pair.triangle_attention_ending
    act = torch.randn((n, n, c), generator=gen, dtype=torch.bfloat16)
    out_start = gate76.bio_nvfp4_triangle_attention(
        act.clone(), pair_mask, ta_w, transpose=False, arm=arm, prot_full=prot_asym, band_rows=8, backend="torch",
        **AF3_TRUNK_CONVENTIONS.triangle_attention(),
    )
    out_start_t = gate76.bio_nvfp4_triangle_attention(
        act.clone(), pair_mask, ta_w, transpose=False, arm=arm, prot_full=prot_asym.t(), band_rows=8, backend="torch",
        **AF3_TRUNK_CONVENTIONS.triangle_attention(),
    )
    assert float((out_start - out_start_t).abs().max().item()) > 0.0
    out_end = gate76.bio_nvfp4_triangle_attention(
        act.clone(), pair_mask, ta_w, transpose=True, arm=arm, prot_full=prot_asym, band_rows=8, backend="torch",
        **AF3_TRUNK_CONVENTIONS.triangle_attention(),
    )
    out_end_t = gate76.bio_nvfp4_triangle_attention(
        act.clone(), pair_mask, ta_w, transpose=True, arm=arm, prot_full=prot_asym.t(), band_rows=8, backend="torch",
        **AF3_TRUNK_CONVENTIONS.triangle_attention(),
    )
    assert float((out_end - out_end_t).abs().max().item()) > 0.0


def test_white_noise_peeling_non_degeneracy_p0_1() -> None:
    """P0-1 regression guard: i.i.d. Gaussian [256, 32, 16] at r=32 along K must NOT give fake near-100% reduction."""
    gen = torch.Generator(device="cpu").manual_seed(2026)
    wn = torch.randn((256, 32, 16), generator=gen, dtype=torch.float32)
    peel_k = gate76.measure_peeling_nvfp4_reduction(wn, ranks=(8, 16, 32, 64), col_chunk=32, quant_axis=0)
    assert peel_k["unfolding"] == [256, 512]
    assert peel_k["quant_axis"] == 0
    assert peel_k["quant_dim"] == 256
    assert 0.0 <= peel_k["r32_peeled"]["reduction_pct"] < 50.0
    assert 0.0 <= peel_k["r64_peeled"]["reduction_pct"] < 65.0

    # Ranks >= peel_dim must be skipped (never clamped to full rank giving fake 100%)
    small = torch.randn((16, 16, 16), generator=gen, dtype=torch.float32)
    peel_small = gate76.measure_peeling_nvfp4_reduction(small, ranks=(8, 16, 32), col_chunk=16, quant_axis=0)
    assert peel_small["r8_peeled"]["reduction_pct"] is not None
    assert peel_small["r8_peeled"]["reduction_pct"] < 90.0
    assert peel_small["r16_peeled"]["reduction_pct"] is None
    assert peel_small["r16_peeled"]["skipped_rank_ge_dim"] is True
    assert peel_small["r32_peeled"]["reduction_pct"] is None
    assert peel_small["r32_peeled"]["skipped_rank_ge_dim"] is True


def test_global_compute_nvfp4_torch_vs_triton_stream_parity_p0_2(monkeypatch: pytest.MonkeyPatch) -> None:
    """P0-2 regression guard: global 2D means + a's own global basis match across torch & streaming triton paths."""
    n, c = 20, 32
    gen = torch.Generator(device="cpu").manual_seed(314)
    blk = _make_synthetic_pf_block(c_pair=c, c_single=c, heads=2, seed=13)
    tm_w = blk.pair.triangle_multiplication_outgoing
    ta_w = blk.pair.triangle_attention_starting
    act = torch.randn((n, n, c), generator=gen, dtype=torch.bfloat16)
    pair_mask = torch.ones((n, n), dtype=torch.bfloat16)
    pair_mask[16:, :] = 0.0
    pair_mask[:, 16:] = 0.0
    act.mul_(pair_mask.unsqueeze(-1))
    prot = torch.zeros((n, n), dtype=torch.bool)
    prot[:4, :4] = True

    class _MockTritonStages:
        """Pure-PyTorch drop-in for TriangleMultiplicationStages to exercise the streaming Triton code path on CPU."""

        def __init__(self, w, like, *, contraction, fast_variance, backend):
            self.w = w
            self.fast_variance = fast_variance
            self.glu = torch.stack([w.w_gate, w.w_projection], dim=1)
            self.c = like.shape[-1]

        def new_operand(self, n_tok, device):
            return torch.empty((self.c, n_tok, n_tok), device=device, dtype=torch.bfloat16)

        def operand(self, rows, mask_rows, *, out=None):
            x = layer_norm(rows, self.w.ln_scale, self.w.ln_offset, fast_variance=self.fast_variance)
            p = gated_linear_unit(x, self.glu, "sigmoid").permute(2, 0, 1) * mask_rows[None]
            b = p.reshape(self.c, 2, *rows.shape[:2])[:, 1].contiguous()
            if out is not None:
                out.copy_(b.reshape(self.c, -1))
                return out
            return b

        def operand_a(self, rows, mask_rows):
            x = layer_norm(rows, self.w.ln_scale, self.w.ln_offset, fast_variance=self.fast_variance)
            p = gated_linear_unit(x, self.glu, "sigmoid").permute(2, 0, 1) * mask_rows[None]
            return p.reshape(self.c, 2, *rows.shape[:2])[:, 0].contiguous()

        def bmm(self, lhs, rhs):
            return torch.bmm(lhs, rhs)

        def _epilogue(self, cij, rows, dest, residual):
            x = layer_norm(rows, self.w.ln_scale, self.w.ln_offset, fast_variance=self.fast_variance)
            out = layer_norm(cij.movedim(0, -1), self.w.center_scale, self.w.center_offset, fast_variance=self.fast_variance)
            upd = linear(out, self.w.w_output) * torch.sigmoid(linear(x, self.w.w_gating))
            if residual:
                dest.add_(upd)
            else:
                dest.copy_(upd)
            return dest

    monkeypatch.setattr(gate76, "TriangleMultiplicationStages", _MockTritonStages)
    for arm_name in ("h_b_mean_centered", "h_b_lowrank_r16", "h_ab_contact12A_plus_mean_r16"):
        arm = gate76.CAUSAL_ARM_MAP[arm_name]
        for outgoing in (True, False):
            out_torch = gate76.bio_nvfp4_triangle_multiplication(
                act.clone(),
                pair_mask,
                tm_w,
                outgoing=outgoing,
                arm=arm,
                prot_full=prot if "ab" in arm_name else None,
                band_rows=6,
                contraction="cublas",
                backend="torch",
                fast_variance=True,
                seed=7,
                residual=True,
            )
            out_triton_sim = gate76.bio_nvfp4_triangle_multiplication(
                act.clone(),
                pair_mask,
                tm_w,
                outgoing=outgoing,
                arm=arm,
                prot_full=prot if "ab" in arm_name else None,
                band_rows=6,
                contraction="cublas",
                backend="triton",
                fast_variance=True,
                seed=7,
                residual=True,
            )
            assert torch.allclose(out_torch.float(), out_triton_sim.float(), atol=2e-2, rtol=2e-2)

    # Global streaming TriMul stats match single-shot stats identically (band_rows=6 vs band_rows=n)
    op_a = torch.randn((c, n, n), generator=gen, dtype=torch.float32)
    vb_full = (pair_mask > 0.5) & (~prot)
    st_one = gate76._compute_trimul_global_stats(
        lambda: [(0, n, op_a, vb_full.unsqueeze(0))],
        c_dim=c, n_outer=n, n_k=n, arm=gate76.CAUSAL_ARM_MAP["h_ab_contact12A_plus_mean_r16"],
        c_chunk=8, seed=11, device=torch.device("cpu"),
    )
    st_band = gate76._compute_trimul_global_stats(
        lambda: [(r0, min(r0 + 6, n), op_a[:, r0 : min(r0 + 6, n), :], vb_full[r0 : min(r0 + 6, n)].unsqueeze(0)) for r0 in range(0, n, 6)],
        c_dim=c, n_outer=n, n_k=n, arm=gate76.CAUSAL_ARM_MAP["h_ab_contact12A_plus_mean_r16"],
        c_chunk=8, seed=11, device=torch.device("cpu"),
    )
    assert st_one is not None and st_band is not None and st_one.v_r is not None and st_band.v_r is not None
    assert torch.allclose(st_one.mu_c, st_band.mu_c, atol=1e-6)
    assert torch.allclose(st_one.mu_row, st_band.mu_row, atol=1e-6)
    assert torch.allclose(st_one.mu_col, st_band.mu_col, atol=1e-6)
    assert torch.allclose(st_one.v_r @ st_one.v_r.t(), st_band.v_r @ st_band.v_r.t(), atol=1e-4)

    # TriAttn global 2-pass streaming vs single-band does not overfit per-band mu_col/rank-r
    arm_lr = gate76.CAUSAL_ARM_MAP["h_b_lowrank_r16"]
    for transpose in (False, True):
        ta_full = gate76.bio_nvfp4_triangle_attention(
            act.clone(), pair_mask, ta_w, transpose=transpose, arm=arm_lr, prot_full=None, band_rows=n,
            backend="torch", seed=5, **AF3_TRUNK_CONVENTIONS.triangle_attention(),
        )
        ta_band = gate76.bio_nvfp4_triangle_attention(
            act.clone(), pair_mask, ta_w, transpose=transpose, arm=arm_lr, prot_full=None, band_rows=6,
            backend="torch", seed=5, **AF3_TRUNK_CONVENTIONS.triangle_attention(),
        )
        rel_diff = float((ta_full.float() - ta_band.float()).norm().item()) / max(float(ta_full.float().norm().item()), 1e-12)
        assert rel_diff < 0.05


def test_patch_install_and_restore_even_on_exception() -> None:
    bio = _make_synthetic_bio(n_v=16)
    prot_v, _ = gate76.build_arm_protect_mask("baseline_diag_only", bio, seed=1)
    orig = (
        trunk_gpu.pairformer_stack,
        trunk_gpu._pairformer_iteration,
        trunk_gpu.pair_updates,
        trunk_gpu.triangle_multiplication,
        trunk_gpu.triangle_attention,
    )
    for scope in gate76.VALID_SCOPES:
        counts: dict[str, int] = {}
        with pytest.raises(RuntimeError, match="boom"):
            with gate76.patch_gate76_trunk(
                gate76.CAUSAL_ARM_MAP["h_a_3d_contact_12A"], scope, prot_v=prot_v, bio=bio, counts=counts
            ):
                assert trunk_gpu.pairformer_stack is not orig[0]
                raise RuntimeError("boom")
        assert (
            trunk_gpu.pairformer_stack,
            trunk_gpu._pairformer_iteration,
            trunk_gpu.pair_updates,
            trunk_gpu.triangle_multiplication,
            trunk_gpu.triangle_attention,
        ) == orig


def test_verdict_logic_pass_kill_unresolved_underpowered() -> None:
    def _row(err: float, kl: float = 0.05, j50: float = 0.90) -> dict[str, float]:
        return {"pair_rel_rmse": err, "dgram_kl": kl, "j50_all": j50}

    comp_powered = {"disorder_underpowered": False, "interface_underpowered": False}
    comp_under = {"disorder_underpowered": True, "interface_underpowered": True}

    # Case 1: All hypotheses A, B, C, D and Synergy AB PASS cleanly (>5% below all matched/inverted/diag/pos controls)
    arms_pass = {
        "ctrl_bf16": _row(0.0, kl=0.0, j50=1.0),
        "pos_ctrl_nvfp4_all": _row(0.25, kl=0.20, j50=0.80),
        "baseline_diag_only": _row(0.18, kl=0.14, j50=0.88),
        "h_a_3d_contact_8A": _row(0.13, kl=0.10, j50=0.93),
        "h_a_3d_contact_12A": _row(0.11, kl=0.08, j50=0.95),
        "h_a_ctrl_random_match": _row(0.17, kl=0.13, j50=0.89),
        "h_a_ctrl_inverted_distant": _row(0.19, kl=0.15, j50=0.87),
        "h_b_mean_centered": _row(0.15, kl=0.11, j50=0.92),
        "h_b_lowrank_r16": _row(0.12, kl=0.09, j50=0.94),
        "h_b_lowrank_r32": _row(0.10, kl=0.07, j50=0.96),
        "h_c_structured_core": _row(0.12, kl=0.09, j50=0.94),
        "h_c_ctrl_inverted_disorder": _row(0.16, kl=0.12, j50=0.90),
        "h_c_late_blocks_20pct": _row(0.13, kl=0.10, j50=0.93),
        "h_c_ctrl_early_blocks_20pct": _row(0.21, kl=0.16, j50=0.84),
        "h_ab_contact12A_plus_mean_r16": _row(0.08, kl=0.05, j50=0.98),
        "h_d_relay_hubs_k20": _row(0.115, kl=0.085, j50=0.945),
        "h_d_ctrl_random_k20": _row(0.165, kl=0.125, j50=0.895),
        "h_d_ctrl_inverted_k20": _row(0.185, kl=0.145, j50=0.875),
    }
    vp = gate76.evaluate_gate76_causal_verdict(arms_pass, comp_powered)
    assert vp["hypothesis_a"]["verdict"] == "PASS"
    assert vp["hypothesis_b"]["verdict"] == "PASS"
    assert vp["hypothesis_c"]["verdict"] == "PASS"
    assert vp["hypothesis_d"]["verdict"] == "PASS"
    assert vp["synergy_ab"]["verdict"] == "PASS"
    assert vp["recommended_l3_winner"] == "h_ab_contact12A_plus_mean_r16"

    # Case 2: Hyp A fails against random match -> KILL; Hyp B tiny 1% gain -> UNRESOLVED; Hyp C1 underpowered + C2 KILL; Hyp D loses to random -> KILL
    arms_mixed = dict(arms_pass)
    arms_mixed["h_a_3d_contact_12A"] = _row(0.175, kl=0.14, j50=0.88)
    arms_mixed["h_a_3d_contact_8A"] = _row(0.176, kl=0.14, j50=0.88)
    arms_mixed["h_b_mean_centered"] = _row(0.178, kl=0.139, j50=0.88)
    arms_mixed["h_b_lowrank_r16"] = _row(0.178, kl=0.139, j50=0.88)
    arms_mixed["h_b_lowrank_r32"] = _row(0.177, kl=0.139, j50=0.88)  # only ~1.7% better than diag 0.18
    arms_mixed["h_c_late_blocks_20pct"] = _row(0.22, kl=0.17, j50=0.82)  # worse than early 0.21
    arms_mixed["h_d_relay_hubs_k20"] = _row(0.170, kl=0.130, j50=0.89)  # worse than random 0.165
    vm = gate76.evaluate_gate76_verdicts(arms_mixed, comp_under)
    assert vm["hypothesis_a"]["verdict"] == "KILL"
    assert vm["hypothesis_a"]["interface_subcheck"] == "UNDERPOWERED"
    assert vm["hypothesis_b"]["verdict"] == "UNRESOLVED"
    assert vm["hypothesis_c"]["c1_spatial_core"]["verdict"] == "UNDERPOWERED"
    assert vm["hypothesis_c"]["c2_late_blocks"]["verdict"] == "KILL"
    assert vm["hypothesis_c"]["verdict"] == "UNDERPOWERED"
    assert vm["hypothesis_d"]["verdict"] == "KILL"

    # Case 3: Positive control fails to degrade -> all UNRESOLVED
    arms_weak_pos = dict(arms_pass)
    arms_weak_pos["pos_ctrl_nvfp4_all"] = _row(0.005, kl=0.001, j50=0.999)
    vw = gate76.evaluate_gate76_verdicts(arms_weak_pos, comp_powered)
    assert vw["controls"]["pos_ctrl_degraded"] is False
    assert vw["hypothesis_a"]["verdict"] == "UNRESOLVED"
    assert vw["hypothesis_b"]["verdict"] == "UNRESOLVED"
    assert vw["hypothesis_d"]["verdict"] == "UNRESOLVED"

    # Case 4 (P1-4): KL regression MUST return KILL (never fall through to UNRESOLVED even when RMSE gain > 5%)
    arms_kl_reg = dict(arms_pass)
    arms_kl_reg["h_a_3d_contact_12A"] = _row(0.10, kl=0.30, j50=0.95)
    arms_kl_reg["h_a_3d_contact_8A"] = _row(0.10, kl=0.30, j50=0.95)
    vkl = gate76.evaluate_gate76_verdicts(arms_kl_reg, comp_powered)
    assert vkl["hypothesis_a"]["verdict"] == "KILL"

    # Case 5 (P1-4): NaN/Inf in hb_cands filtered before min(); all non-finite -> KILL
    arms_nan_one = dict(arms_pass)
    arms_nan_one["h_b_mean_centered"] = _row(float("nan"), kl=0.11, j50=0.92)
    vnan1 = gate76.evaluate_gate76_verdicts(arms_nan_one, comp_powered)
    assert vnan1["hypothesis_b"]["candidate"] == "h_b_lowrank_r32"
    assert vnan1["hypothesis_b"]["verdict"] == "PASS"

    arms_nan_all = dict(arms_pass)
    arms_nan_all["h_b_mean_centered"] = _row(float("nan"), kl=0.11, j50=0.92)
    arms_nan_all["h_b_lowrank_r16"] = _row(float("inf"), kl=0.09, j50=0.94)
    arms_nan_all["h_b_lowrank_r32"] = _row(float("nan"), kl=0.07, j50=0.96)
    vnan_all = gate76.evaluate_gate76_verdicts(arms_nan_all, comp_powered)
    assert vnan_all["hypothesis_b"]["verdict"] == "KILL"

    # Case 6 (P1-4): synergy_ab MUST beat/not regress vs BOTH h_a_3d_contact_12A AND h_b_lowrank_r16 individually
    arms_syn_reg_b = dict(arms_pass)
    arms_syn_reg_b["h_b_lowrank_r16"] = _row(0.07, kl=0.04, j50=0.985)
    arms_syn_reg_b["h_ab_contact12A_plus_mean_r16"] = _row(0.09, kl=0.05, j50=0.97)  # beats diag/rand/inv/h_a, loses to h_b_r16
    vsyn_b = gate76.evaluate_gate76_verdicts(arms_syn_reg_b, comp_powered)
    assert vsyn_b["synergy_ab"]["verdict"] == "KILL"

    arms_syn_reg_a = dict(arms_pass)
    arms_syn_reg_a["h_a_3d_contact_12A"] = _row(0.07, kl=0.04, j50=0.985)
    arms_syn_reg_a["h_ab_contact12A_plus_mean_r16"] = _row(0.09, kl=0.05, j50=0.97)  # loses to h_a_12A
    vsyn_a = gate76.evaluate_gate76_verdicts(arms_syn_reg_a, comp_powered)
    assert vsyn_a["synergy_ab"]["verdict"] == "KILL"


def test_stage2b_l3_verdict_negative_contrast_and_fallback_refusal_p0_3_p2_9(tmp_path: Path) -> None:
    """P0-3 & P2-9: winner=PASS, pos_ctrl=FAIL, winner_random=FAIL -> GO; fallback winner_source refused unless flag."""
    def _l3_row(
        arm: str,
        *,
        tm: float,
        lddt: float,
        clashes: int = 5,
        bonds: int = 1,
        angles: int = 2,
        is_pos: bool = False,
        counts: dict[str, int] | None = None,
    ) -> dict[str, object]:
        return {
            "model": "af3",
            "case": "2k_30gd",
            "arm": arm,
            "status": "fit",
            "coords_finite": True,
            "geometry_status": "ok",
            "tm_score": tm,
            "lddt": lddt,
            "clashes_top": clashes,
            "bond_outliers_top": bonds,
            "angle_outliers_top": angles,
            "dockq_status": "not_requested",
            "is_positive_control": is_pos,
            "gate76_call_counts": counts or {"z_quant_calls": 528},
        }

    # winner passes, pos_ctrl fails, winner_random (h_a_ctrl_random_match) FAILS -> MUST be GO!
    rows_go = [
        _l3_row("control_bf16", tm=0.920, lddt=0.890, clashes=4, bonds=1, angles=2),
        _l3_row("pos_ctrl_nvfp4_all", tm=0.620, lddt=0.580, clashes=80, bonds=20, angles=40, is_pos=True),
        _l3_row("h_ab_contact12A_plus_mean_r16", tm=0.916, lddt=0.886, clashes=5, bonds=1, angles=3),
        _l3_row("h_a_ctrl_random_match", tm=0.810, lddt=0.770, clashes=35, bonds=10, angles=20),
    ]
    v_go = gate76.evaluate_gate76_l3_verdict(rows_go)
    assert v_go["gate"] == "gate76_l3"
    assert v_go["go"] is True
    assert v_go["verdict"] == "GO"
    arms_v = v_go["cells"]["af3/2k_30gd"]["arms"]
    assert arms_v["h_ab_contact12A_plus_mean_r16"]["role"] == "candidate"
    assert arms_v["h_ab_contact12A_plus_mean_r16"]["pass"] is True
    assert arms_v["h_ab_contact12A_plus_mean_r16"]["gate76_call_counts"] == {"z_quant_calls": 528}
    assert arms_v["pos_ctrl_nvfp4_all"]["role"] == "positive_failure_control"
    assert arms_v["pos_ctrl_nvfp4_all"]["guard_triggered"] is True
    assert arms_v["h_a_ctrl_random_match"]["role"] == "negative_contrast"
    assert arms_v["h_a_ctrl_random_match"]["passes_l3_bar"] is False
    assert arms_v["h_a_ctrl_random_match"]["underperforms_candidate"] is True

    # Literal winner_random / *_inverted* controls also treated as negative_contrast -> GO
    rows_lit = [
        _l3_row("control_bf16", tm=0.920, lddt=0.890),
        _l3_row("pos_ctrl_nvfp4_all", tm=0.600, lddt=0.550, clashes=90, is_pos=True),
        _l3_row("h_d_relay_hubs_k20", tm=0.915, lddt=0.885),
        _l3_row("winner_random", tm=0.790, lddt=0.740, clashes=40),
        _l3_row("h_d_ctrl_inverted_k20", tm=0.760, lddt=0.720, clashes=50),
    ]
    v_lit = gate76.evaluate_gate76_l3_verdict(rows_lit)
    assert v_lit["go"] is True
    assert v_lit["verdict"] == "GO"

    # If winner fails -> NO-GO
    rows_fail_win = list(rows_go)
    rows_fail_win[2] = _l3_row("h_ab_contact12A_plus_mean_r16", tm=0.820, lddt=0.780)
    assert gate76.evaluate_gate76_l3_verdict(rows_fail_win)["go"] is False

    # If positive control fails to trigger -> NO-GO
    rows_bad_pos = list(rows_go)
    rows_bad_pos[1] = _l3_row("pos_ctrl_nvfp4_all", tm=0.920, lddt=0.890, clashes=4, is_pos=True)
    assert gate76.evaluate_gate76_l3_verdict(rows_bad_pos)["go"] is False

    # P2-9: _resolve_l3_arms refuses fallback winner unless allow_fallback=True
    s_path = tmp_path / "gate76_summary.json"
    s_path.write_text(
        json.dumps(
            {
                "verdicts": {
                    "af3/2k_30gd": {
                        "z_storage": {
                            "recommended_l3_winner": "h_a_3d_contact_12A",
                            "recommended_l3_winner_random": "h_a_ctrl_random_match",
                            "winner_source": "lowest_rmse_fallback_no_pass",
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="allow-fallback-l3"):
        gate76._resolve_l3_arms(
            ("ctrl_bf16", "pos_ctrl_nvfp4_all", "winner", "winner_random"),
            s_path,
            "af3",
            "2k_30gd",
            "z_storage",
            allow_fallback=False,
        )
    allowed = gate76._resolve_l3_arms(
        ("ctrl_bf16", "pos_ctrl_nvfp4_all", "winner", "winner_random"),
        s_path,
        "af3",
        "2k_30gd",
        "z_storage",
        allow_fallback=True,
    )
    assert ("h_a_3d_contact_12A", "h_a_3d_contact_12A") in allowed


def test_biochemical_indicators_and_hypothesis_d_relay_hubs_cpu() -> None:
    """Test pure biochemical indicators (clash <5A, bin-63, entropy, MSA, asymmetry, deg(k) hubs) & Hypothesis D."""
    bio = _make_synthetic_bio(n_v=24, disorder_count=4, add_interface=True, add_ligand=True, seed=21)
    n_v, n_full, c = bio.n_valid, bio.n_full, 32

    # MSA conservation extraction: AF3 gap_idx=21, Boltz-2 gap_idx=1, and absent -> msa_profile_available=False
    prof_af3 = torch.zeros((n_full, 31), dtype=torch.float32)
    prof_af3[:12, 0] = 0.95
    prof_af3[:12, 21] = 0.05  # conserved, low gap
    prof_af3[12:n_v, :20] = 0.025
    prof_af3[12:n_v, 21] = 0.50  # variable, high gap
    ent_a, gap_a, avail_a = gate76.extract_msa_conservation("af3", {"profile": prof_af3}, bio.valid_idx)
    assert avail_a is True and ent_a is not None and gap_a is not None
    assert float(ent_a[:12].mean().item()) < float(ent_a[12:].mean().item())
    assert math.isclose(float(gap_a[0].item()), 0.05, abs_tol=1e-5)
    assert math.isclose(float(gap_a[12].item()), 0.50, abs_tol=1e-5)

    prof_b2 = torch.zeros((1, n_full, 33), dtype=torch.float32)
    prof_b2[0, :n_v, 1] = 0.30
    prof_b2[0, :n_v, 2] = 0.70
    ent_b, gap_b, avail_b = gate76.extract_msa_conservation("boltz2", {"msa_profile": prof_b2}, bio.valid_idx)
    assert avail_b is True and ent_b is not None and gap_b is not None
    assert math.isclose(float(gap_b[0].item()), 0.30, abs_tol=1e-5)

    ent_none, gap_none, avail_none = gate76.extract_msa_conservation("af3", {}, bio.valid_idx)
    assert avail_none is False and ent_none is None and gap_none is None

    # Attach MSA conservation to BioLabels and probe Stage 1 biochemical indicators
    bio_msa = gate76.build_bio_labels_from_tensors(
        model="af3",
        n_full=n_full,
        valid_idx=bio.valid_idx,
        asym_v=bio.asym_v,
        d3d=bio.d3d,
        plddt_v=bio.plddt_v,
        is_ligand=bio.is_ligand,
        is_nucleic=bio.is_nucleic,
        distance_source="synthetic_bio",
        plddt_source="synthetic_bio",
        msa_entropy_v=ent_a,
        msa_gap_frac_v=gap_a,
        msa_profile_available=True,
    )
    gen = torch.Generator(device="cpu").manual_seed(55)
    pair_in = torch.randn((n_full, n_full, c), generator=gen, dtype=torch.bfloat16)
    seq_mask = torch.zeros((n_full,), dtype=torch.bfloat16)
    seq_mask[:n_v] = 1.0
    pair_mask = seq_mask[:, None] * seq_mask[None, :]
    pair_in.mul_(pair_mask.unsqueeze(-1))
    blk = _make_synthetic_pf_block(c_pair=c, c_single=c, heads=2, seed=3)

    dgram_ent = torch.rand((n_v, n_v), generator=gen, dtype=torch.float32) * 3.0
    dgram_ovf63 = bio_msa.d3d > 21.6875

    rec, _ = gate76.probe_block_anatomy(
        pair_in, pair_mask, blk, bio_msa, conventions=AF3_TRUNK_CONVENTIONS,
        chunk_rows=8, trimul_rows=8, triattn_rows=6,
        dgram_entropy_v=dgram_ent, dgram_overflow63_v=dgram_ovf63,
    )
    bi = rec["biochemical_indicators"]
    assert bi["clash_and_overflow_z_nvfp4"]["lt5A"]["count"] > 0
    assert bi["clash_and_overflow_z_nvfp4"]["range_5_12A"]["count"] > 0
    assert bi["clash_and_overflow_z_nvfp4"]["overflow_bin63"] is not None
    assert bi["distogram_entropy_vs_z_nvfp4_err"]["pearson"] is not None
    assert bi["distogram_entropy_vs_z_nvfp4_err"]["spearman"] is not None
    assert bi["msa_conservation"]["msa_profile_available"] is True
    assert bi["msa_conservation"]["entropy_vs_z_nvfp4_row_err"]["spearman"] is not None
    assert bi["z_asymmetry"]["frobenius_asym_ratio"] > 0.5
    assert 0.0 <= bi["relay_contact_hubs_k20"]["trimul_a_hub20_err_energy_share"] <= 1.0
    assert 0.0 <= bi["relay_contact_hubs_k20"]["trimul_b_hub20_err_energy_share"] <= 1.0
    # Verify symmetric Z has exact 0.0 Frobenius asymmetry ratio
    pair_sym = 0.5 * (pair_in + pair_in.transpose(0, 1))
    rec_sym, _ = gate76.probe_block_anatomy(
        pair_sym, pair_mask, blk, bio, conventions=AF3_TRUNK_CONVENTIONS, chunk_rows=8, trimul_rows=8, triattn_rows=6
    )
    assert rec_sym["biochemical_indicators"]["z_asymmetry"]["frobenius_asym_ratio"] == 0.0
    assert rec_sym["biochemical_indicators"]["msa_conservation"]["msa_profile_available"] is False

    # Hypothesis D: hub_k20 / random_k20 / inv_k20 masks & runtime protection along k-axis
    p_hub_z, p_hub_k, s_hub = gate76.build_arm_protect_masks("h_d_relay_hubs_k20", bio_msa, seed=1)
    p_rnd_z, p_rnd_k, s_rnd = gate76.build_arm_protect_masks("h_d_ctrl_random_k20", bio_msa, seed=1)
    p_inv_z, p_inv_k, s_inv = gate76.build_arm_protect_masks("h_d_ctrl_inverted_k20", bio_msa, seed=1)
    assert p_hub_z is not None and p_hub_k is not None and s_hub is None
    assert p_rnd_z is not None and p_rnd_k is not None and s_rnd is not None
    assert p_inv_z is not None and p_inv_k is not None and s_inv is None
    # Exact 20% k-hub count match across hub/random/inverted, and top-20% disjoint from bottom-20%
    k20_expected = int(round(0.20 * n_v))
    assert int(p_hub_k.sum().item()) == int(p_rnd_k.sum().item()) == int(p_inv_k.sum().item()) == k20_expected
    assert int((p_hub_k & p_inv_k).sum().item()) == 0
    # Highest-degree residue must be in top-20% hub mask
    top_deg_tok = int(torch.argmax(bio_msa.contact_deg_v).item())
    assert bool(p_hub_k[top_deg_tok].item()) is True
    # z_storage protects rows/cols of top-10% hubs (~19% area)
    assert 0.10 < float(p_hub_z.float().mean().item()) < 0.35

    # Verify TriMul contraction-axis k protection (outgoing: col k; incoming: row k) and patched stack replay
    pk_full = gate76.expand_token_mask_to_full(p_hub_k, bio_msa, torch.device("cpu"))
    assert pk_full is not None
    prot_out = gate76._trimul_effective_prot(pair_mask, None, pk_full, outgoing=True)
    prot_in = gate76._trimul_effective_prot(pair_mask, None, pk_full, outgoing=False)
    assert prot_out is not None and prot_in is not None
    # Outgoing protects entire valid column k_hub; incoming protects entire valid row k_hub
    assert bool(prot_out[:n_v, top_deg_tok].all().item())
    assert bool(prot_in[top_deg_tok, :n_v].all().item())

    single_in = torch.randn((n_full, c), generator=gen, dtype=torch.bfloat16)
    blocks = [blk]
    policy = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=8, trimul_band_rows=8)
    for scope in ("z_storage", "compute_nvfp4", "joint"):
        cnt_hd: dict[str, int] = {}
        with gate76.patch_gate76_trunk(
            gate76.CAUSAL_ARM_MAP["h_d_relay_hubs_k20"],
            scope,
            prot_v=p_hub_z,
            prot_k_v=p_hub_k,
            bio=bio_msa,
            counts=cnt_hd,
            chunk_rows=8,
            min_blocks=1,
        ):
            out_p, out_s = trunk_gpu.pairformer_stack(
                blocks, pair_in.clone(), single_in.clone(), pair_mask, seq_mask, policy=policy, conventions=AF3_TRUNK_CONVENTIONS
            )
        assert bool(torch.isfinite(out_p).all().item())
        assert bool(torch.isfinite(out_s).all().item())
        if scope in ("z_storage", "joint"):
            assert cnt_hd.get("z_quant_calls") == 1
        if scope in ("compute_nvfp4", "joint"):
            assert cnt_hd.get("trimul_quant_calls") == 2
            assert cnt_hd.get("triattn_quant_calls") == 2


def test_dry_cli_exit_zero_and_writes_summary(tmp_path: Path) -> None:
    out_dir = tmp_path / "gate76_dry"
    rc = gate76.main(["--dry", "--out", str(out_dir)])
    assert rc == 0
    summary_file = out_dir / "dry_summary.json"
    assert summary_file.is_file()
    doc = json.loads(summary_file.read_text(encoding="utf-8"))
    assert doc["gate"] == "gate76"
    assert doc["mode"] == "dry"
    assert doc["passed"] is True
    assert all(doc["patch_checks"].values())
    assert doc["mask_counts_match"] is True
    assert math.isclose(doc["bucket_area_sum"], 1.0, abs_tol=1e-4)


def test_probe_block_anatomy_and_patched_stack_replay_cpu(tmp_path: Path) -> None:
    bio = _make_synthetic_bio(n_v=24, disorder_count=4, add_interface=True, add_ligand=True, seed=11)
    # Test BioLabels save/load round-trip
    bio_path = tmp_path / "bio.pt"
    bio.save(bio_path)
    bio_loaded = gate76.BioLabels.load(bio_path)
    assert bio_loaded.n_valid == bio.n_valid
    assert torch.allclose(bio_loaded.d3d, bio.d3d)
    assert torch.allclose(bio_loaded.plddt_v, bio.plddt_v)

    n_full, c = bio.n_full, 32
    gen = torch.Generator(device="cpu").manual_seed(99)
    pair_in = torch.randn((n_full, n_full, c), generator=gen, dtype=torch.bfloat16)
    single_in = torch.randn((n_full, c), generator=gen, dtype=torch.bfloat16)
    seq_mask = torch.zeros((n_full,), dtype=torch.bfloat16)
    seq_mask[: bio.n_valid] = 1.0
    pair_mask = seq_mask[:, None] * seq_mask[None, :]
    pair_in.mul_(pair_mask.unsqueeze(-1))

    blocks = [_make_synthetic_pf_block(c_pair=c, c_single=c, heads=2, seed=i) for i in range(5)]
    policy = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=8, trimul_band_rows=8)

    # Module A/B/C single-block probe
    rec, tiles = gate76.probe_block_anatomy(
        pair_in, pair_mask, blocks[0], bio, conventions=AF3_TRUNK_CONVENTIONS, chunk_rows=8, trimul_rows=8, triattn_rows=6
    )
    mass_sum = sum(rec["module_a_3d_buckets"][k]["triattn"]["attn_mass_share"] for k in gate76.BUCKET_NAMES)
    assert math.isclose(mass_sum, 1.0, abs_tol=1e-3)
    assert "ligand_pocket_8A" in rec["module_a_3d_buckets"]
    assert tiles.numel() > 0

    # Reference stack replay vs ctrl_bf16 vs pos_ctrl_nvfp4_all vs late_20pct across z_storage & compute_nvfp4
    ref_p, ref_s = trunk_gpu.pairformer_stack(
        blocks, pair_in, single_in, pair_mask, seq_mask, policy=policy, conventions=AF3_TRUNK_CONVENTIONS
    )
    for scope in ("z_storage", "compute_nvfp4", "joint"):
        cnt_ctrl: dict[str, int] = {}
        with gate76.patch_gate76_trunk(
            gate76.CAUSAL_ARM_MAP["ctrl_bf16"], scope, prot_v=None, bio=bio, counts=cnt_ctrl, chunk_rows=8, min_blocks=1
        ):
            p_ctrl, _ = trunk_gpu.pairformer_stack(
                blocks, pair_in, single_in, pair_mask, seq_mask, policy=policy, conventions=AF3_TRUNK_CONVENTIONS
            )
        assert float((p_ctrl - ref_p).abs().max().item()) == 0.0

        cnt_pos: dict[str, int] = {}
        with gate76.patch_gate76_trunk(
            gate76.CAUSAL_ARM_MAP["pos_ctrl_nvfp4_all"], scope, prot_v=None, bio=bio, counts=cnt_pos, chunk_rows=8, min_blocks=1
        ):
            p_pos, _ = trunk_gpu.pairformer_stack(
                blocks, pair_in, single_in, pair_mask, seq_mask, policy=policy, conventions=AF3_TRUNK_CONVENTIONS
            )
        assert float((p_pos - ref_p).abs().max().item()) > 0.0
        if scope in ("z_storage", "joint"):
            assert cnt_pos.get("z_quant_calls", 0) == 5
        if scope in ("compute_nvfp4", "joint"):
            assert cnt_pos.get("trimul_quant_calls", 0) == 10
            assert cnt_pos.get("triattn_quant_calls", 0) == 10

    # Block schedule check: late_20pct on 5 blocks -> 4 quantized blocks + 1 exact block
    cnt_late: dict[str, int] = {}
    with gate76.patch_gate76_trunk(
        gate76.CAUSAL_ARM_MAP["h_c_late_blocks_20pct"], "z_storage", prot_v=None, bio=bio, counts=cnt_late, chunk_rows=8, min_blocks=1
    ):
        trunk_gpu.pairformer_stack(
            blocks, pair_in, single_in, pair_mask, seq_mask, policy=policy, conventions=AF3_TRUNK_CONVENTIONS
        )
    assert cnt_late.get("z_quant_calls") == 4

    # Report rendering has zero em dashes
    md = gate76.render_gate76_report(
        {
            "commit": "abc1234",
            "hostname": "local",
            "gpu_name": "cpu",
            "stage": "all",
            "models": ["af3"],
            "seed": 1,
            "anatomy": {
                "af3/synth": {
                    "composition": bio.composition,
                    "sampled_block_anatomy": {"0": rec},
                    "cross_recycle_stability": {
                        "r0_vs_final_triattn_top20_tile64_jaccard": 0.75,
                        "r0_vs_final_dgram_top20_contact_jaccard": 0.80,
                        "r0_vs_final_dgram_j50_all": 0.85,
                        "r0_vs_final_dgram_j50_inter": 0.70,
                    },
                }
            },
        }
    )
    assert "\u2014" not in md
    assert "# Gate 76:" in md
