"""Unit and exactness tests for Gate 105: Unified Quotient-Block Partial Symmetry Runtime."""

from __future__ import annotations

import ast
import dataclasses
import json
import math
import subprocess
from pathlib import Path

import pytest
import torch

from benchmarks.accuracy import gate102_symmetry_factored_l3_gate as gate102
from benchmarks.accuracy import gate105_quotient_partial_sym as gate105
from benchmarks.kernels import _gate105_quotient_l_orb_cute as cute_quotient
from benchmarks.kernels import gate104_offset_l_orb_trial as trial1a
from src.kernels import constants
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS
from src.models.boltz2 import trunk as boltz2_trunk
from src.models.boltz2.compact import compact_boltz2_feats
from src.runtime.policy import FastPolicy
from src.stacks import gpu as trunk_gpu

REPO_ROOT = Path(__file__).resolve().parents[2]
CUTE_KERNEL_FILE = REPO_ROOT / "benchmarks" / "kernels" / "_gate105_quotient_l_orb_cute.py"
JOB_SCRIPT = REPO_ROOT / "benchmarks" / "cluster" / "gate105_quotient_gate_a_job.sh"


# ------------------------------------------------------------------ Helpers


def _make_batch_from_specs(
    entity_specs: list[tuple[int, int, int]],
    *,
    model_name: str = "af3",
    pad_extra: int = 0,
) -> dict[str, torch.Tensor]:
    """Build synthetic AF3 or Boltz-2 metadata batch from ``[(entity_id, num_copies, length), ...]``."""
    asym_list: list[int] = []
    ent_list: list[int] = []
    sym_list: list[int] = []
    cid = 0
    for eid, count, length in entity_specs:
        for copy_i in range(count):
            asym_list.extend([cid] * length)
            ent_list.extend([eid] * length)
            sym_list.extend([copy_i + 1] * length)
            cid += 1
    n_val = len(asym_list)
    n_pad = n_val + int(pad_extra)
    asym = torch.zeros((n_pad,), dtype=torch.long)
    ent = torch.zeros((n_pad,), dtype=torch.long)
    sym = torch.zeros((n_pad,), dtype=torch.long)
    asym[:n_val] = torch.tensor(asym_list, dtype=torch.long)
    ent[:n_val] = torch.tensor(ent_list, dtype=torch.long)
    sym[:n_val] = torch.tensor(sym_list, dtype=torch.long)
    mask = torch.zeros((n_pad,), dtype=torch.float32)
    mask[:n_val] = 1.0
    if model_name == "af3":
        return {"seq_mask": mask, "asym_id": asym, "entity_id": ent, "sym_id": sym}
    return {
        "token_pad_mask": mask[None],
        "asym_id": asym[None],
        "entity_id": ent[None],
        "sym_id": sym[None],
    }


def _make_symmetric_case2a_inputs(
    m: int,
    l_a: int,
    l_b: int,
    c_p: int,
    c_s: int,
    *,
    pad_extra: int = 2,
    interleaved: bool = False,
    seed: int = 105,
):
    torch.manual_seed(seed)
    layout, seq_mask, pair_mask = gate105._make_synthetic_layout_and_masks(
        m, l_a, l_b, pad_extra=pad_extra, device="cpu", interleaved=interleaved,
    )
    z_aa = torch.randn((m, l_a, l_a, c_p), dtype=torch.float32) * 0.25
    z_ab = torch.randn((1, l_a, l_b, c_p), dtype=torch.float32) * 0.25 if l_b > 0 else None
    z_ba = torch.randn((1, l_b, l_a, c_p), dtype=torch.float32) * 0.25 if l_b > 0 else None
    z_bb = torch.randn((l_b, l_b, c_p), dtype=torch.float32) * 0.25 if l_b > 0 else None
    s_a = torch.randn((l_a, c_s), dtype=torch.float32) * 0.25
    s_b = torch.randn((l_b, c_s), dtype=torch.float32) * 0.25 if l_b > 0 else None
    st = gate105.QuotientPairState(z_aa, z_ab, z_ba, z_bb, layout)
    ss = gate105.QuotientSingleState(s_a, s_b, layout)
    # Non-zero sentinel in padding region to verify padding preservation.
    z_dense = torch.full((layout.n_pad, layout.n_pad, c_p), 0.125, dtype=torch.float32)
    s_dense = torch.full((layout.n_pad, c_s), 0.125, dtype=torch.float32)
    gate105.expand_quotient_to_dense(st, z_dense)
    gate105.expand_quotient_to_single(ss, s_dense)
    return layout, seq_mask, pair_mask, z_dense, s_dense


# ------------------------------------------------------------------ 1. Cost Model, Layout Selector & Entry Guard


def test_quotient_cost_model_matches_spec_table1() -> None:
    """Verify exact Pair VRAM, TriMul, TriAttn, and SingleAttn reduction formulas against Spec Table 1."""
    s1 = gate105.estimate_quotient_savings(2, 1024, 64)
    assert s1["vram_cut"] == pytest.approx(2.00, abs=0.01)
    assert s1["trimul_cut"] == pytest.approx(3.99, abs=0.01)
    assert s1["triattn_cut"] == pytest.approx(2.03, abs=0.01)
    assert s1["single_attn_cut"] == pytest.approx(3.77, abs=0.01)

    s2 = gate105.estimate_quotient_savings(4, 1024, 64)
    assert s2["vram_cut"] == pytest.approx(4.00, abs=0.01)
    assert s2["trimul_cut"] == pytest.approx(10.81, abs=0.01)
    assert s2["triattn_cut"] == pytest.approx(4.05, abs=0.01)
    assert s2["single_attn_cut"] == pytest.approx(14.62, abs=0.01)

    s3 = gate105.estimate_quotient_savings(4, 512, 1365)
    assert s3["vram_cut"] == pytest.approx(2.70, abs=0.01)
    assert s3["trimul_cut"] == pytest.approx(5.46, abs=0.01)
    assert s3["triattn_cut"] == pytest.approx(3.69, abs=0.01)
    assert s3["single_attn_cut"] == pytest.approx(3.31, abs=0.01)

    s4 = gate105.estimate_quotient_savings(12, 688, 64)
    assert s4["vram_cut"] == pytest.approx(11.99, abs=0.01)
    assert s4["trimul_cut"] == pytest.approx(79.28, abs=0.01)
    assert s4["triattn_cut"] == pytest.approx(12.08, abs=0.01)
    assert s4["single_attn_cut"] == pytest.approx(122.41, abs=0.01)

    # Degenerate boundaries: M=1 reduces to 1.0x; L_B=0 reduces to M-fold VRAM cut.
    s_m1 = gate105.estimate_quotient_savings(1, 0, 1024)
    assert s_m1["vram_cut"] == 1.0 and s_m1["pairformer_flop_cut"] == 1.0
    s_pure = gate105.estimate_quotient_savings(6, 500, 0)
    assert s_pure["vram_cut"] == pytest.approx(6.0, rel=1e-9)
    assert s_pure["triattn_cut"] == pytest.approx(6.0, rel=1e-9)


def test_quotient_layout_selector_regimes_1_2a_2b_and_3() -> None:
    """Verify unified QuotientBlockLayout across Regime 1 (A_m), 2a (A_m+B_1), 2b (dense_m1), and 3 (M=1)."""
    # Regime 1: pure A_m (L_B == 0)
    b_r1 = _make_batch_from_specs([(0, 6, 40), (1, 6, 20)], pad_extra=4)
    lay_r1, rep_r1 = gate105.inspect_quotient_layout(b_r1, model_name="af3")
    assert lay_r1.regime == "pure_am" and lay_r1.sub_regime == "pure_am"
    assert lay_r1.m == 6 and lay_r1.l_a == 60 and lay_r1.l_b == 0
    assert lay_r1.install_hooks is True and lay_r1.core_idx is None
    assert lay_r1.estimated_vram_cut == pytest.approx(6.0, rel=1e-6)
    assert rep_r1["detected_case2b"] is False

    # Regime 2a: partial A_m + B_1 with copy-invariant unpaired MSA and templates
    b_r2a = _make_batch_from_specs([(0, 4, 64), (1, 1, 20)], pad_extra=4)
    n_pad = int(b_r2a["seq_mask"].shape[0])
    # Unpaired MSA: row 0 active identically on A_0..A_3 (B masked); row 1 active on B only (A masked).
    msa = torch.zeros((2, n_pad), dtype=torch.long)
    msa_mask = torch.zeros((2, n_pad), dtype=torch.float32)
    for u in range(4):
        msa[0, u * 64 : (u + 1) * 64] = torch.arange(1, 65)
        msa_mask[0, u * 64 : (u + 1) * 64] = 1.0
    msa[1, 256:276] = torch.arange(1, 21)
    msa_mask[1, 256:276] = 1.0
    b_r2a["msa"] = msa
    b_r2a["msa_mask"] = msa_mask
    lay_r2a, rep_r2a = gate105.inspect_quotient_layout(b_r2a, model_name="af3")
    assert lay_r2a.regime == "partial_am_b1" and lay_r2a.sub_regime == "case2a"
    assert lay_r2a.m == 4 and lay_r2a.l_a == 64 and lay_r2a.l_b == 20
    assert lay_r2a.install_hooks is True and lay_r2a.core_idx is not None
    assert rep_r2a["msa_copy_invariant"] is True and rep_r2a["detected_case2b"] is False

    # Optimal divisor selector on mixed stoichiometry A_4 + B_2 + C_1:
    # When B is large (L_b = 200) and A is small (L_a = 40), d=2 pulls B_2 into shell A (L_A=280, L_B=20)
    # beating d=4 (L_A=40, L_B=420)! When A is huge (L_a = 200) and B is tiny (L_b = 10), d=4 wins!
    b_mix_d2 = _make_batch_from_specs([(0, 4, 40), (1, 2, 200), (2, 1, 20)])
    lay_d2, _ = gate105.inspect_quotient_layout(b_mix_d2, model_name="af3")
    assert lay_d2.regime == "partial_am_b1" and lay_d2.m == 2 and lay_d2.l_a == 280 and lay_d2.l_b == 20

    b_mix_d4 = _make_batch_from_specs([(0, 4, 200), (1, 2, 10), (2, 1, 10)])
    lay_d4, _ = gate105.inspect_quotient_layout(b_mix_d4, model_name="af3")
    assert lay_d4.regime == "partial_am_b1" and lay_d4.m == 4 and lay_d4.l_a == 200 and lay_d4.l_b == 30

    # Below cost thresholds (tiny A_2, huge B_1 -> flop_cut < 1.25 and vram_cut < 1.15) -> dense_m1
    b_low = _make_batch_from_specs([(0, 2, 50), (1, 1, 900)])
    lay_low, _ = gate105.inspect_quotient_layout(b_low, model_name="af3")
    assert lay_low.regime == "dense_m1" and lay_low.install_hooks is False
    assert lay_low.fallback_reason == "below_cost_threshold" and lay_low.unit_idx is None

    # Regime 2b #1: Asymmetric covalent bond tying B_1 to copy 0 only -> strict dense_m1 fallback
    b_bond_2b = _make_batch_from_specs([(0, 4, 32), (1, 1, 12)], model_name="boltz2")
    b_bond_2b["token_bond_edges"] = torch.tensor([[[5, 128], [128, 5]]], dtype=torch.long)  # A_0[5] <-> B[0] only!
    lay_b2b, rep_b2b = gate105.inspect_quotient_layout(b_bond_2b, model_name="boltz2")
    assert lay_b2b.regime == "dense_m1" and lay_b2b.m == 1 and lay_b2b.l_a == 0 and lay_b2b.l_b == 140
    assert lay_b2b.install_hooks is False and lay_b2b.detected_case2b is True
    assert lay_b2b.unit_idx is None and lay_b2b.lut_aa is None and lay_b2b.tok_region is None
    assert rep_b2b["bonds_copy_invariant"] is False and "asymmetric_bonds" in str(lay_b2b.fallback_reason)

    # Regime 2b #2: Asymmetric species-paired MSA linking B_1 exclusively to copy 0 -> strict dense_m1 fallback
    b_msa_2b = _make_batch_from_specs([(0, 4, 32), (1, 1, 12)], model_name="af3")
    n_p = int(b_msa_2b["seq_mask"].shape[0])
    msa2 = torch.zeros((2, n_p), dtype=torch.long)
    mask2 = torch.zeros((2, n_p), dtype=torch.float32)
    msa2[0, 0:32] = 7
    mask2[0, 0:32] = 1.0  # A_0 paired with B, while A_1..A_3 are masked out!
    msa2[0, 128:140] = 3
    mask2[0, 128:140] = 1.0
    b_msa_2b["msa"] = msa2
    b_msa_2b["msa_mask"] = mask2
    lay_m2b, rep_m2b = gate105.inspect_quotient_layout(b_msa_2b, model_name="af3")
    assert lay_m2b.regime == "dense_m1" and lay_m2b.install_hooks is False and lay_m2b.detected_case2b is True
    assert rep_m2b["msa_copy_invariant"] is False and "asymmetric_msa" in str(lay_m2b.fallback_reason)

    # Regime 2b #3: Asymmetric template on copy 0 vs copy 1 -> strict dense_m1 fallback
    b_tmpl_2b = _make_batch_from_specs([(0, 4, 32), (1, 1, 12)], model_name="af3")
    tmask = torch.ones((1, n_p, 3), dtype=torch.bool)
    tpos = torch.zeros((1, n_p, 3, 3), dtype=torch.float32)
    tpos[0, 0:32] = 5.0  # copy 0 has different template coordinates from copies 1..3
    b_tmpl_2b["template_atom_mask"] = tmask
    b_tmpl_2b["template_aatype"] = torch.zeros((1, n_p), dtype=torch.long)
    b_tmpl_2b["template_atom_positions"] = tpos
    lay_t2b, rep_t2b = gate105.inspect_quotient_layout(b_tmpl_2b, model_name="af3")
    assert lay_t2b.regime == "dense_m1" and lay_t2b.install_hooks is False and lay_t2b.detected_case2b is True
    assert rep_t2b["templates_copy_invariant"] is False and "asymmetric_templates" in str(lay_t2b.fallback_reason)

    # Regime 3: M = 1 monomer and M = 1 heteromer -> zero hooks, zero auxiliary tensors
    for specs in ([(0, 1, 120)], [(0, 1, 80), (1, 1, 50), (2, 1, 30)]):
        b_m1 = _make_batch_from_specs(specs, pad_extra=8)
        lay_m1, rep_m1 = gate105.inspect_quotient_layout(b_m1, model_name="af3")
        assert lay_m1.regime == "dense_m1" and lay_m1.m == 1 and lay_m1.l_a == 0
        assert lay_m1.l_b == sum(c * ln for _, c, ln in specs)
        assert lay_m1.install_hooks is False and lay_m1.detected_case2b is False
        assert lay_m1.unit_idx is None and lay_m1.core_idx is None and lay_m1.lut_aa is None
        assert lay_m1.tok_region is None and rep_m1["install_hooks"] is False


def test_boltz2_compact_token_bond_edges_and_type_bonds_guard() -> None:
    """Verify real Boltz-2 compact_boltz2_feats [1, E, 3] (odd E=1, symmetric E=4, asymmetric bond/type) and dense type_bonds."""
    def _make_dense_bond_batch():
        batch = _make_batch_from_specs([(0, 4, 32), (1, 1, 12)], model_name="boltz2", pad_extra=4)
        n_pad = int(batch["token_pad_mask"].shape[1])
        batch["token_bonds"] = torch.zeros((1, n_pad, n_pad, 1), dtype=torch.float32)
        batch["type_bonds"] = torch.zeros((1, n_pad, n_pad), dtype=torch.long)
        return batch

    # 1a. Real compact_boltz2_feats with odd E = 1 (B-B internal bond) -> Case 2a (partial_am_b1)
    b_e1_sym = _make_dense_bond_batch()
    b_e1_sym["token_bonds"][0, 128, 129, 0] = 1.0
    b_e1_sym["type_bonds"][0, 128, 129] = 2
    c_e1_sym = compact_boltz2_feats(b_e1_sym)
    assert tuple(c_e1_sym["token_bond_edges"].shape) == (1, 1, 3)
    lay, rep = gate105.inspect_quotient_layout(c_e1_sym, model_name="boltz2")
    assert lay.regime == "partial_am_b1" and rep["bonds_copy_invariant"] is True

    # 1b. Real compact_boltz2_feats with odd E = 1 (A_0-B asymmetric bond) -> Case 2b (dense_m1)
    b_e1_asym = _make_dense_bond_batch()
    b_e1_asym["token_bonds"][0, 5, 128, 0] = 1.0
    b_e1_asym["type_bonds"][0, 5, 128] = 2
    c_e1_asym = compact_boltz2_feats(b_e1_asym)
    assert tuple(c_e1_asym["token_bond_edges"].shape) == (1, 1, 3)
    lay, rep = gate105.inspect_quotient_layout(c_e1_asym, model_name="boltz2")
    assert lay.regime == "dense_m1" and lay.detected_case2b is True
    assert rep["bonds_copy_invariant"] is False

    # 2a. Real compact_boltz2_feats with symmetric E = 4 (all copies A_u[5] -> B[0], identical type 2) -> Case 2a
    b_e4_sym = _make_dense_bond_batch()
    for u in range(4):
        b_e4_sym["token_bonds"][0, u * 32 + 5, 128, 0] = 1.0
        b_e4_sym["type_bonds"][0, u * 32 + 5, 128] = 2
    c_e4_sym = compact_boltz2_feats(b_e4_sym)
    assert tuple(c_e4_sym["token_bond_edges"].shape) == (1, 4, 3)
    lay, rep = gate105.inspect_quotient_layout(c_e4_sym, model_name="boltz2")
    assert lay.regime == "partial_am_b1" and rep["bonds_copy_invariant"] is True

    # 2b. Real compact_boltz2_feats with E = 4 same coordinates, asymmetric bond_type on copy 0 -> Case 2b
    b_e4_btype = _make_dense_bond_batch()
    for u in range(4):
        b_e4_btype["token_bonds"][0, u * 32 + 5, 128, 0] = 1.0
        b_e4_btype["type_bonds"][0, u * 32 + 5, 128] = 3 if u == 0 else 2
    c_e4_btype = compact_boltz2_feats(b_e4_btype)
    assert tuple(c_e4_btype["token_bond_edges"].shape) == (1, 4, 3)
    lay, rep = gate105.inspect_quotient_layout(c_e4_btype, model_name="boltz2")
    assert lay.regime == "dense_m1" and lay.detected_case2b is True
    assert rep["bonds_copy_invariant"] is False

    # 3. Dense (uncompacted) token_bonds + type_bonds: symmetric token_bonds, asymmetric type_bonds -> Case 2b
    lay_d_sym, rep_d_sym = gate105.inspect_quotient_layout(b_e4_sym, model_name="boltz2")
    assert lay_d_sym.regime == "partial_am_b1" and rep_d_sym["bonds_copy_invariant"] is True
    lay_d_asym, rep_d_asym = gate105.inspect_quotient_layout(b_e4_btype, model_name="boltz2")
    assert lay_d_asym.regime == "dense_m1" and lay_d_asym.detected_case2b is True
    assert rep_d_asym["bonds_copy_invariant"] is False


def test_boltz2_template_guard_all_keys_and_visibility_ids() -> None:
    """Verify Boltz-2 template guard checks template_restype, visibility_ids, and all 9 active keys."""
    def _make_sym_boltz2_template_batch():
        batch = _make_batch_from_specs([(0, 4, 32), (1, 1, 12)], model_name="boltz2", pad_extra=4)
        n_pad = int(batch["token_pad_mask"].shape[1])
        t = 1
        batch["template_mask"] = torch.zeros((1, t, n_pad), dtype=torch.float32)
        batch["template_restype"] = torch.zeros((1, t, n_pad, 33), dtype=torch.float32)
        batch["template_mask_cb"] = torch.zeros((1, t, n_pad), dtype=torch.float32)
        batch["template_mask_frame"] = torch.zeros((1, t, n_pad), dtype=torch.float32)
        batch["visibility_ids"] = torch.zeros((1, t, n_pad), dtype=torch.float32)
        batch["template_cb"] = torch.zeros((1, t, n_pad, 3), dtype=torch.float32)
        batch["template_ca"] = torch.zeros((1, t, n_pad, 3), dtype=torch.float32)
        batch["template_frame_rot"] = torch.eye(3, dtype=torch.float32).view(1, 1, 1, 3, 3).expand(1, t, n_pad, 3, 3).clone()
        batch["template_frame_t"] = torch.zeros((1, t, n_pad, 3), dtype=torch.float32)
        # Populate copy-invariant template values across all 4 copies of A and B.
        for u in range(4):
            sl = slice(u * 32, (u + 1) * 32)
            batch["template_mask"][0, 0, sl] = 1.0
            batch["template_restype"][0, 0, sl, 5] = 1.0
            batch["template_mask_cb"][0, 0, sl] = 1.0
            batch["template_mask_frame"][0, 0, sl] = 1.0
            batch["visibility_ids"][0, 0, sl] = 1.0
            batch["template_cb"][0, 0, sl, 0] = torch.arange(32, dtype=torch.float32)
            batch["template_ca"][0, 0, sl, 1] = torch.arange(32, dtype=torch.float32)
            batch["template_frame_t"][0, 0, sl, 2] = 1.5
        batch["template_mask"][0, 0, 128:140] = 1.0
        batch["visibility_ids"][0, 0, 128:140] = 1.0
        return batch

    # 1. Symmetric active template across all 9 keys -> Case 2a
    b_sym = _make_sym_boltz2_template_batch()
    lay_sym, rep_sym = gate105.inspect_quotient_layout(b_sym, model_name="boltz2")
    assert lay_sym.regime == "partial_am_b1" and rep_sym["templates_copy_invariant"] is True
    assert set(rep_sym["template_info"]["checked_keys"]) == set(gate105._BOLTZ2_TEMPLATE_KEYS)

    # 2. Copy-0-only template with visibility_ids pairing copy 0 with B -> Case 2b (dense_m1)
    b_copy0 = _make_sym_boltz2_template_batch()
    b_copy0["template_mask"][0, 0, 32:128] = 0.0
    b_copy0["visibility_ids"][0, 0, 0:32] = 7.0
    b_copy0["visibility_ids"][0, 0, 128:140] = 7.0
    b_copy0["visibility_ids"][0, 0, 32:128] = 2.0
    lay_c0, rep_c0 = gate105.inspect_quotient_layout(b_copy0, model_name="boltz2")
    assert lay_c0.regime == "dense_m1" and lay_c0.detected_case2b is True
    assert rep_c0["templates_copy_invariant"] is False

    # 3. Copy-invariant template_mask, ONLY visibility_ids pairs copy 0 with B -> Case 2b (dense_m1)
    b_vis = _make_sym_boltz2_template_batch()
    b_vis["visibility_ids"][0, 0, 0:32] = 9.0
    b_vis["visibility_ids"][0, 0, 128:140] = 9.0
    b_vis["visibility_ids"][0, 0, 32:128] = 2.0
    lay_vis, rep_vis = gate105.inspect_quotient_layout(b_vis, model_name="boltz2")
    assert lay_vis.regime == "dense_m1" and rep_vis["templates_copy_invariant"] is False
    assert rep_vis["template_info"]["failed_key"] == "visibility_ids"

    # 4. Perturbing each remaining active Boltz-2 template key on copy 0 alone triggers Case 2b
    for key in (
        "template_restype",
        "template_mask_cb",
        "template_mask_frame",
        "template_cb",
        "template_ca",
        "template_frame_rot",
        "template_frame_t",
    ):
        b_pert = _make_sym_boltz2_template_batch()
        b_pert[key][0, 0, 0] = b_pert[key][0, 0, 0] + 1.0
        lay_p, rep_p = gate105.inspect_quotient_layout(b_pert, model_name="boltz2")
        assert lay_p.regime == "dense_m1" and lay_p.detected_case2b is True, f"{key} failed to trigger dense_m1"
        assert rep_p["templates_copy_invariant"] is False
        assert rep_p["template_info"]["failed_key"] == key


def test_msa_guard_boltz2_msa_paired_and_del_tensors_in_b_rows_and_a_only() -> None:
    """Verify Boltz-2 msa_paired and AF3 deletion_matrix are checked in row_equal, b_rows, and disjoint a_only."""
    # 1. Boltz-2 asymmetric msa_paired on row_equal-eligible row -> dense_m1
    b_b2 = _make_batch_from_specs([(0, 4, 32), (1, 1, 12)], model_name="boltz2", pad_extra=4)
    n_pad = int(b_b2["token_pad_mask"].shape[1])
    msa = torch.zeros((1, 2, n_pad), dtype=torch.uint8)
    msa_mask = torch.zeros((1, 2, n_pad), dtype=torch.uint8)
    msa_paired = torch.zeros((1, 2, n_pad), dtype=torch.uint8)
    for u in range(4):
        msa[0, 0, u * 32 : (u + 1) * 32] = 5
        msa_mask[0, 0, u * 32 : (u + 1) * 32] = 1
    msa[0, 1, 128:140] = 3
    msa_mask[0, 1, 128:140] = 1
    b_b2["msa"] = msa
    b_b2["msa_mask"] = msa_mask
    b_b2["msa_paired"] = msa_paired.clone()
    lay_ok, rep_ok = gate105.inspect_quotient_layout(b_b2, model_name="boltz2")
    assert lay_ok.regime == "partial_am_b1" and rep_ok["msa_copy_invariant"] is True

    b_b2_asym = dict(b_b2)
    mp_asym = msa_paired.clone()
    mp_asym[0, 0, 0:32] = 1  # copy 0 marked paired while copies 1..3 are unpaired!
    b_b2_asym["msa_paired"] = mp_asym
    lay_mp, rep_mp = gate105.inspect_quotient_layout(b_b2_asym, model_name="boltz2")
    assert lay_mp.regime == "dense_m1" and lay_mp.detected_case2b is True
    assert rep_mp["msa_copy_invariant"] is False

    # 2. Disjoint a_only rows (1 per copy) + b_rows: symmetric passes; asymmetric deletion_matrix or msa_paired fails
    def _make_disjoint_plus_b_batch(model_name: str):
        batch = _make_batch_from_specs([(0, 4, 32), (1, 1, 12)], model_name=model_name, pad_extra=4)
        npad = int(batch["seq_mask"].shape[0] if model_name == "af3" else batch["token_pad_mask"].shape[1])
        m_mat = torch.zeros((5, npad), dtype=torch.long)
        mk = torch.zeros((5, npad), dtype=torch.float32)
        d_mat = torch.zeros((5, npad), dtype=torch.float32)
        # Rows 0..3: disjoint a_only (row u active strictly on copy u with identical sequences & deletions)
        for u in range(4):
            sl = slice(u * 32, (u + 1) * 32)
            m_mat[u, sl] = torch.arange(1, 33)
            mk[u, sl] = 1.0
            d_mat[u, sl] = 2.0
        # Row 4: b_rows active on B and all copies A_0..3 identically
        for u in range(4):
            sl = slice(u * 32, (u + 1) * 32)
            m_mat[4, sl] = 9
            mk[4, sl] = 1.0
            d_mat[4, sl] = 1.0
        m_mat[4, 128:140] = 4
        mk[4, 128:140] = 1.0
        if model_name == "af3":
            batch["msa"] = m_mat
            batch["msa_mask"] = mk
            batch["deletion_matrix"] = d_mat
        else:
            batch["msa"] = m_mat[None].to(torch.uint8)
            batch["msa_mask"] = mk[None].to(torch.uint8)
            batch["msa_paired"] = d_mat[None].clamp(max=1).to(torch.uint8)
        return batch

    # AF3 symmetric control passes
    b_af3_sym = _make_disjoint_plus_b_batch("af3")
    lay_af3_ok, rep_af3_ok = gate105.inspect_quotient_layout(b_af3_sym, model_name="af3")
    assert lay_af3_ok.regime == "partial_am_b1" and rep_af3_ok["msa_copy_invariant"] is True

    # AF3 asymmetric deletion_matrix on b_rows -> dense_m1
    b_af3_bdel = _make_disjoint_plus_b_batch("af3")
    b_af3_bdel["deletion_matrix"][4, 0] = 5.0
    lay_bdel, rep_bdel = gate105.inspect_quotient_layout(b_af3_bdel, model_name="af3")
    assert lay_bdel.regime == "dense_m1" and lay_bdel.detected_case2b is True
    assert rep_bdel["msa_copy_invariant"] is False

    # AF3 asymmetric deletion_matrix on disjoint a_only -> dense_m1
    b_af3_adel = _make_disjoint_plus_b_batch("af3")
    b_af3_adel["deletion_matrix"][0, 3] = 7.0
    lay_adel, rep_adel = gate105.inspect_quotient_layout(b_af3_adel, model_name="af3")
    assert lay_adel.regime == "dense_m1" and lay_adel.detected_case2b is True
    assert rep_adel["msa_copy_invariant"] is False

    # Boltz-2 asymmetric msa_paired on b_rows (with disjoint a_only rows present) -> dense_m1
    b_b2_bpair = _make_disjoint_plus_b_batch("boltz2")
    b_b2_bpair["msa_paired"][0, 4, 0:32] = 0  # copy 0 unpaired while copies 1..3 paired on b_rows
    lay_bpair, rep_bpair = gate105.inspect_quotient_layout(b_b2_bpair, model_name="boltz2")
    assert lay_bpair.regime == "dense_m1" and lay_bpair.detected_case2b is True
    assert rep_bpair["msa_copy_invariant"] is False


def test_non_uniform_core_entity_exact_lb_and_roundtrip() -> None:
    """Verify non-uniform core entity (chains of lengths 10 and 20) yields exact l_b=30 and clean round-trip."""
    # Shell entity 0: 4 uniform copies of length 32 (128 tokens).
    # Core entity 1: 2 non-uniform chains sharing entity_id=1 with lengths 10 and 20 (30 tokens total).
    asym_list: list[int] = []
    ent_list: list[int] = []
    sym_list: list[int] = []
    cid = 0
    for u in range(4):
        asym_list.extend([cid] * 32)
        ent_list.extend([0] * 32)
        sym_list.extend([u + 1] * 32)
        cid += 1
    for copy_i, ln in enumerate((10, 20), start=1):
        asym_list.extend([cid] * ln)
        ent_list.extend([1] * ln)
        sym_list.extend([copy_i] * ln)
        cid += 1

    n_val = 4 * 32 + 10 + 20
    n_pad = n_val + 4
    asym = torch.zeros((n_pad,), dtype=torch.long)
    ent = torch.zeros((n_pad,), dtype=torch.long)
    sym = torch.zeros((n_pad,), dtype=torch.long)
    asym[:n_val] = torch.tensor(asym_list, dtype=torch.long)
    ent[:n_val] = torch.tensor(ent_list, dtype=torch.long)
    sym[:n_val] = torch.tensor(sym_list, dtype=torch.long)
    seq_mask = torch.zeros((n_pad,), dtype=torch.float32)
    seq_mask[:n_val] = 1.0
    batch = {"seq_mask": seq_mask, "asym_id": asym, "entity_id": ent, "sym_id": sym}

    layout, rep = gate105.inspect_quotient_layout(batch, model_name="af3")
    assert layout.regime == "partial_am_b1" and layout.sub_regime == "case2a"
    assert layout.m == 4 and layout.l_a == 32 and layout.l_b == 30
    assert layout.core_idx is not None and int(layout.core_idx.numel()) == 30
    assert layout.m * layout.l_a + layout.l_b == layout.n_val == 158
    assert rep["uniform_by_entity"][1] is False
    assert rep["entity_total_tokens"][1] == 30

    # Also verify build_quotient_layout directly produces identical exact l_b = 30
    layout_direct = gate105.build_quotient_layout(
        asym[:n_val], ent[:n_val], sym[:n_val], torch.arange(n_val, dtype=torch.long), n_pad,
    )
    assert layout_direct.m == 4 and layout_direct.l_a == 32 and layout_direct.l_b == 30
    assert layout_direct.m * layout_direct.l_a + layout_direct.l_b == n_val

    # Clean project_dense_to_quotient / expand_quotient_to_dense round-trip + 1-block Pairformer check
    torch.manual_seed(1059)
    c_p, c_s = 16, 16
    st0 = gate105.QuotientPairState(
        z_aa=torch.randn((4, 32, 32, c_p), dtype=torch.float32) * 0.25,
        z_ab=torch.randn((1, 32, 30, c_p), dtype=torch.float32) * 0.25,
        z_ba=torch.randn((1, 30, 32, c_p), dtype=torch.float32) * 0.25,
        z_bb=torch.randn((30, 30, c_p), dtype=torch.float32) * 0.25,
        layout=layout,
    )
    ss0 = gate105.QuotientSingleState(
        s_a=torch.randn((32, c_s), dtype=torch.float32) * 0.25,
        s_b=torch.randn((30, c_s), dtype=torch.float32) * 0.25,
        layout=layout,
    )
    z_dense = torch.full((n_pad, n_pad, c_p), 0.125, dtype=torch.float32)
    s_dense = torch.full((n_pad, c_s), 0.125, dtype=torch.float32)
    gate105.expand_quotient_to_dense(st0, z_dense)
    gate105.expand_quotient_to_single(ss0, s_dense)

    st_rt = gate105.project_dense_to_quotient(z_dense, layout)
    ss_rt = gate105.project_single_to_quotient(s_dense, layout)
    z_rt = torch.full_like(z_dense, 0.125)
    s_rt = torch.full_like(s_dense, 0.125)
    gate105.expand_quotient_to_dense(st_rt, z_rt)
    gate105.expand_quotient_to_single(ss_rt, s_rt)
    assert gate105._max_abs(z_rt, z_dense) <= 1e-6
    assert gate105._max_abs(s_rt, s_dense) <= 1e-6

    block = gate102._make_random_pairformer_block(c_p, c_s, heads=2, h_dim=8)
    policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=32)
    pair_mask = seq_mask[:, None] * seq_mask[None, :]
    ref_p, ref_s = trunk_gpu.pairformer_stack(
        [block], z_dense, s_dense, pair_mask, seq_mask, policy=policy, conventions=AF3_TRUNK_CONVENTIONS,
    )
    st_out, ss_out = gate105.quotient_pairformer_block_2a(
        block, st_rt, ss_rt, policy=policy, conventions=AF3_TRUNK_CONVENTIONS,
    )
    assert ss_out is not None
    got_p = torch.full_like(z_dense, 0.125)
    got_s = torch.full_like(s_dense, 0.125)
    gate105.expand_quotient_to_dense(st_out, got_p)
    gate105.expand_quotient_to_single(ss_out, got_s)
    assert gate105._rel_rmse(got_p[:n_val, :n_val], ref_p[:n_val, :n_val]) <= 1e-5
    assert gate105._rel_rmse(got_s[:n_val], ref_s[:n_val]) <= 1e-5


def test_m1_entry_guard_latency_under_10ms_and_zero_hooks() -> None:
    """Verify M=1 CPU Entry Guard runs in < 10 ms across N=1024, 4096, 8192 with zero hooks."""
    rows = gate105.measure_m1_entry_guard_latency((1024, 4096, 8192), repeats=7)
    assert len(rows) == 3
    for row in rows:
        assert row["regime"] == "dense_m1"
        assert row["install_hooks"] is False
        assert row["gpu_alloc_bytes"] == 0
        assert row["median_ms"] < 10.0, f"M=1 Entry Guard too slow at N={row['n_tokens']}: {row['median_ms']} ms"


# ------------------------------------------------------------------ 2. Case 2a Exact FP32 Operator & Stack Closure


@pytest.mark.parametrize("m", [2, 3, 4, 6, 12])
@pytest.mark.parametrize("l_b", [0, 5, 16])
@pytest.mark.parametrize("outgoing", [True, False])
def test_case2a_trimul_fp32_exact_grid(m: int, l_b: int, outgoing: bool) -> None:
    """Verify Case 2a quotient_trimul_2a matches dense TriMul within rel_rmse <= 1e-5 and max_abs <= 1e-4."""
    l_a, c_p, c_s = 6, 16, 16
    layout, _sm, pair_mask, z_dense, _s_dense = _make_symmetric_case2a_inputs(
        m, l_a, l_b, c_p, c_s, pad_extra=2, interleaved=(l_b > 0 and m <= 4), seed=1050 + m * 17 + l_b,
    )
    block = gate102._make_random_pairformer_block(c_p, c_s, heads=2, h_dim=8)
    w_tm = block.pair.triangle_multiplication_outgoing if outgoing else block.pair.triangle_multiplication_incoming
    policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=8)
    conv = AF3_TRUNK_CONVENTIONS if outgoing else boltz2_trunk.BOLTZ2_TRUNK_CONVENTIONS

    ref_p = z_dense.clone()
    trunk_gpu.triangle_multiplication(w_tm, ref_p, pair_mask, outgoing=outgoing, policy=policy, conventions=conv)

    st = gate105.project_dense_to_quotient(z_dense, layout)
    gate105.quotient_trimul_2a(
        w_tm, st, outgoing=outgoing, fast_variance=conv.triangle_multiplication_fast_variance,
        bmm_dtype=torch.float32, channel_chunk=8,
    )
    got_p = z_dense.clone()
    gate105.expand_quotient_to_dense(st, got_p)

    n_val = layout.n_val
    rmse = gate105._rel_rmse(got_p[:n_val, :n_val], ref_p[:n_val, :n_val])
    mx = gate105._max_abs(got_p[:n_val, :n_val], ref_p[:n_val, :n_val])
    assert rmse <= 1e-5, f"TriMul M={m} L_B={l_b} out={outgoing} rel_rmse={rmse}"
    assert mx <= 1e-4, f"TriMul M={m} L_B={l_b} out={outgoing} max_abs={mx}"


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("bias_from_untransposed", [False, True])
@pytest.mark.parametrize(("m", "l_b"), [(2, 0), (2, 5), (3, 16), (4, 5), (6, 16), (12, 5)])
def test_case2a_triattn_fp32_exact_all_four_conventions(
    transpose: bool,
    bias_from_untransposed: bool,
    m: int,
    l_b: int,
) -> None:
    """Verify Case 2a quotient_triattn_2a across all 4 (transpose x bias_from_untransposed) combos."""
    l_a, c_p, c_s = 6, 16, 16
    layout, _sm, pair_mask, z_dense, _s_dense = _make_symmetric_case2a_inputs(
        m, l_a, l_b, c_p, c_s, pad_extra=2, interleaved=(l_b > 0 and m <= 4), seed=1060 + m * 13 + l_b,
    )
    block = gate102._make_random_pairformer_block(c_p, c_s, heads=2, h_dim=8)
    w_ta = block.pair.triangle_attention_ending if transpose else block.pair.triangle_attention_starting
    policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=8)
    base_conv = AF3_TRUNK_CONVENTIONS if bias_from_untransposed else boltz2_trunk.BOLTZ2_TRUNK_CONVENTIONS
    conv = dataclasses.replace(base_conv, bias_from_untransposed=bias_from_untransposed)

    ref_p = z_dense.clone()
    trunk_gpu.triangle_attention(w_ta, ref_p, pair_mask, transpose=transpose, policy=policy, conventions=conv)

    st = gate105.project_dense_to_quotient(z_dense, layout)
    gate105.quotient_triattn_2a(w_ta, st, transpose=transpose, policy=policy, conventions=conv)
    got_p = z_dense.clone()
    gate105.expand_quotient_to_dense(st, got_p)

    n_val = layout.n_val
    rmse = gate105._rel_rmse(got_p[:n_val, :n_val], ref_p[:n_val, :n_val])
    mx = gate105._max_abs(got_p[:n_val, :n_val], ref_p[:n_val, :n_val])
    assert rmse <= 1e-5, f"TriAttn t={transpose} bfu={bias_from_untransposed} M={m} L_B={l_b} rmse={rmse}"
    assert mx <= 1e-4, f"TriAttn t={transpose} bfu={bias_from_untransposed} M={m} L_B={l_b} max={mx}"


@pytest.mark.parametrize("m", [2, 3, 4, 6, 12])
@pytest.mark.parametrize("l_b", [0, 5, 16])
def test_case2a_single_attn_fp32_exact_grid(m: int, l_b: int) -> None:
    """Verify Case 2a quotient_single_attn_2a LSE collapse matches dense SingleAttn within FP32 floor."""
    l_a, c_p, c_s = 6, 16, 16
    layout, seq_mask, _pm, z_dense, s_dense = _make_symmetric_case2a_inputs(
        m, l_a, l_b, c_p, c_s, pad_extra=2, interleaved=(l_b > 0 and m <= 4), seed=1070 + m * 19 + l_b,
    )
    block = gate102._make_random_pairformer_block(c_p, c_s, heads=2, h_dim=8)
    assert block.single_pair_logits is not None and block.single_attention is not None
    policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=8)
    conv = AF3_TRUNK_CONVENTIONS

    ref_s = s_dense.clone()
    pair_logits = trunk_gpu._single_pair_logits(block, z_dense, policy, conv)
    trunk_gpu.single_attention(block.single_attention, ref_s, seq_mask, pair_logits, policy, conv)

    st = gate105.project_dense_to_quotient(z_dense, layout)
    ss = gate105.project_single_to_quotient(s_dense, layout)
    gate105.quotient_single_attn_2a(block.single_pair_logits, block.single_attention, st, ss, policy=policy, conventions=conv)
    got_s = s_dense.clone()
    gate105.expand_quotient_to_single(ss, got_s)

    n_val = layout.n_val
    rmse = gate105._rel_rmse(got_s[:n_val], ref_s[:n_val])
    mx = gate105._max_abs(got_s[:n_val], ref_s[:n_val])
    assert rmse <= 1e-5 and mx <= 1e-4


@pytest.mark.parametrize("conv_name", ["af3", "boltz2"])
@pytest.mark.parametrize("m", [2, 3, 4, 6, 12])
@pytest.mark.parametrize("l_b", [0, 5, 16])
def test_case2a_two_block_pairformer_stack_af3_and_boltz2(conv_name: str, m: int, l_b: int) -> None:
    """Verify full 2-block Case 2a Pairformer stack matches dense trunk_gpu on AF3 and Boltz-2 conventions."""
    l_a, c_p, c_s = 6, 16, 16
    layout, seq_mask, pair_mask, z_dense, s_dense = _make_symmetric_case2a_inputs(
        m, l_a, l_b, c_p, c_s, pad_extra=2, interleaved=(l_b > 0 and m <= 4), seed=1080 + m * 23 + l_b,
    )
    blocks = [
        gate102._make_random_pairformer_block(c_p, c_s, heads=2, h_dim=8),
        gate102._make_random_pairformer_block(c_p, c_s, heads=2, h_dim=8),
    ]
    policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=8)
    conv = AF3_TRUNK_CONVENTIONS if conv_name == "af3" else boltz2_trunk.BOLTZ2_TRUNK_CONVENTIONS

    ref_p, ref_s = trunk_gpu.pairformer_stack(
        blocks, z_dense, s_dense, pair_mask, seq_mask, policy=policy, conventions=conv,
    )
    st_out, ss_out = gate105.quotient_pairformer_stack_2a(
        blocks,
        gate105.project_dense_to_quotient(z_dense, layout),
        gate105.project_single_to_quotient(s_dense, layout),
        policy=policy,
        conventions=conv,
    )
    got_p = z_dense.clone()
    got_s = s_dense.clone()
    gate105.expand_quotient_to_dense(st_out, got_p)
    assert ss_out is not None
    gate105.expand_quotient_to_single(ss_out, got_s)

    n_val = layout.n_val
    assert gate105._rel_rmse(got_p[:n_val, :n_val], ref_p[:n_val, :n_val]) <= 1e-5
    assert gate105._max_abs(got_p[:n_val, :n_val], ref_p[:n_val, :n_val]) <= 1e-4
    assert gate105._rel_rmse(got_s[:n_val], ref_s[:n_val]) <= 1e-5
    assert gate105._max_abs(got_s[:n_val], ref_s[:n_val]) <= 1e-4
    # Verify trailing padding sentinel was untouched by expand
    assert torch.equal(got_p[n_val:, n_val:], z_dense[n_val:, n_val:])
    assert torch.equal(got_s[n_val:], s_dense[n_val:])


# ------------------------------------------------------------------ 3. Case 2b Honest Non-Closure Diagnostics


def test_case2b_fp64_svd_rank_and_analytical_drift_law() -> None:
    """Verify exact FP64 rank <= L_B of Delta_AA, Fourier cross-mode leakage, and honest bilinear drift law."""
    diag = gate105.probe_case2b_drift(
        m_list=(4, 12),
        l_a=64,
        l_b_list=(16, 64),
        alpha_list=(0.1, 0.5, 1.0),
        rank_cases=((4, 16, 8), (6, 16, 16), (12, 16, 8)),
        block_counts=(1, 4),
        seed=105,
        device="cpu",
    )
    assert diag["case2b_exact"] is False
    assert diag["default_runtime_policy"] == "fallback_dense_m1"

    for r in diag["fp64_rank_checks"]:
        assert r["rank_le_lb_verified"] is True
        assert r["sv_out_at_lb"] < 1e-11
        assert r["sv_in_at_lb"] < 1e-11
        assert r["sv_out_at_lb_minus_1"] > 1e-2
        assert r["fourier_offdiag_rel_frob"] > 0.1

    for row in diag["trimul_drift_table"]:
        m_v, la_v, lb_v, alpha_v = int(row["m"]), int(row["l_a"]), int(row["l_b"]), float(row["alpha_asym"])
        p_v = alpha_v ** 2
        expected_bilinear = math.sqrt(2.0 * p_v - p_v * p_v) * math.sqrt(lb_v / (m_v * la_v + lb_v)) * math.sqrt(
            1.0 - 1.0 / m_v
        )
        assert row["p_operand_asym_var_share"] == pytest.approx(p_v, rel=1e-12)
        assert row["epsilon_trimul_predicted"] == pytest.approx(expected_bilinear, rel=1e-12)
        assert row["actual_operand_alpha_asym"] == pytest.approx(alpha_v * math.sqrt(1.0 - 1.0 / m_v), rel=0.05)
        assert row["rel_err_vs_law"] <= 0.10, f"Case 2b drift deviated >10% from honest bilinear law: {row}"

    assert len(diag["multiblock_epitope_smear"]) == 2
    for sm in diag["multiblock_epitope_smear"]:
        assert sm["case2b_exact"] is False
        assert sm["default_runtime_policy"] == "fallback_dense_m1"
        assert sm["z_aa_noncirc_rel_frob"] > 1e-3
        assert sm["copy0_vs_copy1_true_diff"] > 1e-2
        assert sm["epitope_copy0_smear_rel_err"] > 1e-2
        assert sm["epitope_copy1_leak_rel_err"] > 1e-2


# ------------------------------------------------------------------ 4. 2x2 Diffusion Attention & CuTe Guardrails


@pytest.mark.parametrize(
    ("tag", "bsz", "m", "l_a", "l_b", "k_ab", "mask_mode", "mask_value"),
    [
        ("case2a_B1_M2_LB11_af3", 1, 2, 13, 11, 1, "additive", constants.ADDITIVE_MASK_VALUE),
        ("case2a_B2_M5_LB11_b2", 2, 5, 13, 11, 1, "additive", 1e6),
        ("case2b_B2_M4_LB9_where", 2, 4, 11, 9, 4, "where", constants.ADDITIVE_MASK_VALUE),
        ("case2b_B1_M3_LB15_add", 1, 3, 11, 15, 3, "additive", constants.ADDITIVE_MASK_VALUE),
        ("pure_am_B2_M4_LB0_add", 2, 4, 13, 0, 0, "additive", constants.ADDITIVE_MASK_VALUE),
    ],
)
def test_quotient_diffusion_2x2_ref_case2a_case2b_and_pure_am(
    tag: str,
    bsz: int,
    m: int,
    l_a: int,
    l_b: int,
    k_ab: int,
    mask_mode: str,
    mask_value: float,
) -> None:
    """Verify 2x2 quotient diffusion ref matches full dense padded attention (max_abs <= 1e-5)."""
    torch.manual_seed(1090 + m * 17 + l_b * 7 + k_ab * 3 + bsz)
    h, d = 4, 48
    q_a = torch.randn((bsz, h, m, l_a, d), dtype=torch.float32) * 0.35
    k_a = torch.randn((bsz, h, m, l_a, d), dtype=torch.float32) * 0.35
    v_a = torch.randn((bsz, h, m, l_a, d), dtype=torch.float32) * 0.35
    u_g = torch.arange(m, dtype=torch.int32)[:, None]
    v_g = torch.arange(m, dtype=torch.int32)[None, :]
    lut_aa = ((v_g - u_g) % m).to(torch.int32)
    l_aa = gate105._pad_last_dim_stride(torch.randn((h, m, l_a, l_a), dtype=torch.float32) * 0.4, align=8)
    mask_a = torch.ones((bsz, m, l_a), dtype=torch.bool)
    mask_a[:, -1, -2:] = False

    if l_b > 0:
        q_b = torch.randn((bsz, h, l_b, d), dtype=torch.float32) * 0.35
        k_b = torch.randn((bsz, h, l_b, d), dtype=torch.float32) * 0.35
        v_b = torch.randn((bsz, h, l_b, d), dtype=torch.float32) * 0.35
        l_ab = gate105._pad_last_dim_stride(torch.randn((h, k_ab, l_a, l_b), dtype=torch.float32) * 0.4, align=8)
        l_ba = gate105._pad_last_dim_stride(torch.randn((h, k_ab, l_b, l_a), dtype=torch.float32) * 0.4, align=8)
        l_bb = gate105._pad_last_dim_stride(torch.randn((h, l_b, l_b), dtype=torch.float32) * 0.4, align=8)
        lut_ab = torch.zeros((m,), dtype=torch.int32) if k_ab == 1 else torch.arange(m, dtype=torch.int32)
        lut_ba = lut_ab.clone()
        mask_b = torch.ones((bsz, l_b), dtype=torch.bool)
        mask_b[:, -1] = False
    else:
        q_b = k_b = v_b = l_ab = l_ba = l_bb = lut_ab = lut_ba = mask_b = None

    got_a, got_b = gate105.quotient_diffusion_bias_attn_ref(
        q_a, k_a, v_a, l_aa, lut_aa,
        q_b=q_b, k_b=k_b, v_b=v_b, l_ab=l_ab, l_ba=l_ba, l_bb=l_bb,
        lut_ab=lut_ab, lut_ba=lut_ba, mask_a=mask_a, mask_b=mask_b,
        mask_mode=mask_mode, mask_value=mask_value,
    )

    # Full dense padded reference (with 3 extra masked-out trailing padding tokens)
    n_a = m * l_a
    n_val = n_a + l_b
    n_pad = n_val + 3
    q_pad = torch.randn((bsz, h, n_pad, d), dtype=torch.float32) * 0.2
    k_pad = torch.randn((bsz, h, n_pad, d), dtype=torch.float32) * 0.2
    v_pad = torch.randn((bsz, h, n_pad, d), dtype=torch.float32) * 0.2
    q_pad[:, :, :n_a] = q_a.reshape(bsz, h, n_a, d)
    k_pad[:, :, :n_a] = k_a.reshape(bsz, h, n_a, d)
    v_pad[:, :, :n_a] = v_a.reshape(bsz, h, n_a, d)
    b_pad = torch.randn((h, n_pad, n_pad), dtype=torch.float32) * 0.3
    for u in range(m):
        for v in range(m):
            b_pad[:, u * l_a : (u + 1) * l_a, v * l_a : (v + 1) * l_a] = l_aa[:, int(lut_aa[u, v]), :, :l_a]
    km_pad = torch.zeros((bsz, n_pad), dtype=torch.bool)
    km_pad[:, :n_a] = mask_a.reshape(bsz, n_a)
    if l_b > 0:
        assert q_b is not None and k_b is not None and v_b is not None and mask_b is not None
        assert l_ab is not None and l_ba is not None and l_bb is not None and lut_ab is not None and lut_ba is not None
        q_pad[:, :, n_a:n_val] = q_b
        k_pad[:, :, n_a:n_val] = k_b
        v_pad[:, :, n_a:n_val] = v_b
        for u in range(m):
            b_pad[:, u * l_a : (u + 1) * l_a, n_a:n_val] = l_ab[:, int(lut_ab[u]), :, :l_b]
            b_pad[:, n_a:n_val, u * l_a : (u + 1) * l_a] = l_ba[:, int(lut_ba[u]), :, :l_a]
        b_pad[:, n_a:n_val, n_a:n_val] = l_bb[:, :, :l_b]
        km_pad[:, n_a:n_val] = mask_b

    scores = torch.einsum("bhqd,bhkd->bhqk", q_pad, k_pad) * (float(d) ** -0.5) + b_pad.unsqueeze(0)
    if mask_mode == "additive":
        scores = scores - (1.0 - km_pad.float())[:, None, None, :] * float(mask_value)
    else:
        scores = torch.where(km_pad[:, None, None, :], scores, torch.full_like(scores, constants.FLOAT32_MIN))
    ref_pad = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(scores, dim=-1), v_pad)

    diff_a = gate105._max_abs(got_a.reshape(bsz, h, n_a, d), ref_pad[:, :, :n_a])
    assert diff_a <= 1e-5, f"{tag} out_a max_abs={diff_a}"
    if l_b > 0:
        assert got_b is not None
        diff_b = gate105._max_abs(got_b, ref_pad[:, :, n_a:n_val])
        assert diff_b <= 1e-5, f"{tag} out_b max_abs={diff_b}"
    else:
        assert got_b is None

    # Mutant check for Case 2b: flipping lut_ab or lut_ba MUST diverge sharply (> 1e-2)
    if k_ab > 1:
        assert lut_ab is not None and lut_ba is not None
        bad_a, _ = gate105.quotient_diffusion_bias_attn_ref(
            q_a, k_a, v_a, l_aa, lut_aa,
            q_b=q_b, k_b=k_b, v_b=v_b, l_ab=l_ab, l_ba=l_ba, l_bb=l_bb,
            lut_ab=lut_ab.flip(0), lut_ba=lut_ba, mask_a=mask_a, mask_b=mask_b,
            mask_mode=mask_mode, mask_value=mask_value,
        )
        _, bad_b = gate105.quotient_diffusion_bias_attn_ref(
            q_a, k_a, v_a, l_aa, lut_aa,
            q_b=q_b, k_b=k_b, v_b=v_b, l_ab=l_ab, l_ba=l_ba, l_bb=l_bb,
            lut_ab=lut_ab, lut_ba=lut_ba.flip(0), mask_a=mask_a, mask_b=mask_b,
            mask_mode=mask_mode, mask_value=mask_value,
        )
        assert bad_b is not None and got_b is not None
        assert gate105._max_abs(bad_a, got_a) > 1e-2
        assert gate105._max_abs(bad_b, got_b) > 1e-2


@pytest.mark.parametrize("mask_mode", ["additive", "where"])
def test_quotient_diffusion_2x2_ref_all_a_masked_carryover(mask_mode: str) -> None:
    """Verify all-A-masked (mask_a=0, mask_b=1) softmax carry-over produces finite exact outputs."""
    torch.manual_seed(1099 if mask_mode == "additive" else 1100)
    bsz, h, m, l_a, l_b, d = 2, 4, 4, 11, 9, 48
    q_a = torch.randn((bsz, h, m, l_a, d), dtype=torch.float32) * 0.35
    k_a = torch.randn((bsz, h, m, l_a, d), dtype=torch.float32) * 0.35
    v_a = torch.randn((bsz, h, m, l_a, d), dtype=torch.float32) * 0.35
    q_b = torch.randn((bsz, h, l_b, d), dtype=torch.float32) * 0.35
    k_b = torch.randn((bsz, h, l_b, d), dtype=torch.float32) * 0.35
    v_b = torch.randn((bsz, h, l_b, d), dtype=torch.float32) * 0.35
    u_g = torch.arange(m, dtype=torch.int32)[:, None]
    v_g = torch.arange(m, dtype=torch.int32)[None, :]
    lut_aa = ((v_g - u_g) % m).to(torch.int32)
    lut_ab = torch.zeros((m,), dtype=torch.int32)
    lut_ba = torch.zeros((m,), dtype=torch.int32)
    l_aa = gate105._pad_last_dim_stride(torch.randn((h, m, l_a, l_a), dtype=torch.float32) * 0.4, align=8)
    l_ab = gate105._pad_last_dim_stride(torch.randn((h, 1, l_a, l_b), dtype=torch.float32) * 0.4, align=8)
    l_ba = gate105._pad_last_dim_stride(torch.randn((h, 1, l_b, l_a), dtype=torch.float32) * 0.4, align=8)
    l_bb = gate105._pad_last_dim_stride(torch.randn((h, l_b, l_b), dtype=torch.float32) * 0.4, align=8)
    mask_a = torch.zeros((bsz, m, l_a), dtype=torch.bool)
    mask_b = torch.ones((bsz, l_b), dtype=torch.bool)

    got_a, got_b = gate105.quotient_diffusion_bias_attn_ref(
        q_a, k_a, v_a, l_aa, lut_aa,
        q_b=q_b, k_b=k_b, v_b=v_b, l_ab=l_ab, l_ba=l_ba, l_bb=l_bb,
        lut_ab=lut_ab, lut_ba=lut_ba, mask_a=mask_a, mask_b=mask_b,
        mask_mode=mask_mode,
    )
    assert got_b is not None
    assert bool(torch.isfinite(got_a).all()) and bool(torch.isfinite(got_b).all())

    # Since all A keys are masked out, each query attends strictly over B keys with bias l_ab / l_bb.
    sc_a = torch.einsum("bhmqd,bhkd->bhmqk", q_a, k_b) * (float(d) ** -0.5) + l_ab[:, 0, :, :l_b][None, :, None, :, :]
    ref_a = torch.einsum("bhmqk,bhkd->bhmqd", torch.softmax(sc_a, dim=-1), v_b)
    sc_b = torch.einsum("bhqd,bhkd->bhqk", q_b, k_b) * (float(d) ** -0.5) + l_bb[:, :, :l_b][None, :, :, :]
    ref_b = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(sc_b, dim=-1), v_b)
    assert gate105._max_abs(got_a, ref_a) <= 1e-5
    assert gate105._max_abs(got_b, ref_b) <= 1e-5


def test_cute_quotient_l_orb_import_smem_fail_closed_and_ast_abi() -> None:
    """Verify CPU importability, exact zero-extra SMEM budget (<= 101,376 B), fail-closed launch, shape checks, and AST ABI."""
    # 1. Exact SMEM budget parity with Gate 104 (zero extra SMEM) and RTX 4090 compliance
    smem_ieee = cute_quotient.estimate_quotient_l_orb_smem_bytes(48, allow_tf32=False)
    smem_tf32 = cute_quotient.estimate_quotient_l_orb_smem_bytes(48, allow_tf32=True)
    assert smem_ieee == trial1a.estimate_cute_offset_l_orb_smem_bytes(48, allow_tf32=False) == 20224
    assert smem_tf32 == trial1a.estimate_cute_offset_l_orb_smem_bytes(48, allow_tf32=True) == 29696
    assert smem_ieee <= constants.RTX_4090_SHARED_MEMORY
    assert smem_tf32 <= constants.RTX_4090_SHARED_MEMORY
    assert cute_quotient.estimate_quotient_l_orb_smem_bytes(512, allow_tf32=False) > constants.RTX_4090_SHARED_MEMORY

    # 2. Fail-closed on CPU (no silent fallback)
    q_a = torch.randn((1, 2, 2, 8, 48), dtype=torch.float32)
    l_aa = torch.randn((2, 2, 8, 8), dtype=torch.float32)
    lut_aa = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="no fallback"):
        cute_quotient.launch(q_a, q_a, q_a, l_aa, lut_aa)
    with pytest.raises(RuntimeError, match="no fallback"):
        gate105.quotient_diffusion_bias_attn(q_a, q_a, q_a, l_aa, lut_aa, backend="cute")

    # 2b. Validate caller-supplied out_a / out_b shape checks (CPU-testable via _validate_launch_tensors)
    q_b = torch.randn((1, 2, 6, 48), dtype=torch.float32)
    l_ab = torch.randn((2, 1, 8, 8), dtype=torch.float32)
    l_ba = torch.randn((2, 1, 6, 8), dtype=torch.float32)
    l_bb = torch.randn((2, 6, 8), dtype=torch.float32)
    lut_b = torch.zeros((2,), dtype=torch.int32)
    with pytest.raises(ValueError, match="out_a must have shape"):
        cute_quotient._validate_launch_tensors(
            q_a, q_a, q_a, l_aa, lut_aa, out_a=torch.empty((1, 2, 2, 7, 48), dtype=torch.float32),
        )
    with pytest.raises(ValueError, match="out_b must have shape"):
        cute_quotient._validate_launch_tensors(
            q_a, q_a, q_a, l_aa, lut_aa,
            q_b=q_b, k_b=q_b, v_b=q_b, l_ab=l_ab, l_ba=l_ba, l_bb=l_bb, lut_ab=lut_b, lut_ba=lut_b,
            out_b=torch.empty((1, 2, 5, 48), dtype=torch.float32),
        )
    with pytest.raises(ValueError, match="out_b was supplied with q_b=None"):
        cute_quotient._validate_launch_tensors(
            q_a, q_a, q_a, l_aa, lut_aa, out_b=torch.empty((1, 2, 6, 48), dtype=torch.float32),
        )
    with pytest.raises(ValueError, match="out_b must have shape"):
        cute_quotient._validate_launch_tensors(
            q_a, q_a, q_a, l_aa, lut_aa,
            q_b=torch.empty((1, 2, 0, 48), dtype=torch.float32),
            out_b=torch.empty((1, 2, 1, 48), dtype=torch.float32),
        )

    # 3. Full AST ABI check on _gate105_quotient_l_orb_cute.py
    assert CUTE_KERNEL_FILE.is_file()
    source = CUTE_KERNEL_FILE.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(CUTE_KERNEL_FILE))

    # Must NOT use `from __future__ import annotations` because @cute.jit / @cute.kernel require live annotations.
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            assert "annotations" not in {alias.name for alias in node.names}

    # Guard against risky cutlass.Int64(cutlass.select_(...)) calls (Int64 selection must use Python ternary).
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "Int64"
            and node.args
            and isinstance(node.args[0], ast.Call)
            and isinstance(node.args[0].func, ast.Attribute)
            and node.args[0].func.attr == "select_"
        ):
            raise AssertionError("cutlass.Int64(cutlass.select_(...)) is disallowed; use Python ternary for Int64")

    launch_fmt = cute_quotient._LAUNCH_FMT
    assert isinstance(launch_fmt, str) and len(launch_fmt) == 89

    kern_cls = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.ClassDef) and n.name == "_QuotientLOrbFlashFwd32Kernel"
    )
    call_fn = next(n for n in kern_cls.body if isinstance(n, ast.FunctionDef) and n.name == "__call__")
    kernel_fn = next(n for n in kern_cls.body if isinstance(n, ast.FunctionDef) and n.name == "kernel")
    call_params = [arg for arg in call_fn.args.args if arg.arg != "self"]
    kernel_params = [arg for arg in kernel_fn.args.args if arg.arg != "self"]
    assert len(call_params) == len(launch_fmt)
    assert len(kernel_params) == len(launch_fmt) - 2

    fmt_to_ann = {
        "q": "cutlass.Int64",
        "i": "cutlass.Int32",
        "f": "cutlass.Float32",
        "Q": "cuda.CUstream",
    }
    for idx, (ch, arg) in enumerate(zip(launch_fmt, call_params, strict=True)):
        ann_str = ast.unparse(arg.annotation) if arg.annotation is not None else ""
        assert ann_str == fmt_to_ann[ch], f"slot {idx} ({arg.arg}): fmt={ch!r} expects {fmt_to_ann[ch]}, got {ann_str!r}"

    kernel_calls = [
        n for n in ast.walk(call_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "kernel"
    ]
    assert len(kernel_calls) == 1
    assert len(kernel_calls[0].args) == len(kernel_params)

    launch_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "launch")
    lc_calls = [
        n for n in ast.walk(launch_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "launch_compiled"
    ]
    assert len(lc_calls) == 1
    assert len(lc_calls[0].args[4:]) == len(launch_fmt)


# ------------------------------------------------------------------ 5. CLI & Slurm Script Verification


def test_cli_stage_check_and_slurm_script_syntax(tmp_path: Path) -> None:
    """Verify CLI --stage check runs cleanly, writes valid JSON, and Slurm wrapper passes bash -n."""
    rc = gate105.main(["--stage", "check", "--out", str(tmp_path)])
    assert rc == 0
    out_json = tmp_path / "gate105_cpu_check.json"
    assert out_json.is_file()
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["status"] == "PASS"
    assert doc["case2a_fp32_max_rel_rmse"] <= 1e-5
    assert doc["case2a_fp32_max_abs"] <= 1e-4
    assert doc["case2b_diagnostics"]["case2b_exact"] is False
    assert doc["cute_smem_d48_ieee_bytes"] <= constants.RTX_4090_SHARED_MEMORY
    assert len(doc["m1_entry_guard_latency"]) == 3

    assert JOB_SCRIPT.is_file()
    res = subprocess.run(["bash", "-n", str(JOB_SCRIPT)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"bash -n failed: {res.stderr}"
    script_text = JOB_SCRIPT.read_text(encoding="utf-8")
    assert "gpu_env.sh" in script_text
    assert 'G105_M_LIST="${G105_M_LIST:-2+4+6+12}"' in script_text
    assert 'G105_LB_LIST="${G105_LB_LIST:-0+16+64+256}"' in script_text
    assert 'G105_LA_BF16="${G105_LA_BF16:-256}"' in script_text
    assert '-o cache_dir="$TMPDIR/pytest_cache"' in script_text
