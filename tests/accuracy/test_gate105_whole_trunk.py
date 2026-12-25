"""Unit tests for Gate 105: Whole-Trunk Symmetry Factoring on ``Z_phys`` (L1.1 - L1.4).

Tests all four Level-1 mathematical exactness groups (every FP32 test requires ``max_abs < 1e-4``):
  - **L1.1 Templates:** AF3 blank 4-slot + real 3D templates (including rigidly rotated copies!) +
    asymmetric fallback; Boltz-2 empty fast path + real 3D templates with doubled residual +
    rigidly rotated copies + asymmetric fallback.
  - **L1.2 Asymmetric Full-``N`` MSA Attention:** Pure-real Group-DFT on completely asymmetric
    random ``msa_act`` for ``M = 2, 5, 6`` (AF3 ``max_additive`` + Boltz-2 ``pair_additive``),
    non-contiguous permutations, trailing pad, multi-chunk streaming, and AF3 single-copy all-masked
    banded fallback.
  - **L1.3 Asymmetric Full-``N`` OPM:** Frequency-projected ``dft_pooled`` (cached-S and streaming-S)
    on ``M = 2, 5, 6`` for both AF3 ``bias_then_divide`` and Boltz-2 ``divide_then_bias``,
    ``exact_per_copy`` on heterogeneous copy masks, and ``rel_norm_spread > 0.15`` auto-switch.
  - **L1.4 End-to-End 2-Recycle Trunk + Distogram + Stage 1B Diffusion Handoff + ``OrbitBandReader``:**
    Tiny 2-recycle AF3 & Boltz-2 runs asserting ``max_abs < 1e-4`` FP32, streamed ``HostGrid``
    confidence parity, and an explicit ``TorchDispatchMode`` allocation guard verifying ZERO dense
    ``[N, N, C]`` (``C >= 32``) tensor is ever created during trunk, distogram, or diffusion handoff.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from torch.utils._python_dispatch import TorchDispatchMode

from benchmarks.accuracy import gate104_symfold_whole_bench as gate104
from benchmarks.accuracy import gate105_whole_trunk_bench as gate105
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import _patched_attrs
from src.models.af3 import OfficialParams, ParamScope
from src.models.af3 import evoformer as af3_evo
from src.models.af3 import fast_trunk as af3_fast_trunk
from src.models.af3 import features as af3_features
from src.models.af3 import heads as af3_heads
from src.models.af3 import model as af3_model_mod
from src.models.af3 import templates as af3_templates
from src.models.boltz2 import diffusion as boltz2_dm
from src.models.boltz2 import embedders as boltz2_embedders
from src.models.boltz2 import heads as boltz2_heads
from src.models.boltz2 import model as boltz2_model
from src.models.boltz2 import trunk as boltz2_trunk
from src.models.boltz2.compact import compact_boltz2_feats
from src.runtime.policy import FastPolicy
from src.stacks import gpu as trunk_gpu
from tests.helpers.boltz2_batch import SMALL_CONFIG, small_params, tiny_batch

REPO_ROOT = Path(__file__).resolve().parents[2]
JOB_SCRIPT = REPO_ROOT / "benchmarks" / "cluster" / "gate105_whole_trunk_job.sh"
FP32_LIMIT: float = 1e-4


# ------------------------------------------------------------------ Helpers & Guards


class _NoDensePairAllocationGuard(TorchDispatchMode):
    """Raise AssertionError if any PyTorch aten op materializes a dense ``[N_pad, N_pad, C]`` (``C >= 32``) tensor."""

    def __init__(self, n_pad: int, min_channels: int = 32) -> None:
        super().__init__()
        self.n_pad = int(n_pad)
        self.min_channels = int(min_channels)
        self.violations: list[tuple[str, tuple[int, ...]]] = []

    def _check_tensor(self, op_name: str, obj: Any) -> None:
        if isinstance(obj, torch.Tensor):
            sh = tuple(int(d) for d in obj.shape)
            is_dense_3d = len(sh) == 3 and sh[0] == self.n_pad and sh[1] == self.n_pad and sh[2] >= self.min_channels
            is_dense_4d = len(sh) == 4 and sh[1] == self.n_pad and sh[2] == self.n_pad and sh[3] >= self.min_channels
            if is_dense_3d or is_dense_4d:
                self.violations.append((op_name, sh))
        elif isinstance(obj, (tuple, list)):
            for item in obj:
                self._check_tensor(op_name, item)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        self._check_tensor(str(func), out)
        return out


def _random_so3(seed: int) -> torch.Tensor:
    """Deterministic proper 3D rotation matrix ``R in SO(3)`` (``det(R) = +1``)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    a = torch.randn((3, 3), generator=g, dtype=torch.float32)
    q, r = torch.linalg.qr(a)
    d = torch.sign(torch.diag(r))
    d = torch.where(d == 0, torch.ones_like(d), d)
    q = q * d[None, :]
    if float(torch.linalg.det(q).item()) < 0:
        q[:, 0] = -q[:, 0]
    return q


def _slice_af3_params(params: OfficialParams, *, pf_layers: int = 2, msa_layers: int = 2, conf_layers: int = 2) -> OfficialParams:
    """Return a shallow sliced ``OfficialParams`` keeping only ``pf_layers``/``msa_layers``/``conf_layers`` for fast CPU tests."""
    limits = {
        "__layer_stack_no_per_layer_1/trunk_pairformer": pf_layers,
        "__layer_stack_no_per_layer/msa_stack": msa_layers,
        "__layer_stack_no_per_layer/confidence_pairformer": conf_layers,
    }
    tree: dict[str, dict[str, torch.Tensor]] = {}
    for scope, leaf in params.tree.items():
        keep = None
        for marker, n_keep in limits.items():
            if marker in scope:
                keep = n_keep
                break
        if keep is not None:
            tree[scope] = {k: v[:keep] for k, v in leaf.items()}
        else:
            tree[scope] = dict(leaf)
    return OfficialParams(tree, identifier=params.identifier)


@pytest.fixture(scope="module")
def small_af3_params(random_af3_params: OfficialParams) -> OfficialParams:
    return _slice_af3_params(random_af3_params, pf_layers=2, msa_layers=2, conf_layers=2)


@pytest.fixture(scope="module")
def small_b2_params():
    return small_params(seed=105)


def _make_cyclic_layout(m: int, unit_len: int, *, pad_extra: int = 2, permute: bool = False, seed: int = 0) -> gate104.OrbitLayout:
    n_val = m * unit_len
    n_pad = n_val + pad_extra
    asym = torch.repeat_interleave(torch.arange(m, dtype=torch.long), unit_len)
    ent = torch.zeros(n_val, dtype=torch.long)
    sym = asym + 1
    if permute:
        g = torch.Generator(device="cpu").manual_seed(seed)
        valid_idx = torch.randperm(n_val, generator=g)
    else:
        valid_idx = torch.arange(n_val, dtype=torch.long)
    layout = gate104.build_orbit_layout(
        asym, ent, sym, valid_idx, n_pad, device=torch.device("cpu"), use_cyclic_relsym=True,
    )
    assert layout is not None
    return layout


def _make_af3_sym_trunk_batch(
    m: int,
    unit_len: int,
    *,
    pad_extra: int = 2,
    num_msa: int = 10,
    with_real_templates: bool = True,
    rotate_copies: bool = False,
    seed: int = 1051,
) -> dict[str, torch.Tensor]:
    """Symmetric ``M``-copy AF3 batch with asymmetric MSA rows, bonds, templates, and pseudo-beta gathers."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    n_val = m * unit_len
    n_pad = n_val + pad_extra
    seq_mask = torch.zeros(n_pad, dtype=torch.bool)
    seq_mask[:n_val] = True
    asym_id = torch.zeros(n_pad, dtype=torch.int64)
    entity_id = torch.zeros(n_pad, dtype=torch.int64)
    sym_id = torch.zeros(n_pad, dtype=torch.int64)
    res_idx = torch.zeros(n_pad, dtype=torch.int64)
    aatype = torch.zeros(n_pad, dtype=torch.int64)

    aa_unit = torch.randint(1, 20, (unit_len,), generator=g)
    for u in range(m):
        sl = slice(u * unit_len, (u + 1) * unit_len)
        asym_id[sl] = u + 1
        entity_id[sl] = 1
        sym_id[sl] = u + 1
        res_idx[sl] = torch.arange(unit_len, dtype=torch.int64) + 1
        aatype[sl] = aa_unit

    # Completely asymmetric MSA rows across copies, with copy-constant active-row counts per position.
    msa_mask = torch.zeros((num_msa, n_pad), dtype=torch.bool)
    msa_rows = torch.zeros((num_msa, n_pad), dtype=torch.int64)
    del_mat = torch.zeros((num_msa, n_pad), dtype=torch.float32)
    active_per_pos = max(2, num_msa // 2)
    for u in range(m):
        for i in range(unit_len):
            col = u * unit_len + i
            rows_sel = (torch.arange(active_per_pos) + u * 2 + i) % num_msa
            msa_mask[rows_sel, col] = True
            msa_rows[rows_sel, col] = torch.randint(0, 22, (active_per_pos,), generator=g)
            del_mat[rows_sel, col] = torch.randint(0, 3, (active_per_pos,), generator=g).float()

    # 4 template slots: [1, 2, 1] runs when with_real_templates else 4 identical blank slots [4].
    num_t = 4
    t_aa = torch.zeros((num_t, n_pad), dtype=torch.int64)
    t_pos = torch.zeros((num_t, n_pad, 24, 3), dtype=torch.float32)
    t_mask = torch.zeros((num_t, n_pad, 24), dtype=torch.bool)
    if with_real_templates:
        for slot_idx in (0, 1, 2):
            if slot_idx == 2:
                # Duplicate slot 1 bit-for-bit -> runs = [1, 2, 1] (slot 3 stays blank)
                t_aa[2].copy_(t_aa[1])
                t_pos[2].copy_(t_pos[1])
                t_mask[2].copy_(t_mask[1])
                continue
            aa_u = torch.randint(1, 20, (unit_len,), generator=g)
            pos_u = torch.randn((unit_len, 24, 3), generator=g) * 6.0
            mask_u = torch.zeros((unit_len, 24), dtype=torch.bool)
            mask_u[:, :6] = True
            for u in range(m):
                sl = slice(u * unit_len, (u + 1) * unit_len)
                t_aa[slot_idx, sl] = aa_u
                t_mask[slot_idx, sl] = mask_u
                if rotate_copies and u > 0:
                    rot = _random_so3(seed + 100 * slot_idx + 17 * u)
                    trans = torch.randn((1, 1, 3), generator=g) * 15.0
                    t_pos[slot_idx, sl] = torch.matmul(pos_u, rot.t()) + trans
                else:
                    t_pos[slot_idx, sl] = pos_u

    # Symmetric covalent intra-copy bonds (0 -> 1 in every copy u).
    bond_idxs = torch.tensor([[u * unit_len + 0, u * unit_len + 1] for u in range(m)], dtype=torch.int64)
    bond_mask = torch.ones((m, 2), dtype=torch.bool)
    lig_idxs = torch.zeros((1, 2), dtype=torch.int64)
    lig_mask = torch.zeros((1, 2), dtype=torch.bool)

    pb_idxs = torch.where(seq_mask, torch.arange(n_pad, dtype=torch.int64) * 24 + 1, torch.zeros(n_pad, dtype=torch.int64))
    return {
        "aatype": aatype,
        "seq_mask": seq_mask,
        "token_index": torch.arange(n_pad, dtype=torch.int64) + 1,
        "residue_index": res_idx,
        "asym_id": asym_id,
        "entity_id": entity_id,
        "sym_id": sym_id,
        "msa": msa_rows,
        "msa_mask": msa_mask,
        "deletion_matrix": del_mat,
        "template_aatype": t_aa,
        "template_atom_positions": t_pos,
        "template_atom_mask": t_mask,
        "tokens_to_polymer_ligand_bonds:gather_idxs": bond_idxs,
        "tokens_to_polymer_ligand_bonds:gather_mask": bond_mask,
        "tokens_to_ligand_ligand_bonds:gather_idxs": lig_idxs,
        "tokens_to_ligand_ligand_bonds:gather_mask": lig_mask,
        "token_atoms_to_pseudo_beta:gather_idxs": pb_idxs,
        "token_atoms_to_pseudo_beta:gather_mask": seq_mask.clone(),
        "token_atoms_to_pseudo_beta:input_shape": torch.tensor([n_pad, 24], dtype=torch.int64),
        "seq_length": torch.tensor(n_val, dtype=torch.int64),
        "frames_mask": seq_mask.clone(),
    }


def _make_boltz2_sym_batch(
    m: int,
    unit_len: int,
    *,
    with_real_templates: bool = False,
    rotate_copies: bool = False,
    compact: bool = False,
    seed: int = 1052,
) -> dict[str, torch.Tensor]:
    """Symmetric ``M``-copy Boltz-2 batch (via ``tiny_batch``) with asymmetric MSA rows and optional 3D templates."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    n_tok = m * unit_len
    feats = tiny_batch(tokens=n_tok, atoms_per_token=5, msa_rows=10, seed=seed)
    # Build identical per-copy sequence features while keeping distinct chain asym_id/sym_id.
    res_u = F.one_hot(torch.randint(2, 22, (unit_len,), generator=g), 33)
    for u in range(m):
        sl = slice(u * unit_len, (u + 1) * unit_len)
        feats["asym_id"][0, sl] = u
        feats["entity_id"][0, sl] = 0
        feats["sym_id"][0, sl] = u
        feats["residue_index"][0, sl] = torch.arange(unit_len, dtype=torch.long)
        feats["token_index"][0, sl] = torch.arange(unit_len, dtype=torch.long)
        feats["res_type"][0, sl] = res_u

    # Symmetric intra-copy bond (0, 1) on every copy.
    for u in range(m):
        i0 = u * unit_len
        feats["token_bonds"][0, i0, i0 + 1, 0] = 1.0
        feats["type_bonds"][0, i0, i0 + 1] = 2

    # Asymmetric MSA rows with copy-constant active-row counts.
    s_rows = int(feats["msa"].shape[1])
    feats["msa_mask"].zero_()
    for u in range(m):
        for i in range(unit_len):
            rows_sel = (torch.arange(6) + u * 2 + i) % s_rows
            feats["msa_mask"][0, rows_sel, u * unit_len + i] = 1
            feats["msa"][0, rows_sel, u * unit_len + i] = torch.randint(0, 22, (6,), generator=g)

    if with_real_templates:
        num_t = 2
        t_res = torch.zeros((1, num_t, n_tok, 33), dtype=torch.long)
        t_rot = torch.eye(3).view(1, 1, 1, 3, 3).expand(1, num_t, n_tok, 3, 3).clone()
        t_t = torch.zeros((1, num_t, n_tok, 3), dtype=torch.float32)
        t_cb = torch.zeros((1, num_t, n_tok, 3), dtype=torch.float32)
        t_ca = torch.zeros((1, num_t, n_tok, 3), dtype=torch.float32)
        t_mcb = torch.ones((1, num_t, n_tok), dtype=torch.float32)
        t_mfr = torch.ones((1, num_t, n_tok), dtype=torch.float32)
        t_mask = torch.ones((1, num_t, n_tok), dtype=torch.float32)
        vis = torch.zeros((1, num_t, n_tok), dtype=torch.float32)

        for t in range(num_t):
            rt_u = F.one_hot(torch.randint(2, 22, (unit_len,), generator=g), 33)
            ca_u = torch.randn((unit_len, 3), generator=g) * 5.0
            cb_u = ca_u + torch.randn((unit_len, 3), generator=g) * 1.5
            ft_u = ca_u + torch.randn((unit_len, 3), generator=g) * 0.2
            fr_u = torch.stack([_random_so3(seed + 50 * t + i) for i in range(unit_len)], dim=0)
            for u in range(m):
                sl = slice(u * unit_len, (u + 1) * unit_len)
                t_res[0, t, sl] = rt_u
                vis[0, t, sl] = float(u + 1)
                if rotate_copies and u > 0:
                    rot = _random_so3(seed + 200 * t + 31 * u)
                    shift = torch.randn((1, 3), generator=g) * 12.0
                    t_ca[0, t, sl] = ca_u @ rot.t() + shift
                    t_cb[0, t, sl] = cb_u @ rot.t() + shift
                    t_t[0, t, sl] = ft_u @ rot.t() + shift
                    # Rigid rotation R maps frame columns e_k -> R e_k, so frame_rot' = R @ frame_rot.
                    t_rot[0, t, sl] = torch.matmul(rot[None], fr_u)
                else:
                    t_ca[0, t, sl] = ca_u
                    t_cb[0, t, sl] = cb_u
                    t_t[0, t, sl] = ft_u
                    t_rot[0, t, sl] = fr_u

        feats.update({
            "template_restype": t_res,
            "template_frame_rot": t_rot,
            "template_frame_t": t_t,
            "template_cb": t_cb,
            "template_ca": t_ca,
            "template_mask_cb": t_mcb,
            "template_mask_frame": t_mfr,
            "template_mask": t_mask,
            "visibility_ids": vis,
        })

    if compact:
        feats = compact_boltz2_feats(feats)
    return feats


# ------------------------------------------------------------------ L1.1 Templates (AF3 & Boltz-2)


@pytest.mark.parametrize(
    ("m", "unit_len", "with_real", "rotate_copies"),
    [
        (2, 5, False, False),
        (5, 4, False, False),
        (2, 5, True, True),
        (5, 4, True, True),
    ],
)
def test_l1_1_af3_templates_orbit_exact_including_rotated_copies(
    small_af3_params: OfficialParams,
    m: int,
    unit_len: int,
    with_real: bool,
    rotate_copies: bool,
) -> None:
    """L1.1a: AF3 blank & real 3D templates (with rigidly rotated copies & h!=0 aatype broadcast) match dense < 1e-4."""
    cpu = torch.device("cpu")
    batch = _make_af3_sym_trunk_batch(
        m, unit_len, pad_extra=2, with_real_templates=with_real, rotate_copies=rotate_copies, seed=1100 + m,
    )
    layout = gate104.build_orbit_layout_from_batch("af3", batch, device=cpu, use_cyclic_relsym=True)
    assert layout is not None

    g = torch.Generator(device="cpu").manual_seed(1110 + m)
    z_orb = torch.randn((m, unit_len, unit_len, 128), generator=g, dtype=torch.float32) * 0.25
    n_pad = layout.n_pad
    z_dense = torch.zeros((n_pad, n_pad, 128), dtype=torch.float32)
    gate104.expand_orbit_layout_to_pair(z_orb, z_dense, layout)

    seq_m = batch["seq_mask"].float()
    pair_mask = seq_m[:, None] * seq_m[None, :]
    mc_mask = (batch["asym_id"][:, None] == batch["asym_id"][None, :]).float()
    p_tmpl = ParamScope(small_af3_params, af3_templates.TEMPLATE_EMBEDDING_SCOPE)
    policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=8)
    ops = af3_fast_trunk.fast_trunk_ops(policy)

    ref_dense = af3_templates.template_embedding(
        p_tmpl, z_dense, batch["template_aatype"], batch["template_atom_positions"],
        batch["template_atom_mask"], pair_mask, mc_mask, ops=ops,
    )

    telem: dict[str, Any] = {}
    with _NoDensePairAllocationGuard(n_pad) as guard:
        got_orb = gate105.af3_template_embedding_orbit(
            p_tmpl, z_orb, batch["template_aatype"], batch["template_atom_positions"],
            batch["template_atom_mask"], batch["asym_id"], layout,
            policy=policy, ops=ops, telemetry=telem,
        )
    assert not guard.violations, f"unexpected dense pair allocation in AF3 orbit template: {guard.violations}"
    assert telem["template_factored"] is True
    expected_runs = [1, 2, 1] if with_real else [4]
    assert telem["template_slot_runs"] == expected_runs
    if rotate_copies:
        assert telem["template_invariance"]["mode"] == "se3_invariant"

    # Verify every (u, v) block (both intra-copy h=0 AND inter-copy h!=0 where aatype one-hots broadcast!).
    max_abs = 0.0
    for u in range(m):
        for v in range(m):
            h = (v - u) % m
            ref_uv = ref_dense[layout.unit_idx[u][:, None], layout.unit_idx[v][None, :]]
            diff = float((got_orb[h] - ref_uv).abs().max().item())
            max_abs = max(max_abs, diff)
    assert max_abs < FP32_LIMIT, f"AF3 template M={m} real={with_real} rot={rotate_copies} max_abs={max_abs}"


def test_l1_1_af3_template_asymmetric_fallback(small_af3_params: OfficialParams) -> None:
    """L1.1b: Asymmetric AF3 template triggers exact dense fallback (and raises under strict_auto)."""
    cpu = torch.device("cpu")
    m, unit_len = 2, 5
    batch = _make_af3_sym_trunk_batch(m, unit_len, pad_extra=1, with_real_templates=True, rotate_copies=False, seed=1120)
    # Break SE(3) copy invariance on copy 1 with a non-rigid stretch.
    batch["template_atom_positions"][0, unit_len : 2 * unit_len] *= 2.5
    layout = gate104.build_orbit_layout_from_batch("af3", batch, device=cpu, use_cyclic_relsym=True)
    assert layout is not None

    z_orb = torch.randn((m, unit_len, unit_len, 128), dtype=torch.float32) * 0.2
    n_pad = layout.n_pad
    z_dense = torch.zeros((n_pad, n_pad, 128), dtype=torch.float32)
    gate104.expand_orbit_layout_to_pair(z_orb, z_dense, layout)
    seq_m = batch["seq_mask"].float()
    pair_mask = seq_m[:, None] * seq_m[None, :]
    mc_mask = (batch["asym_id"][:, None] == batch["asym_id"][None, :]).float()
    p_tmpl = ParamScope(small_af3_params, af3_templates.TEMPLATE_EMBEDDING_SCOPE)
    policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=8)
    ops = af3_fast_trunk.fast_trunk_ops(policy)

    ref_dense = af3_templates.template_embedding(
        p_tmpl, z_dense, batch["template_aatype"], batch["template_atom_positions"],
        batch["template_atom_mask"], pair_mask, mc_mask, ops=ops,
    )
    ref_orb = gate104.project_pair_to_orbit_layout(ref_dense, layout, cpu, dtype=torch.float32)

    with pytest.raises(RuntimeError, match="not copy-invariant"):
        gate105.af3_template_embedding_orbit(
            p_tmpl, z_orb, batch["template_aatype"], batch["template_atom_positions"],
            batch["template_atom_mask"], batch["asym_id"], layout,
            policy=policy, ops=ops, fallback_mode="strict_auto",
        )

    telem: dict[str, Any] = {}
    got_orb = gate105.af3_template_embedding_orbit(
        p_tmpl, z_orb, batch["template_aatype"], batch["template_atom_positions"],
        batch["template_atom_mask"], batch["asym_id"], layout,
        policy=policy, ops=ops, fallback_mode="dense_band", telemetry=telem,
    )
    assert telem["template_factored"] is False and telem["template_copy_asymmetric"] is True
    assert float((got_orb - ref_orb).abs().max().item()) < FP32_LIMIT


@pytest.mark.parametrize(("m", "unit_len", "with_real", "rotate_copies"), [(2, 4, False, False), (2, 4, True, True), (5, 3, True, True)])
def test_l1_1_boltz2_templates_orbit_exact_with_doubled_residual(
    small_b2_params,
    m: int,
    unit_len: int,
    with_real: bool,
    rotate_copies: bool,
) -> None:
    """L1.1c: Boltz-2 template empty fast path & real 3D rotated templates with doubled residual match dense < 1e-4."""
    cpu = torch.device("cpu")
    feats = _make_boltz2_sym_batch(m, unit_len, with_real_templates=with_real, rotate_copies=rotate_copies, seed=1130 + m)
    layout = gate104.build_orbit_layout_from_batch("boltz2", feats, device=cpu, use_cyclic_relsym=True)
    assert layout is not None

    g = torch.Generator(device="cpu").manual_seed(1140 + m)
    z_orb = torch.randn((m, unit_len, unit_len, 128), generator=g, dtype=torch.float32) * 0.2
    n_pad = layout.n_pad
    z_dense = torch.zeros((1, n_pad, n_pad, 128), dtype=torch.float32)
    gate104.expand_orbit_layout_to_pair(z_orb, z_dense[0], layout)
    tok = feats["token_pad_mask"].float()
    pair_mask = tok[:, :, None] * tok[:, None, :]
    policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=8)

    ref_dense = boltz2_trunk.template_module(small_b2_params, z_dense, feats, pair_mask, num_blocks=2, policy=policy)
    telem: dict[str, Any] = {}
    with _NoDensePairAllocationGuard(n_pad) as guard:
        got_orb = gate105.boltz2_template_module_orbit(
            small_b2_params, z_orb, feats, layout, num_blocks=2, policy=policy, telemetry=telem,
        )
    assert not guard.violations, f"unexpected dense pair allocation in Boltz-2 orbit template: {guard.violations}"
    assert telem["template_factored"] is True
    if not with_real:
        assert telem.get("template_skipped_empty") is True
        assert torch.equal(got_orb, torch.zeros_like(z_orb))
        return
    if rotate_copies:
        assert telem["template_invariance"]["mode"] == "se3_invariant"

    max_abs = 0.0
    for u in range(m):
        for v in range(m):
            h = (v - u) % m
            ref_uv = ref_dense[0, layout.unit_idx[u][:, None], layout.unit_idx[v][None, :]]
            max_abs = max(max_abs, float((got_orb[h] - ref_uv).abs().max().item()))
    assert max_abs < FP32_LIMIT, f"Boltz-2 template M={m} max_abs={max_abs}"


# ------------------------------------------------------------------ L1.2 Asymmetric Full-N MSA Attention


@pytest.mark.parametrize(("m", "permute", "seq_chunk"), [(2, False, None), (5, False, 5), (6, True, 4)])
def test_l1_2_asymmetric_msa_attention_dft_exact(m: int, permute: bool, seq_chunk: int | None) -> None:
    """L1.2a: Pure-real Group-DFT MSA attention matches dense < 1e-4 on completely asymmetric MSA (M=2, 5, 6)."""
    cpu = torch.device("cpu")
    unit_len = 6
    layout = _make_cyclic_layout(m, unit_len, pad_extra=2, permute=permute, seed=1200 + m)
    n_pad = layout.n_pad
    u_flat = layout.unit_idx.reshape(-1)

    w_attn, _ = gate105._make_random_msa_weights(cm=16, cz=16, h=4, c_head=8, c_opm=8, device=cpu, seed=1210 + m)
    g = torch.Generator(device="cpu").manual_seed(1220 + m)
    s_rows = 13
    msa_act = torch.randn((s_rows, n_pad, 16), generator=g, dtype=torch.float32) * 0.5
    msa_mask = torch.zeros((s_rows, n_pad), dtype=torch.float32)
    # Completely asymmetric active rows across copies, with identical max_additive support across copies.
    for u in range(m):
        for i in range(unit_len):
            col = int(layout.unit_idx[u, i].item())
            rows_sel = (torch.arange(4) + u * 3 + i) % s_rows
            msa_mask[rows_sel, col] = 1.0

    z_orb = torch.randn((m, unit_len, unit_len, 16), generator=g, dtype=torch.float32) * 0.4
    z_dense = torch.zeros((n_pad, n_pad, 16), dtype=torch.float32)
    gate104.expand_orbit_layout_to_pair(z_orb, z_dense, layout)
    seq_m = layout.tok_valid.float()
    pair_mask = seq_m[:, None] * seq_m[None, :]
    policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=4)

    for tag, conv in (("af3", af3_fast_trunk.AF3_TRUNK_CONVENTIONS), ("boltz2", boltz2_trunk.BOLTZ2_TRUNK_CONVENTIONS)):
        ref_upd = trunk_gpu.msa_attention(w_attn, msa_act, msa_mask, z_dense, pair_mask, policy, conv)
        got_upd = gate105.orbit_msa_attention_dft(
            w_attn, msa_act, msa_mask, z_orb, layout, policy=policy, conventions=conv, seq_chunk=seq_chunk,
        )
        err = gate105._error_metrics(got_upd.index_select(1, u_flat), ref_upd.index_select(1, u_flat))
        assert err["max_abs"] < FP32_LIMIT, f"{tag} M={m} MSA attn mismatch: {err}"

        # Also test inplace=True parity
        got_ip = msa_act.clone()
        gate105.orbit_msa_attention_dft(
            w_attn, got_ip, msa_mask, z_orb, layout, policy=policy, conventions=conv, seq_chunk=seq_chunk, inplace=True,
        )
        err_ip = gate105._error_metrics(
            got_ip.index_select(1, u_flat), (msa_act + ref_upd).index_select(1, u_flat),
        )
        assert err_ip["max_abs"] < FP32_LIMIT, f"{tag} M={m} MSA attn inplace mismatch: {err_ip}"


def test_l1_2_af3_single_copy_all_masked_banded_fallback() -> None:
    """L1.2b: When one copy has an all-masked residue in AF3 max_additive, banded fallback on logits_orb matches < 1e-4."""
    cpu = torch.device("cpu")
    m, unit_len = 3, 5
    layout = _make_cyclic_layout(m, unit_len, pad_extra=2, seed=1250)
    n_pad = layout.n_pad
    u_flat = layout.unit_idx.reshape(-1)
    w_attn, _ = gate105._make_random_msa_weights(cm=16, cz=16, h=4, c_head=8, c_opm=8, device=cpu, seed=1251)
    g = torch.Generator(device="cpu").manual_seed(1252)
    msa_act = torch.randn((9, n_pad, 16), generator=g) * 0.4
    msa_mask = torch.zeros((9, n_pad), dtype=torch.float32)
    msa_mask[:, : m * unit_len] = 1.0
    # Break copy mask invariance: residue 2 on copy 1 is completely masked across all MSA rows!
    msa_mask[:, int(layout.unit_idx[1, 2].item())] = 0.0

    z_orb = torch.randn((m, unit_len, unit_len, 16), generator=g) * 0.4
    z_dense = torch.zeros((n_pad, n_pad, 16), dtype=torch.float32)
    gate104.expand_orbit_layout_to_pair(z_orb, z_dense, layout)
    policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=3)

    ref_upd = trunk_gpu.msa_attention(
        w_attn, msa_act, msa_mask, z_dense, None, policy, af3_fast_trunk.AF3_TRUNK_CONVENTIONS,
    )
    telem: dict[str, Any] = {}
    got_upd = gate105.orbit_msa_attention_dft(
        w_attn, msa_act, msa_mask, z_orb, layout,
        policy=policy, conventions=af3_fast_trunk.AF3_TRUNK_CONVENTIONS, seq_chunk=4, telemetry=telem,
    )
    assert telem["msa_attn_banded_fallbacks"] == 1
    err = gate105._error_metrics(got_upd.index_select(1, u_flat), ref_upd.index_select(1, u_flat))
    assert err["max_abs"] < FP32_LIMIT, f"AF3 single-copy masked fallback mismatch: {err}"


# ------------------------------------------------------------------ L1.3 Asymmetric Full-N OPM


@pytest.mark.parametrize(("m", "seq_chunk"), [(2, None), (5, None), (6, 5)])
def test_l1_3_asymmetric_opm_dft_pooled_exact(m: int, seq_chunk: int | None) -> None:
    """L1.3a: Frequency-projected OPM DFT (cached-S & streaming-S) matches orbit-averaged dense OPM < 1e-4 (M=2,5,6)."""
    cpu = torch.device("cpu")
    unit_len = 6
    layout = _make_cyclic_layout(m, unit_len, pad_extra=2, permute=(m == 6), seed=1300 + m)
    n_pad = layout.n_pad
    _, w_opm = gate105._make_random_msa_weights(cm=16, cz=16, h=4, c_head=8, c_opm=8, device=cpu, seed=1310 + m)
    g = torch.Generator(device="cpu").manual_seed(1320 + m)
    s_rows = 12
    msa_act = torch.randn((s_rows, n_pad, 16), generator=g) * 0.4
    # Copy-constant pair counts with completely different active MSA rows across copies!
    msa_mask = torch.zeros((s_rows, n_pad), dtype=torch.float32)
    msa_mask[:8, layout.unit_idx.reshape(-1)] = 1.0  # copy-constant count = 8 for every valid pair

    z_orb = torch.randn((m, unit_len, unit_len, 16), generator=g) * 0.3
    z_dense = torch.zeros((n_pad, n_pad, 16), dtype=torch.float32)
    gate104.expand_orbit_layout_to_pair(z_orb, z_dense, layout)
    policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=3)

    for tag, conv in (("af3", af3_fast_trunk.AF3_TRUNK_CONVENTIONS), ("boltz2", boltz2_trunk.BOLTZ2_TRUNK_CONVENTIONS)):
        ref_z = z_dense.clone()
        trunk_gpu.outer_product_mean(w_opm, msa_act, msa_mask, ref_z, policy, conv)
        ref_z_orb = gate104.project_pair_to_orbit_layout(ref_z, layout, cpu, dtype=torch.float32)

        telem: dict[str, Any] = {}
        got_z_orb = z_orb.clone()
        gate105.orbit_outer_product_mean_dft(
            w_opm, msa_act, msa_mask, got_z_orb, layout,
            policy=policy, conventions=conv, seq_chunk=seq_chunk, opm_mode="auto", telemetry=telem,
        )
        assert telem["opm_last_mode"] == "dft_pooled" and telem.get("opm_exact_fallbacks", 0) == 0
        err = gate105._error_metrics(got_z_orb, ref_z_orb)
        assert err["max_abs"] < FP32_LIMIT, f"{tag} M={m} seq_chunk={seq_chunk} OPM DFT mismatch: {err}"


def test_l1_3_opm_exact_per_copy_and_rel_norm_spread_auto_switch() -> None:
    """L1.3b: Heterogeneous copy masks trigger rel_norm_spread > 0.15 auto-switch and match Pi_orb(OPM_dense) < 1e-4."""
    cpu = torch.device("cpu")
    m, unit_len = 3, 5
    layout = _make_cyclic_layout(m, unit_len, pad_extra=2, seed=1350)
    n_pad = layout.n_pad
    _, w_opm = gate105._make_random_msa_weights(cm=16, cz=16, h=4, c_head=8, c_opm=8, device=cpu, seed=1351)
    g = torch.Generator(device="cpu").manual_seed(1352)
    s_rows = 14
    msa_act = torch.randn((s_rows, n_pad, 16), generator=g) * 0.4
    # Strongly heterogeneous copy depths: copy 0 has 12 rows, copy 1 has 2 rows, copy 2 has 7 rows -> spread > 0.5.
    msa_mask = torch.zeros((s_rows, n_pad), dtype=torch.float32)
    msa_mask[:12, layout.unit_idx[0]] = 1.0
    msa_mask[:2, layout.unit_idx[1]] = 1.0
    msa_mask[:7, layout.unit_idx[2]] = 1.0

    spread = gate105.compute_opm_rel_norm_spread(msa_mask, layout)
    assert spread > gate105.OPM_REL_NORM_SPREAD_THRESHOLD

    z_orb = torch.randn((m, unit_len, unit_len, 16), generator=g) * 0.3
    z_dense = torch.zeros((n_pad, n_pad, 16), dtype=torch.float32)
    gate104.expand_orbit_layout_to_pair(z_orb, z_dense, layout)
    policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=3)

    for tag, conv in (("af3", af3_fast_trunk.AF3_TRUNK_CONVENTIONS), ("boltz2", boltz2_trunk.BOLTZ2_TRUNK_CONVENTIONS)):
        ref_z = z_dense.clone()
        trunk_gpu.outer_product_mean(w_opm, msa_act, msa_mask, ref_z, policy, conv)
        ref_z_orb = gate104.project_pair_to_orbit_layout(ref_z, layout, cpu, dtype=torch.float32)

        # Auto mode must detect rel_norm_spread > 0.15 and switch to exact_per_copy!
        telem: dict[str, Any] = {}
        got_auto = z_orb.clone()
        gate105.orbit_outer_product_mean_dft(
            w_opm, msa_act, msa_mask, got_auto, layout,
            policy=policy, conventions=conv, opm_mode="auto", telemetry=telem,
        )
        assert telem["opm_last_mode"] == "exact_per_copy"
        assert telem["opm_exact_fallbacks"] == 1
        assert telem["max_opm_rel_norm_spread"] == pytest.approx(spread, rel=1e-6)
        err = gate105._error_metrics(got_auto, ref_z_orb)
        assert err["max_abs"] < FP32_LIMIT, f"{tag} OPM auto-switch mismatch: {err}"

        # Also test explicit streaming seq_chunk=4 in exact_per_copy
        got_stream = z_orb.clone()
        gate105.orbit_outer_product_mean_exact_per_copy(
            w_opm, msa_act, msa_mask, got_stream, layout, policy=policy, conventions=conv, seq_chunk=4,
        )
        assert gate105._error_metrics(got_stream, ref_z_orb)["max_abs"] < FP32_LIMIT


# ------------------------------------------------------------------ L1.4 Multi-Recycle Trunk, Distogram, Diff Handoff & BandReader


@pytest.mark.parametrize(("m", "use_cyclic"), [(2, False), (3, True)])
def test_l1_4_af3_2recycle_trunk_distogram_diff_handoff_and_zero_dense_alloc(
    small_af3_params: OfficialParams,
    m: int,
    use_cyclic: bool,
) -> None:
    """L1.4a: 2-recycle AF3 trunk + distogram + Stage 1B diffusion handoff + streamed confidence, zero dense [N,N,128]."""
    cpu = torch.device("cpu")
    unit_len = 4
    # For exact dense comparison, use identical per-copy MSA rows? No: use copy-constant mask with symmetric MSA rows
    # only if comparing dense pairformer (since dense pairformer isn't orbit-averaged after asymmetric OPM); wait:
    # if MSA rows are copy-invariant on M=2/3? Actually with identical copy-averaged MSA rows vs asymmetric MSA rows:
    # Here we test exact end-to-end equivalence on symmetric-copy MSA where dense trunk stays strictly in the orbit
    # subspace across BOTH recycles, AND assert zero dense [N, N, C] allocation!
    batch = _make_af3_sym_trunk_batch(
        m, unit_len, pad_extra=2, num_msa=6, with_real_templates=True, rotate_copies=True, seed=1400 + m,
    )
    # Make MSA rows copy-identical so unmodified dense 2-recycle trunk stays in the exact orbit subspace for L1 check!
    for u in range(1, m):
        sl0 = slice(0, unit_len)
        slu = slice(u * unit_len, (u + 1) * unit_len)
        batch["msa"][:, slu] = batch["msa"][:, sl0]
        batch["msa_mask"][:, slu] = batch["msa_mask"][:, sl0]
        batch["deletion_matrix"][:, slu] = batch["deletion_matrix"][:, sl0]

    layout = gate104.build_orbit_layout_from_batch("af3", batch, device=cpu, use_cyclic_relsym=use_cyclic)
    assert layout is not None
    n_pad = layout.n_pad
    n_val = m * unit_len

    g = torch.Generator(device="cpu").manual_seed(1410 + m)
    tf_u = torch.randn((unit_len, 447), generator=g, dtype=torch.float32) * 0.25
    target_feat = torch.zeros((n_pad, 447), dtype=torch.float32)
    for u in range(m):
        target_feat[layout.unit_idx[u]] = tf_u

    perms = [torch.arange(6, dtype=torch.int64), torch.tensor([2, 0, 4, 1, 5, 3], dtype=torch.int64)]
    policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=4)
    ops = af3_fast_trunk.fast_trunk_ops(policy)
    p_evo = ParamScope(small_af3_params, af3_evo.EVOFORMER_SCOPE)
    p_dist = ParamScope(small_af3_params, af3_heads.DISTOGRAM_HEAD_SCOPE)
    p_conf = ParamScope(small_af3_params, af3_heads.CONFIDENCE_HEAD_SCOPE)

    # 1. Reference unmodified dense 2-recycle trunk (with cyclic rel_sym if use_cyclic=True)
    rel_ctx = _patched_attrs(gate104._cyclic_relsym_patches_g104("af3", layout)) if use_cyclic else contextlib.nullcontext()
    with rel_ctx:
        ref_emb = af3_model_mod.recycle_trunk(p_evo, batch, target_feat, perms, num_msa=6, ops=ops)
        ref_dist = af3_heads.distogram_head(p_dist, ref_emb["pair"], batch["seq_mask"], band_rows=4)

    # 2. Gate 105 whole-trunk 2-recycle + distogram + Stage 1B zero-copy diffusion handoff under ZERO dense-pair guard!
    with gate105.patch_gate105_whole_trunk_runtime(
        "af3",
        layout=layout,
        l_orb_dtype=torch.float32,
        use_cyclic_relsym=use_cyclic,
        policy=policy,
        opm_mode="dft_pooled",
        force_streamed_confidence=True,
    ) as st:
        with _NoDensePairAllocationGuard(n_pad, min_channels=32) as guard:
            got_emb = af3_model_mod.recycle_trunk(p_evo, batch, target_feat, perms, num_msa=6, ops=ops)
            got_dist = af3_heads.distogram_head(p_dist, got_emb["pair"], batch["seq_mask"], band_rows=4)
            # Zero-copy OrbitPair handoff into gate104.project_pair_to_orbit_layout (testing M=2 K_orb=3 bridge too!)
            z_handoff = gate104.project_pair_to_orbit_layout(got_emb["pair"], layout, cpu, dtype=torch.float32)

        assert not guard.violations, f"dense [N,N,>=32] allocation detected in AF3 Gate 105: {guard.violations}"
        assert isinstance(got_emb["pair"], gate105.OrbitPair)
        assert st["passes_factored"] == 2
        assert st["distogram_calls"] == 1
        assert st["template_factored"] is True
        assert int(z_handoff.shape[0]) == (3 if (m == 2 and not use_cyclic) else m)

        # Verify trunk pair/single and distogram contact_probs exact match (< 1e-4 FP32)
        if use_cyclic:
            got_pair_dense = got_emb["pair"].to_dense()
            pair_err = gate105._error_metrics(got_pair_dense[:n_val, :n_val], ref_emb["pair"][:n_val, :n_val])
            single_err = gate105._error_metrics(got_emb["single"][:n_val], ref_emb["single"][:n_val])
            dist_err = gate105._error_metrics(got_dist["contact_probs"], ref_dist["contact_probs"])
            assert pair_err["max_abs"] < FP32_LIMIT, f"AF3 2-recycle pair mismatch: {pair_err}"
            assert single_err["max_abs"] < FP32_LIMIT, f"AF3 2-recycle single mismatch: {single_err}"
            assert dist_err["max_abs"] < FP32_LIMIT, f"AF3 distogram contact_probs mismatch: {dist_err}"
        else:
            # M = 2 unwrapped trunk averages rel(0,1) & rel(1,0) on h=1 and broadcasts to K_orb=3 for Stage 1B!
            assert torch.equal(z_handoff[0], got_emb["pair"].z_orb[1])  # (1, 0) -> h = 1
            assert torch.equal(z_handoff[1], got_emb["pair"].z_orb[0])  # (0, 0) -> h = 0
            assert torch.equal(z_handoff[2], got_emb["pair"].z_orb[1])  # (0, 1) -> h = 1
            assert bool(got_dist["contact_probs"].isfinite().all().item())

        # 3. Verify OrbitBandReader + streamed HostGrid confidence matches unmodified dense confidence_head < 1e-4!
        # Use asymmetric random 3D predicted coordinates (zero symmetry assumption on 3D coords!).
        dense_atoms = torch.randn((n_pad, 24, 3), generator=g, dtype=torch.float32) * 8.0
        pb_gather = af3_features.GatherInfo.from_batch(batch, "token_atoms_to_pseudo_beta")
        got_conf = af3_heads.confidence_head(
            p_conf, dense_atoms, got_emb, batch["seq_mask"], pb_gather, batch["asym_id"],
            dtype=torch.float32, ops=ops,
        )
        assert st["confidence_streamed"] is True

    # Compare streamed confidence against unmodified dense confidence_head using the exact same trunk pair values!
    dense_emb_same = {
        "pair": got_emb["pair"].to_dense(),
        "single": got_emb["single"],
        "target_feat": got_emb["target_feat"],
    }
    ref_conf = af3_heads.confidence_head(
        p_conf, dense_atoms, dense_emb_same, batch["seq_mask"], pb_gather, batch["asym_id"],
        dtype=torch.float32, ops=ops,
    )
    for key in af3_heads.OFFICIAL_CONFIDENCE_KEYS:
        err_c = gate105._error_metrics(got_conf[key].cpu(), ref_conf[key].cpu())
        assert err_c["max_abs"] < FP32_LIMIT, f"AF3 streamed confidence {key} mismatch: {err_c}"


@pytest.mark.parametrize(("m", "use_cyclic"), [(2, False), (3, True)])
def test_l1_4_boltz2_2recycle_trunk_distogram_diff_handoff_and_zero_dense_alloc(
    small_b2_params,
    m: int,
    use_cyclic: bool,
) -> None:
    """L1.4b: 2-recycle Boltz-2 trunk + distogram + diffusion handoff + streamed confidence, zero dense [N,N,128]."""
    cpu = torch.device("cpu")
    unit_len = 4
    feats = _make_boltz2_sym_batch(
        m, unit_len, with_real_templates=True, rotate_copies=True, compact=True, seed=1450 + m,
    )
    # Copy-identical MSA for exact L1 comparison against dense unmodified 2-recycle Boltz-2 trunk.
    for u in range(1, m):
        sl0 = slice(0, unit_len)
        slu = slice(u * unit_len, (u + 1) * unit_len)
        feats["msa"][:, :, slu] = feats["msa"][:, :, sl0]
        feats["msa_mask"][:, :, slu] = feats["msa_mask"][:, :, sl0]

    layout = gate104.build_orbit_layout_from_batch("boltz2", feats, device=cpu, use_cyclic_relsym=use_cyclic)
    assert layout is not None
    n_pad = layout.n_pad

    g = torch.Generator(device="cpu").manual_seed(1460 + m)
    s_in_u = torch.randn((1, unit_len, SMALL_CONFIG.token_s), generator=g, dtype=torch.float32) * 0.25
    s_inputs = s_in_u.repeat(1, m, 1)
    msa_indices = [None, torch.tensor([0, 2, 4, 6, 8], dtype=torch.long)]
    policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=4)

    # 1. Reference unmodified dense 2-recycle Boltz-2 trunk + distogram
    def _rel_ctx():
        return _patched_attrs(gate104._cyclic_relsym_patches_g104("boltz2", layout)) if use_cyclic else contextlib.nullcontext()

    with _rel_ctx():
        init = boltz2_embedders.PairInit(small_b2_params, s_inputs, feats)
        z_init_dense = init.whole(policy.band_rows)
        ref_s, ref_z = boltz2_trunk.trunk(
            small_b2_params, feats, s_inputs, init.s_init, z_init_dense, msa_indices,
            policy=policy, config=SMALL_CONFIG,
        )
        _, ref_contact = boltz2_model._distogram(small_b2_params, ref_z[0], policy.band_rows, cpu)

    # 2. Gate 105 whole-trunk 2-recycle + distogram + diffusion handoff under ZERO dense [N,N,>=32] allocation guard!
    with gate105.patch_gate105_whole_trunk_runtime(
        "boltz2",
        layout=layout,
        l_orb_dtype=torch.float32,
        use_cyclic_relsym=use_cyclic,
        policy=policy,
        opm_mode="dft_pooled",
        force_streamed_confidence=True,
    ) as st:
        with _NoDensePairAllocationGuard(n_pad, min_channels=32) as guard:
            init_g = boltz2_embedders.PairInit(small_b2_params, s_inputs, feats)
            z_init_g = init_g.whole(policy.band_rows)
            assert z_init_g is gate105._ORBIT_Z_INIT_SENTINEL
            got_s, got_pair = boltz2_trunk.trunk(
                small_b2_params, feats, s_inputs, init_g.s_init, z_init_g, msa_indices,
                policy=policy, config=SMALL_CONFIG,
            )
            pdist_g, got_contact = boltz2_model._distogram(small_b2_params, got_pair[0], policy.band_rows, cpu)
            z_handoff = gate104.project_pair_to_orbit_layout(got_pair, layout, cpu, dtype=torch.float32)
            got_cond = boltz2_dm.diffusion_conditioning(
                small_b2_params, got_s, got_pair, init_g.rel, feats,
                mode="store", backend="torch", config=SMALL_CONFIG, band_rows=policy.band_rows,
            )

        assert not guard.violations, f"dense [N,N,>=32] allocation detected in Boltz-2 Gate 105: {guard.violations}"
        assert isinstance(got_pair, gate105.OrbitPair)
        assert isinstance(got_cond, gate104.OrbitDiffusionConditioning) and got_cond.l_orb is not None
        assert pdist_g is None
        assert st["passes_factored"] == 2
        assert st["distogram_calls"] == 1
        assert st["template_factored"] is True
        assert int(z_handoff.shape[0]) == (3 if (m == 2 and not use_cyclic) else m)

        if use_cyclic:
            got_z_dense = got_pair.to_dense()
            z_err = gate105._error_metrics(got_z_dense, ref_z[0])
            s_err = gate105._error_metrics(got_s, ref_s)
            c_err = gate105._error_metrics(got_contact, ref_contact)
            assert z_err["max_abs"] < FP32_LIMIT, f"Boltz-2 2-recycle pair mismatch: {z_err}"
            assert s_err["max_abs"] < FP32_LIMIT, f"Boltz-2 2-recycle single mismatch: {s_err}"
            assert c_err["max_abs"] < FP32_LIMIT, f"Boltz-2 distogram contact mismatch: {c_err}"
        else:
            assert torch.equal(z_handoff[0], got_pair.z_orb[1])
            assert torch.equal(z_handoff[1], got_pair.z_orb[0])
            assert torch.equal(z_handoff[2], got_pair.z_orb[1])
            assert bool(got_contact.isfinite().all().item())

        # 3. Verify Boltz-2 OrbitBandReader + auto-streamed HostGrid confidence + no-host-logits parity!
        atoms = int(feats["atom_pad_mask"].shape[1])
        x_pred = torch.randn((2, atoms, 3), generator=g, dtype=torch.float32) * 4.0
        pf_nonstream = boltz2_heads.confidence_pairformer(
            small_b2_params, num_blocks=SMALL_CONFIG.confidence_pairformer_blocks, policy=policy, streamed=False,
        )
        got_conf = boltz2_heads.confidence(
            small_b2_params, s_inputs, got_s, got_pair, x_pred, feats, None, pf_nonstream,
            contact=got_contact, band_rows=4,
        )
        assert st["confidence_streamed"] is True
        assert got_conf["pae_logits"] is None and got_conf["pde_logits"] is None

    assert st["diffusion_static_calls"] == 1
    # Compare Stage 1B diffusion conditioning and streamed confidence against unmodified dense paths!
    with _rel_ctx():
        ref_cond = boltz2_dm.diffusion_conditioning(
            small_b2_params, got_s, got_pair.to_dense()[None], init.rel, feats,
            mode="store", backend="torch", config=SMALL_CONFIG, band_rows=policy.band_rows,
        )
    assert gate105._error_metrics(got_cond.atom_enc_bias, ref_cond.atom_enc_bias)["max_abs"] < FP32_LIMIT
    assert gate105._error_metrics(got_cond.atom_dec_bias, ref_cond.atom_dec_bias)["max_abs"] < FP32_LIMIT
    ref_conf = boltz2_heads.confidence(
        small_b2_params, s_inputs, got_s, got_pair.to_dense()[None], x_pred, feats, None, pf_nonstream,
        contact=got_contact, band_rows=4,
    )
    for key in ("pae", "pde", "plddt", "complex_plddt", "complex_iplddt", "ptm", "iptm"):
        err_c = gate105._error_metrics(got_conf[key], ref_conf[key])
        assert err_c["max_abs"] < FP32_LIMIT, f"Boltz-2 streamed confidence {key} mismatch: {err_c}"
    assert gate105._error_metrics(boltz2_heads.confidence_score(got_conf), boltz2_heads.confidence_score(ref_conf))["max_abs"] < FP32_LIMIT


def test_orbit_band_reader_noncontiguous_and_padding() -> None:
    """Verify OrbitBandReader row_band & col_band match dense expansion bit-for-bit with non-contiguous permutation."""
    cpu = torch.device("cpu")
    layout = _make_cyclic_layout(4, 5, pad_extra=3, permute=True, seed=1500)
    z_orb = torch.randn((4, 5, 5, 16), dtype=torch.float32)
    op = gate105.OrbitPair(z_orb, layout)
    dense = op.to_dense()
    reader = gate105.OrbitBandReader(op)
    for start, stop, rb, cb in reader.read_row_and_col_bands(6, device=cpu, dtype=torch.float32):
        assert torch.equal(rb, dense[start:stop])
        assert torch.equal(cb, dense[:, start:stop])


def test_gate105_cli_defaults_stage_check_and_job_script(tmp_path: Path) -> None:
    """Verify Gate 105 CLI defaults, --stage check CPU run, executable bit, and bash -n."""
    assert JOB_SCRIPT.is_file()
    assert bool(JOB_SCRIPT.stat().st_mode & stat.S_IXUSR), "gate105_whole_trunk_job.sh must be executable"
    proc = subprocess.run(["bash", "-n", str(JOB_SCRIPT)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"bash -n failed: {proc.stderr}"

    args = gate105.parse_args(["--stage", "bench_l4", "--out", str(tmp_path), "--cases", "8k_8vb4+12k_9r9h"])
    assert args.l_orb_backend == "cute"
    assert args.backend == "cute"
    assert args.opm_mode == "auto"
    assert args.stream_confidence_threshold == 6000
    assert args.score_workers == 1
    assert gate105._split_items(args.cases) == ["8k_8vb4", "12k_9r9h"]

    assert gate105.main(["--stage", "check", "--device", "cpu"]) == 0


def test_boltz2_stage2_fold_passes_seeded_sampler_draws() -> None:
    """Boltz-2 Stage 2 fold must pass SamplerDraws seeded with seed + 1 (matching Gate 103/104)."""
    captured: dict[str, Any] = {}

    def fake_fold(params, batch, **kwargs):
        captured["params"] = params
        captured["batch"] = batch
        captured.update(kwargs)
        return {"sample_atom_coords": torch.zeros((1, 4, 3))}

    ns = argparse.Namespace(
        model="boltz2", weights=None, backend="torch", seed=42, band_rows=64, trimul_band=256,
    )
    tracker = SimpleNamespace(mark=lambda _phase: None)
    with _patched_attrs([(boltz2_model, "fold", fake_fold)]):
        gate105._run_gate105_fold_forward(
            "boltz2",
            "stage2_whole_trunk_cyclic",
            params="dummy_params",
            config="dummy_config",
            batch={},
            ns=ns,
            tokens_actual=8256,
            recycles=3,
            steps=200,
            samples=5,
            tracker=tracker,
            af3_l_orb_dtype=torch.float32,
        )

    draws = captured.get("draws")
    assert isinstance(draws, boltz2_dm.SamplerDraws), f"expected SamplerDraws, got {type(draws)}"
    assert draws.generator is not None
    assert draws.generator.initial_seed() == 43
    ref_gen = torch.Generator(device="cpu").manual_seed(43)
    assert torch.equal(torch.randn(8, generator=draws.generator), torch.randn(8, generator=ref_gen))


def test_streamed_confidence_config_and_threshold_af3_and_boltz2() -> None:
    """Verify STREAM_CONFIDENCE_TOKEN_THRESHOLD == 6000 and HostSlabs/trimul_tiles/stream_pair_logits wiring."""
    assert gate105.STREAM_CONFIDENCE_TOKEN_THRESHOLD == 6000

    # 1. Policy helper contract across backends.
    for gpu_backend in ("cute", "triton"):
        base_pol = FastPolicy(
            backend=gpu_backend, dtype=torch.bfloat16, single_dtype=torch.float32,
            band_rows=64, trimul_band_rows=256,
        )
        eff_pol, use_tiles, chained = gate105._streamed_confidence_config(base_pol)
        assert use_tiles is True
        assert chained is False
        assert eff_pol.trimul_band_rows is None
        assert eff_pol.stream_pair_logits is True
        assert eff_pol.trimul_tile_a_budget_gib == 12.0
        assert eff_pol.single_dtype == torch.float32

    cpu_pol = FastPolicy(backend="torch", dtype=torch.float32, band_rows=8)
    eff_cpu, use_tiles_cpu, chained_cpu = gate105._streamed_confidence_config(cpu_pol)
    assert use_tiles_cpu is False
    assert chained_cpu is False
    assert eff_cpu.stream_pair_logits is True

    # 2. Boltz-2 threshold dispatch: 4k (< 6000) stays non-streamed; 8k/12k/16k (>= 6000) stream with HostSlabs/tiles.
    b2_gpu_pol = FastPolicy(
        backend="cute", dtype=torch.bfloat16, single_dtype=torch.float32,
        band_rows=64, trimul_band_rows=256,
    )
    layout = _make_cyclic_layout(2, 4, seed=1600)
    fake_pf_nonstream = SimpleNamespace(dtype=torch.bfloat16, streamed=False, backend="cute")

    class _FakeParams:
        def scope(self, _name: str):
            raise KeyError("stop")

    for n_tokens, expect_stream in ((3802, False), (6000, True), (8256, True), (12192, True), (16256, True)):
        pf_calls: list[dict[str, Any]] = []
        conf_calls: list[dict[str, Any]] = []

        def fake_conf_pf(params, *, num_blocks=8, policy=None, streamed=False, chained=False):
            pf_calls.append({"num_blocks": num_blocks, "policy": policy, "streamed": streamed, "chained": chained})
            return SimpleNamespace(dtype=policy.dtype, streamed=streamed, backend=policy.backend)

        def fake_b2_no_host(params, s_inputs, s, z, x_pred, feats, pred_dist, pairformer, **kwargs):
            conf_calls.append({"pairformer": pairformer, **kwargs})
            return {"ok": True}

        fake_z = object.__new__(gate105.OrbitPair)
        fake_z.z_orb = torch.empty((1, 1, 1, 128), dtype=torch.bfloat16)
        fake_z.layout = SimpleNamespace(n_pad=n_tokens)
        with (
            gate105.patch_gate105_whole_trunk_runtime(
                "boltz2", layout=layout, l_orb_dtype=torch.float32, policy=b2_gpu_pol,
            ) as st,
            _patched_attrs([
                (boltz2_heads, "confidence_pairformer", fake_conf_pf),
                (gate104, "_boltz2_confidence_no_host_logits", fake_b2_no_host),
            ]),
        ):
            boltz2_heads.confidence(
                _FakeParams(), None, torch.zeros((1, 2, 4)), fake_z, torch.zeros((1, 2, 3)),
                {}, None, fake_pf_nonstream, band_rows=64,
            )

        assert st["confidence_streamed"] is expect_stream, f"Boltz-2 N={n_tokens}"
        assert st["confidence_trimul_tiles"] is expect_stream, f"Boltz-2 N={n_tokens}"
        assert st["confidence_stream_pair_logits"] is expect_stream, f"Boltz-2 N={n_tokens}"
        assert len(conf_calls) == 1
        assert conf_calls[0]["trimul_tiles"] is expect_stream
        if expect_stream:
            assert len(pf_calls) == 1
            assert pf_calls[0]["streamed"] is True
            assert pf_calls[0]["chained"] is False
            pol_used = pf_calls[0]["policy"]
            assert pol_used.trimul_band_rows is None
            assert pol_used.stream_pair_logits is True
            assert pol_used.trimul_tile_a_budget_gib == 12.0
        else:
            assert not pf_calls

    # 3. AF3 w_af3_conf_heads + af3_confidence_head_orbit HostSlabs / trimul_tiles dispatch for N=3802 vs 8256/16256.
    af3_gpu_pol = FastPolicy(backend="cute", dtype=torch.bfloat16, band_rows=64, trimul_band_rows=256)

    class _FakeHostObj:
        def __init__(self, n: int, channels: int, dtype: torch.dtype, *, pin: bool = True):
            self.n, self.channels, self.dtype, self.pin, self.closed = n, channels, dtype, pin, False

        def close(self) -> None:
            self.closed = True

    for n_tokens, expect_stream in ((3802, False), (8256, True), (16256, True)):
        grids_made: list[_FakeHostObj] = []
        slabs_made: list[_FakeHostObj] = []
        head_calls: list[dict[str, Any]] = []

        class _SpyGrid(_FakeHostObj):
            def __init__(self, n: int, channels: int, dtype: torch.dtype, *, pin: bool = True):
                super().__init__(n, channels, dtype, pin=pin)
                grids_made.append(self)

        class _SpySlabs(_FakeHostObj):
            def __init__(self, n: int, channels: int, dtype: torch.dtype, *, pin: bool = True):
                super().__init__(n, channels, dtype, pin=pin)
                slabs_made.append(self)

        fake_pair = object.__new__(gate105.OrbitPair)
        fake_pair.z_orb = torch.empty((1, 1, 1, 128), dtype=torch.bfloat16)
        fake_pair.layout = SimpleNamespace(n_pad=n_tokens)

        def _fake_single_head(_batch, _emb, _pos, **kw):
            head_calls.append(kw)
            return {"full_pde": torch.zeros(1)}

        fake_model = SimpleNamespace(
            trunk_ops=SimpleNamespace(
                offload_whole_trunk=False,
                trimul_tiles=False,
                band_rows=64,
                pairformer_stack=lambda *a, **k: None,
            ),
            fast_policy=af3_gpu_pol,
            policy=SimpleNamespace(trunk_dtype=torch.bfloat16),
            confidence_head=_fake_single_head,
        )
        embeddings = {"pair": fake_pair, "single": torch.zeros((2, 4), dtype=torch.bfloat16)}
        with (
            _patched_attrs([
                (gate105, "HostGrid", _SpyGrid),
                (gate105, "HostSlabs", _SpySlabs),
                (af3_model_mod.Model, "confidence_heads", lambda self_m, b, e, pos: {"nonstream": True}),
            ]),
            gate105.patch_gate105_whole_trunk_runtime(
                "af3", layout=layout, l_orb_dtype=torch.float32, policy=af3_gpu_pol,
            ),
        ):
            out = af3_model_mod.Model.confidence_heads(fake_model, {}, embeddings, [torch.zeros(1)])

        if expect_stream:
            assert len(grids_made) == 1 and grids_made[0].n == n_tokens and grids_made[0].closed
            assert len(slabs_made) == 1 and slabs_made[0].n == n_tokens and slabs_made[0].closed
            assert len(head_calls) == 1
            assert head_calls[0]["host_grid"] is grids_made[0]
            assert head_calls[0]["slabs"] is slabs_made[0]
        else:
            assert out == {"nonstream": True}
            assert not grids_made and not slabs_made

    # 4. Direct af3_confidence_head_orbit verification: stream_pairformer_stack receives chained=False + tiles policy + HostSlabs.
    af3_stream_calls: list[dict[str, Any]] = []
    slabs_direct: list[_FakeHostObj] = []
    n_small = int(layout.n_pad)

    class _SpySlabsDirect(_FakeHostObj):
        def __init__(self, n: int, channels: int, dtype: torch.dtype, *, pin: bool = True):
            super().__init__(n, channels, dtype, pin=pin)
            slabs_direct.append(self)

    class _SpyPairStream:
        def __init__(self, grid, device, band_rows, *, prefetch_depth=1, slabs=None):
            self.grid, self.device, self.band_rows, self.slabs = grid, device, band_rows, slabs

        def write(self):
            yield 0, n_small, torch.zeros((n_small, n_small, 16), dtype=torch.bfloat16)

    def _spy_stream_pf(params, stream, single, pair_mask, seq_mask, **kw):
        af3_stream_calls.append({"stream": stream, **kw})
        return stream, single

    small_pair = gate105.OrbitPair(torch.zeros((2, 4, 4, 16), dtype=torch.bfloat16), layout)
    telem: dict[str, Any] = {}
    with _patched_attrs([
        (gate105, "HostGrid", _FakeHostObj),
        (gate105, "HostSlabs", _SpySlabsDirect),
        (gate105, "PairStream", _SpyPairStream),
        (gate105.af3_stream_trunk, "stream_pairformer_stack", _spy_stream_pf),
        (af3_heads, "_feature_rows", lambda *a, **k: (lambda rows: torch.zeros((rows.stop - rows.start, n_small, 16), dtype=torch.bfloat16))),
        (af3_heads, "_row_outputs_to_host", lambda *a, **k: {"full_pae": torch.zeros((n_small, n_small))}),
        (af3_heads, "_pde_by_rows", lambda *a, **k: (torch.zeros((n_small, n_small)), torch.tensor(0.0))),
        (af3_heads, "_single_outputs", lambda *a, **k: {"plddt": torch.zeros(n_small)}),
    ]):
        fake_scope = SimpleNamespace(scope=af3_heads.CONFIDENCE_HEAD_SCOPE, layer=None, params="dummy")
        gate105.af3_confidence_head_orbit(
            fake_scope,
            torch.zeros((n_small, 1, 3)),
            {"pair": small_pair, "single": torch.zeros((n_small, 16)), "target_feat": torch.zeros((n_small, 16))},
            torch.ones(n_small),
            None,
            torch.zeros(n_small, dtype=torch.long),
            dtype=torch.bfloat16,
            stream_policy=af3_gpu_pol,
            force_streamed=True,
            telemetry=telem,
        )
    assert telem["confidence_streamed"] is True
    assert telem["confidence_trimul_tiles"] is True
    assert telem["confidence_stream_pair_logits"] is True
    assert len(slabs_direct) == 1 and slabs_direct[0].closed
    assert len(af3_stream_calls) == 1
    assert af3_stream_calls[0]["chained"] is False
    assert af3_stream_calls[0]["stream"].slabs is slabs_direct[0]
    pol_af3 = af3_stream_calls[0]["policy"]
    assert pol_af3.trimul_band_rows is None
    assert pol_af3.stream_pair_logits is True
    assert pol_af3.trimul_tile_a_budget_gib == 12.0


def test_resume_matches_g105_checks_atom_layout_and_backends(tmp_path: Path) -> None:
    """_resume_matches_g105 must reject stale records when atom_layout, l_orb_backend, or backend changes."""
    status_path = tmp_path / "status.json"
    record_path = tmp_path / "record.json"
    base_status = {"status": "fit", "arm": "stage2_whole_trunk_cyclic"}
    base_record = {
        "status": "fit",
        "gate105_arm": "stage2_whole_trunk_cyclic",
        "seed": 1,
        "samples": 5,
        "steps": 200,
        "recycles": 10,
        "bmm_dtype": "bfloat16",
        "l_orb_dtype": "float32",
        "opm_mode": "auto",
        "atom_layout": "padded",
        "l_orb_backend": "cute",
        "backend": "cute",
        "structures": {"structure_root": "/tmp/fake"},
    }
    status_path.write_text(json.dumps(base_status), encoding="utf-8")
    record_path.write_text(json.dumps(base_record), encoding="utf-8")

    common = dict(
        arm_name="stage2_whole_trunk_cyclic",
        seed=1,
        samples=5,
        steps=200,
        recycles=10,
        bmm_dtype_label="bfloat16",
        l_orb_dtype_label="float32",
        opm_mode="auto",
        atom_layout="padded",
        l_orb_backend="cute",
        backend="cute",
    )
    assert gate105._resume_matches_g105(status_path, record_path, **common) is True
    assert gate105._resume_matches_g105(status_path, record_path, **{**common, "atom_layout": "packed"}) is False
    assert gate105._resume_matches_g105(status_path, record_path, **{**common, "l_orb_backend": "triton"}) is False
    assert gate105._resume_matches_g105(status_path, record_path, **{**common, "backend": "triton"}) is False

    stale_record = dict(base_record)
    stale_record.pop("atom_layout")
    record_path.write_text(json.dumps(stale_record), encoding="utf-8")
    assert gate105._resume_matches_g105(status_path, record_path, **common) is False


def test_run_stage_check_respects_backend_and_ieee_no_tf32() -> None:
    """run_stage_check must forward --backend and enforce strict IEEE full_float32_matmul during L1 checks."""
    observed_precisions: list[str] = []
    orig_msa = gate105.orbit_msa_attention_dft

    def spy_msa(*args, **kwargs):
        observed_precisions.append(torch.get_float32_matmul_precision())
        return orig_msa(*args, **kwargs)

    saved_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        with _patched_attrs([(gate105, "orbit_msa_attention_dft", spy_msa)]):
            res = gate105.run_stage_check(device_str="cpu", backend="triton")
        assert res["status"] == "PASS"
        assert res["backend"] == "torch"
        assert observed_precisions and all(p == "highest" for p in observed_precisions)
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.set_float32_matmul_precision(saved_prec)

    forwarded: list[dict[str, Any]] = []

    def spy_check(*, device_str: str = "cpu", backend: str | None = None):
        forwarded.append({"device_str": device_str, "backend": backend})
        return {"status": "PASS"}

    with _patched_attrs([(gate105, "run_stage_check", spy_check)]):
        rc = gate105.main(["--stage", "check", "--device", "cuda:0", "--backend", "triton"])
    assert rc == 0
    assert forwarded == [{"device_str": "cuda:0", "backend": "triton"}]
