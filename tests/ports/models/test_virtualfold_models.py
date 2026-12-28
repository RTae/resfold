"""End-to-end Pure-CS CPU tests for Layer 5 VirtualFold models (AF3 and Boltz-2).

Verifies:
  - Exactness of ``virtualfold_fold`` (both ``GPU_RES`` and ``force_ooc=True``) against dense exact
    baselines on symmetric ``M=2`` homomers (``A2``), ``M=2`` heteromers (``A2 B2``), and asymmetric
    ``M=1`` bypasses.
  - Zero ``torch.fft`` calls anywhere in AF3 or Boltz-2 VirtualFold paths.
  - Exception-safe pinned host memory cleanup (``active_pinned_bytes() == 0`` on normal return and
    on injected trunk/diffusion failures).
  - Refusal of ``backend="cute"`` on CPU with no silent fallback.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F  # noqa: N812

from src.models.af3 import OfficialAF3Config, PrecisionPolicy
from src.models.af3.features import atom_cross_att_gathers, batch_from_arrays, padded_num_atoms
from src.models.af3.model import Model as AF3Model
from src.models.af3.virtualfold import virtualfold_fold as af3_virtualfold_fold
from src.models.boltz2 import diffusion as boltz2_dm
from src.models.boltz2 import model as boltz2_model
from src.models.boltz2.virtualfold import virtualfold_fold as boltz2_virtualfold_fold
from src.runtime.host_grid import active_pinned_bytes
from src.runtime.policy import FastPolicy
from src.runtime.virtualfold import VirtualFoldConfig
from tests.helpers.boltz2_batch import SMALL_CONFIG as BOLTZ2_SMALL_CONFIG
from tests.helpers.boltz2_batch import small_params as boltz2_small_params
from tests.helpers.boltz2_batch import tiny_batch as boltz2_tiny_batch


def _ban_torch_fft(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail immediately if any ``torch.fft`` routine is invoked during VirtualFold execution."""
    def _forbidden(*args, **kwargs):
        raise AssertionError("torch.fft must never be called in Pure-CS VirtualFold")

    for name in ("fft", "ifft", "rfft", "irfft", "fftn", "ifftn", "rfftn", "irfftn", "hfft", "ihfft"):
        if hasattr(torch.fft, name):
            monkeypatch.setattr(torch.fft, name, _forbidden)


def _af3_symmetric_batch(
    unit_len: int,
    m_copies: int,
    *,
    heteromer: bool = False,
    distinct_sym_ids: bool = False,
    pad_tokens: int = 0,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """Build a copy-symmetric AF3 batch (``A2`` homomer or ``A2 B2`` heteromer)."""
    rng = np.random.default_rng(seed)
    n_valid = unit_len * m_copies
    n_tot = n_valid + pad_tokens
    chain_a_len = unit_len // 2 if heteromer else unit_len
    chains_per_copy = 2 if heteromer else 1

    # Single asymmetric unit (repeated verbatim across all m_copies).
    unit_atom_counts = [min(10, 5 + (r % 5)) for r in range(unit_len)]
    unit_mask = np.zeros((unit_len, 24), dtype=bool)
    unit_ref_pos = np.zeros((unit_len, 24, 3), dtype=np.float32)
    unit_ref_elem = np.zeros((unit_len, 24), dtype=np.int64)
    unit_ref_charge = np.zeros((unit_len, 24), dtype=np.float32)
    unit_ref_chars = np.zeros((unit_len, 24, 4), dtype=np.int64)
    for r, cnt in enumerate(unit_atom_counts):
        unit_mask[r, :cnt] = True
        unit_ref_pos[r, :cnt] = rng.standard_normal((cnt, 3)).astype(np.float32) * 2.5
        unit_ref_elem[r, :cnt] = rng.integers(1, 16, size=cnt)
        unit_ref_charge[r, :cnt] = rng.standard_normal(cnt).astype(np.float32) * 0.2
        unit_ref_chars[r, :cnt] = rng.integers(0, 64, size=(cnt, 4))

    unit_aatype = rng.integers(0, 20, size=unit_len, dtype=np.int64)
    unit_profile = rng.random((unit_len, 31)).astype(np.float32)
    unit_del_mean = rng.random(unit_len).astype(np.float32)
    msa_rows = 4
    unit_msa = rng.integers(0, 21, size=(msa_rows, unit_len), dtype=np.int8)
    unit_msa_mask = np.ones((msa_rows, unit_len), dtype=bool)
    unit_msa_mask[-1] = False
    unit_msa[-1] = 0
    unit_del = rng.integers(0, 3, size=(msa_rows, unit_len), dtype=np.int8) * unit_msa_mask.astype(np.int8)
    unit_tmpl_aa = rng.integers(0, 20, size=(2, unit_len), dtype=np.int64)
    unit_tmpl_pos = rng.standard_normal((2, unit_len, 24, 3)).astype(np.float32) * 3.0
    unit_tmpl_mask = np.zeros((2, unit_len, 24), dtype=bool)
    unit_tmpl_mask[0, :, :4] = True

    chain_rows, res_rows, name_rows = [], [], []
    asym_id = np.zeros(n_tot, dtype=np.int64)
    entity_id = np.zeros(n_tot, dtype=np.int64)
    sym_id = np.zeros(n_tot, dtype=np.int64)
    residue_index = np.zeros(n_tot, dtype=np.int64)
    ref_space_uid = np.zeros((n_tot, 24), dtype=np.int64)

    for c_idx in range(m_copies):
        base = c_idx * unit_len
        for r in range(unit_len):
            t = base + r
            is_b = heteromer and (r >= chain_a_len)
            local_chain_idx = 1 if is_b else 0
            local_res = (r - chain_a_len + 1) if is_b else (r + 1)
            asym_val = c_idx * chains_per_copy + local_chain_idx + 1
            asym_id[t] = asym_val
            entity_id[t] = local_chain_idx + 1
            sym_id[t] = (c_idx + 1) if distinct_sym_ids else 1
            residue_index[t] = local_res
            chain_label = chr(ord("A") + asym_val - 1)
            cnt = unit_atom_counts[r]
            chain_rows.append([chain_label] * 24)
            res_rows.append([local_res] * 24)
            name_rows.append([f"X{a}" for a in range(cnt)] + [""] * (24 - cnt))
            ref_space_uid[t, :cnt] = asym_val * 1000 + local_res

    for p in range(pad_tokens):
        chain_rows.append([""] * 24)
        res_rows.append([0] * 24)
        name_rows.append([""] * 24)

    chain_arr = np.array(chain_rows)
    res_arr = np.array(res_rows)
    name_arr = np.array(name_rows)
    num_atoms = padded_num_atoms(n_tot)
    gathers = atom_cross_att_gathers(chain_arr, res_arr, name_arr, num_tokens=n_tot, num_atoms=num_atoms)

    def _tile_valid(arr: np.ndarray, axis: int = 0) -> np.ndarray:
        tiled = np.concatenate([arr] * m_copies, axis=axis)
        if pad_tokens == 0:
            return tiled
        pad_shape = list(tiled.shape)
        pad_shape[axis] = pad_tokens
        return np.concatenate([tiled, np.zeros(pad_shape, dtype=tiled.dtype)], axis=axis)

    mask = _tile_valid(unit_mask, axis=0)
    seq_mask = np.zeros(n_tot, dtype=bool)
    seq_mask[:n_valid] = True
    token_index = np.zeros(n_tot, dtype=np.int64)
    token_index[:n_valid] = np.arange(1, n_valid + 1, dtype=np.int64)

    arrays = {
        "ref_pos": _tile_valid(unit_ref_pos, axis=0),
        "ref_mask": mask,
        "ref_element": _tile_valid(unit_ref_elem, axis=0),
        "ref_charge": _tile_valid(unit_ref_charge, axis=0),
        "ref_atom_name_chars": _tile_valid(unit_ref_chars, axis=0),
        "ref_space_uid": ref_space_uid,
        "pred_dense_atom_mask": mask,
        "aatype": _tile_valid(unit_aatype, axis=0),
        "profile": _tile_valid(unit_profile, axis=0),
        "deletion_mean": _tile_valid(unit_del_mean, axis=0),
        "token_index": token_index,
        "residue_index": residue_index,
        "asym_id": asym_id,
        "entity_id": entity_id,
        "sym_id": sym_id,
        "seq_mask": seq_mask,
        "msa": _tile_valid(unit_msa, axis=1),
        "msa_mask": _tile_valid(unit_msa_mask, axis=1),
        "deletion_matrix": _tile_valid(unit_del, axis=1),
        "template_aatype": _tile_valid(unit_tmpl_aa, axis=1),
        "template_atom_positions": _tile_valid(unit_tmpl_pos, axis=1),
        "template_atom_mask": _tile_valid(unit_tmpl_mask, axis=1),
        "token_atoms_to_pseudo_beta:gather_idxs": np.arange(n_tot, dtype=np.int64) * 24 + 1,
        "token_atoms_to_pseudo_beta:gather_mask": seq_mask.copy(),
        "token_atoms_to_pseudo_beta:input_shape": np.asarray([n_tot, 24], dtype=np.int64),
        "tokens_to_polymer_ligand_bonds:gather_idxs": np.zeros((1, 2), dtype=np.int64),
        "tokens_to_polymer_ligand_bonds:gather_mask": np.zeros((1, 2), dtype=bool),
        "tokens_to_ligand_ligand_bonds:gather_idxs": np.zeros((1, 2), dtype=np.int64),
        "tokens_to_ligand_ligand_bonds:gather_mask": np.zeros((1, 2), dtype=bool),
        "seq_length": np.asarray(n_valid, dtype=np.int64),
        "frames_mask": seq_mask.copy(),
    }
    batch = batch_from_arrays(arrays)
    batch.update(gathers.as_batch())
    return batch


def _boltz2_symmetric_batch(
    unit_len: int,
    m_copies: int,
    *,
    heteromer: bool = False,
    distinct_sym_ids: bool = False,
    atoms_per_token: int = 5,
    msa_rows: int = 4,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """Build a copy-symmetric Boltz-2 batch (``A2`` homomer or ``A2 B2`` heteromer)."""
    g = torch.Generator().manual_seed(seed)
    n = unit_len * m_copies
    real_atoms = n * atoms_per_token
    atoms = -(-real_atoms // 32) * 32
    chain_a_len = unit_len // 2 if heteromer else unit_len
    chains_per_copy = 2 if heteromer else 1

    unit_res_type = F.one_hot(torch.randint(2, 22, (1, unit_len), generator=g), 33)
    unit_msa = torch.randint(0, 22, (1, msa_rows, unit_len), generator=g)
    unit_ref_pos = torch.randn(1, unit_len * atoms_per_token, 3, generator=g)
    unit_ref_elem = F.one_hot(torch.randint(1, 10, (1, unit_len * atoms_per_token), generator=g), 128)
    unit_ref_chars = F.one_hot(torch.randint(0, 64, (1, unit_len * atoms_per_token, 4), generator=g), 64)

    asym_id = torch.zeros(1, n, dtype=torch.long)
    entity_id = torch.zeros(1, n, dtype=torch.long)
    sym_id = torch.zeros(1, n, dtype=torch.long)
    residue_index = torch.zeros(1, n, dtype=torch.long)
    for c_idx in range(m_copies):
        base = c_idx * unit_len
        for r in range(unit_len):
            t = base + r
            is_b = heteromer and (r >= chain_a_len)
            local_chain_idx = 1 if is_b else 0
            local_res = (r - chain_a_len) if is_b else r
            asym_id[0, t] = c_idx * chains_per_copy + local_chain_idx
            entity_id[0, t] = local_chain_idx
            sym_id[0, t] = c_idx if distinct_sym_ids else 0
            residue_index[0, t] = local_res

    token_of_atom = torch.arange(real_atoms) // atoms_per_token
    atom_to_token = torch.zeros(1, atoms, n, dtype=torch.long)
    atom_to_token[0, torch.arange(real_atoms), token_of_atom] = 1
    atom_mask = torch.zeros(1, atoms)
    atom_mask[0, :real_atoms] = 1.0
    rep = torch.zeros(1, n, atoms, dtype=torch.long)
    rep[0, torch.arange(n), torch.arange(n) * atoms_per_token + 1] = 1
    first = torch.arange(n) * atoms_per_token

    ref_pos = torch.zeros(1, atoms, 3)
    ref_pos[:, :real_atoms] = unit_ref_pos.repeat(1, m_copies, 1)
    ref_elem = torch.zeros(1, atoms, 128, dtype=torch.long)
    ref_elem[:, :real_atoms] = unit_ref_elem.repeat(1, m_copies, 1)
    ref_chars = torch.zeros(1, atoms, 4, 64, dtype=torch.long)
    ref_chars[:, :real_atoms] = unit_ref_chars.repeat(1, m_copies, 1, 1)
    zeros_t = torch.zeros(1, 1, n)

    return {
        "token_index": torch.arange(n)[None],
        "residue_index": residue_index,
        "asym_id": asym_id,
        "entity_id": entity_id,
        "sym_id": sym_id,
        "mol_type": torch.zeros(1, n, dtype=torch.long),
        "res_type": unit_res_type.repeat(1, m_copies, 1),
        "token_bonds": torch.zeros(1, n, n, 1),
        "type_bonds": torch.zeros(1, n, n, dtype=torch.long),
        "token_pad_mask": torch.ones(1, n),
        "contact_conditioning": F.one_hot(torch.zeros(1, n, n, dtype=torch.long), 5),
        "contact_threshold": torch.zeros(1, n, n),
        "contact_pair_index": torch.zeros(1, 2, 0, dtype=torch.long),
        "method_feature": torch.zeros(1, n, dtype=torch.long),
        "modified": torch.zeros(1, n, dtype=torch.long),
        "cyclic_period": torch.zeros(1, n),
        "ref_pos": ref_pos,
        "ref_charge": torch.zeros(1, atoms),
        "ref_element": ref_elem,
        "ref_atom_name_chars": ref_chars,
        "ref_space_uid": torch.cat([token_of_atom, torch.full((atoms - real_atoms,), n)])[None],
        "atom_pad_mask": atom_mask,
        "atom_to_token": atom_to_token,
        "token_to_rep_atom": rep,
        "frames_idx": torch.stack([first, first + 1, first + 2], -1)[None, None],
        "msa": unit_msa.repeat(1, 1, m_copies),
        "msa_paired": torch.zeros(1, msa_rows, n),
        "deletion_value": torch.zeros(1, msa_rows, n),
        "has_deletion": torch.zeros(1, msa_rows, n, dtype=torch.bool),
        "deletion_mean": torch.zeros(1, n),
        "profile": torch.full((1, n, 33), 1 / 33),
        "msa_mask": torch.ones(1, msa_rows, n, dtype=torch.long),
        "template_restype": torch.zeros(1, 1, n, 33, dtype=torch.long),
        "template_frame_rot": torch.eye(3).expand(1, 1, n, 3, 3).clone(),
        "template_frame_t": torch.zeros(1, 1, n, 3),
        "template_cb": torch.zeros(1, 1, n, 3),
        "template_ca": torch.zeros(1, 1, n, 3),
        "template_mask_cb": zeros_t,
        "template_mask_frame": zeros_t,
        "template_mask": zeros_t,
        "visibility_ids": zeros_t,
    }


def _assert_vf_telemetry(
    tel: dict,
    *,
    expected_m: int,
    expected_unit_len: int,
    expected_layout_mode: str,
    expected_bypassed: bool,
    force_ooc: bool,
) -> None:
    assert tel["m_copies"] == expected_m
    assert tel["unit_len"] == expected_unit_len
    assert tel["layout_mode"] == expected_layout_mode
    assert tel["bypassed_m1"] is expected_bypassed
    assert tel["pure_cs"] is True
    assert tel["trimul_engine"] == ("dense_bypass" if expected_bypassed else "ring_window")
    assert tel["msa_engine"] == ("dense_bypass" if expected_bypassed else "spatial")
    assert tel["opm_mode"] == ("dense_bypass" if expected_bypassed else "exact_per_copy")
    assert tel["active_pinned_bytes_after"] == 0
    if not expected_bypassed:
        expected_tier = "STREAM" if force_ooc else "GPU_RES"
        assert tel["trunk_tier"] == expected_tier
        assert tel["diffusion_tier"] == expected_tier
        assert tel["confidence_tier"] == expected_tier
        assert tel["l_orb_offloaded"] is force_ooc


# ------------------------------------------------------------------ AF3 End-to-End Tests


@pytest.mark.parametrize("heteromer", [False, True], ids=["A2_homomer", "A2B2_heteromer"])
@pytest.mark.parametrize("force_ooc", [False, True], ids=["gpu_res", "force_ooc"])
def test_af3_virtualfold_symmetric_matches_dense(random_af3_params, monkeypatch, heteromer, force_ooc):
    _ban_torch_fft(monkeypatch)
    unit_len = 6 if heteromer else 4
    batch = _af3_symmetric_batch(unit_len, m_copies=2, heteromer=heteromer, distinct_sym_ids=False, seed=7)
    config = OfficialAF3Config(num_msa=4)

    # Exact FP32 reference vs VirtualFold FP32
    ref_policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=16, trimul_band_rows=16)
    ref_model = AF3Model(random_af3_params, config, PrecisionPolicy("fp32"), fast_policy=ref_policy)
    ref_out = ref_model(
        batch,
        num_recycles=0,
        generator=torch.Generator().manual_seed(13),
        sampling={
            "num_steps": 3,
            "num_samples": 1,
            "attention_backend": "torch",
            "token_bias_projection": "triton",
            "band_rows": 16,
            "cache_dtype": torch.float32,
        },
    )

    phases: list[str] = []
    cfg_fp32 = VirtualFoldConfig(
        backend="torch",
        pair_dtype=torch.float32,
        l_orb_dtype=torch.float32,
        band_rows=16,
        trimul_band_rows=16,
        ooc_row_band=4,
        force_ooc=force_ooc,
    )
    vf_fp32 = af3_virtualfold_fold(
        random_af3_params,
        batch,
        cfg_fp32,
        config=config,
        num_recycles=0,
        num_samples=1,
        steps=3,
        generator=torch.Generator().manual_seed(13),
        on_phase=phases.append,
    )
    assert active_pinned_bytes() == 0
    assert phases == ["trunk", "diffusion", "heads"]
    _assert_vf_telemetry(
        vf_fp32["virtualfold_telemetry"],
        expected_m=2,
        expected_unit_len=unit_len,
        expected_layout_mode="pure_am",
        expected_bypassed=False,
        force_ooc=force_ooc,
    )

    mask = batch["pred_dense_atom_mask"][None, :, :, None]
    ref_xyz = ref_out["diffusion_samples"]["atom_positions"] * mask
    vf_xyz = vf_fp32["diffusion_samples"]["atom_positions"] * mask
    assert vf_xyz.isfinite().all()
    assert (vf_xyz - ref_xyz).abs().max().item() < 5e-3
    assert (vf_fp32["distogram"]["contact_probs"] - ref_out["distogram"]["contact_probs"]).abs().max().item() < 5e-3
    assert (vf_fp32["predicted_lddt"] - ref_out["predicted_lddt"]).abs().max().item() < 5e-2

    # Production BF16 run
    cfg_bf16 = VirtualFoldConfig(
        backend="torch",
        pair_dtype=torch.bfloat16,
        l_orb_dtype=torch.bfloat16,
        band_rows=16,
        trimul_band_rows=16,
        ooc_row_band=4,
        force_ooc=force_ooc,
    )
    vf_bf16 = af3_virtualfold_fold(
        random_af3_params,
        batch,
        cfg_bf16,
        config=config,
        num_recycles=0,
        num_samples=1,
        steps=3,
        generator=torch.Generator().manual_seed(13),
    )
    assert active_pinned_bytes() == 0
    assert vf_bf16["diffusion_samples"]["atom_positions"].isfinite().all()
    assert vf_bf16["predicted_lddt"].isfinite().all()
    assert vf_bf16["distogram"]["contact_probs"].isfinite().all()


def test_af3_virtualfold_distinct_sym_ids_gpu_res_matches_force_ooc(random_af3_params, monkeypatch):
    _ban_torch_fft(monkeypatch)
    batch = _af3_symmetric_batch(6, m_copies=2, heteromer=True, distinct_sym_ids=True, seed=19)
    config = OfficialAF3Config(num_msa=4)

    out_gpu = af3_virtualfold_fold(
        random_af3_params,
        batch,
        VirtualFoldConfig(
            backend="torch",
            pair_dtype=torch.bfloat16,
            l_orb_dtype=torch.bfloat16,
            band_rows=16,
            trimul_band_rows=16,
            ooc_row_band=4,
            force_ooc=False,
        ),
        config=config,
        num_recycles=0,
        num_samples=1,
        steps=3,
        generator=torch.Generator().manual_seed(21),
    )
    out_ooc = af3_virtualfold_fold(
        random_af3_params,
        batch,
        VirtualFoldConfig(
            backend="torch",
            pair_dtype=torch.bfloat16,
            l_orb_dtype=torch.bfloat16,
            band_rows=16,
            trimul_band_rows=16,
            ooc_row_band=4,
            force_ooc=True,
        ),
        config=config,
        num_recycles=0,
        num_samples=1,
        steps=3,
        generator=torch.Generator().manual_seed(21),
    )
    assert active_pinned_bytes() == 0
    mask = batch["pred_dense_atom_mask"][None, :, :, None]
    diff = (
        (out_gpu["diffusion_samples"]["atom_positions"] - out_ooc["diffusion_samples"]["atom_positions"]) * mask
    ).abs().max().item()
    assert diff < 1e-3
    assert out_gpu["virtualfold_telemetry"]["l_orb_offloaded"] is False
    assert out_ooc["virtualfold_telemetry"]["l_orb_offloaded"] is True


@pytest.mark.parametrize("force_ooc", [False, True], ids=["gpu_res", "force_ooc"])
def test_af3_virtualfold_m1_asymmetric_bypass_exact(random_af3_params, monkeypatch, force_ooc):
    _ban_torch_fft(monkeypatch)
    batch = _af3_symmetric_batch(6, m_copies=1, heteromer=True, distinct_sym_ids=False, seed=31)
    config = OfficialAF3Config(num_msa=4)

    ref_policy = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=16, trimul_band_rows=16)
    ref_model = AF3Model(random_af3_params, config, PrecisionPolicy("official"), fast_policy=ref_policy)
    ref_out = ref_model(
        batch,
        num_recycles=0,
        generator=torch.Generator().manual_seed(33),
        sampling={
            "num_steps": 3,
            "num_samples": 1,
            "attention_backend": "torch",
            "token_bias_projection": "triton",
            "band_rows": 16,
            "cache_dtype": torch.bfloat16,
        },
    )

    phases: list[str] = []
    vf_out = af3_virtualfold_fold(
        random_af3_params,
        batch,
        VirtualFoldConfig(
            backend="torch",
            pair_dtype=torch.bfloat16,
            l_orb_dtype=torch.bfloat16,
            band_rows=16,
            trimul_band_rows=16,
            force_ooc=force_ooc,
        ),
        config=config,
        num_recycles=0,
        num_samples=1,
        steps=3,
        generator=torch.Generator().manual_seed(33),
        on_phase=phases.append,
    )
    assert active_pinned_bytes() == 0
    assert phases == ["trunk", "diffusion", "heads"]
    _assert_vf_telemetry(
        vf_out["virtualfold_telemetry"],
        expected_m=1,
        expected_unit_len=6,
        expected_layout_mode="dense_m1",
        expected_bypassed=True,
        force_ooc=force_ooc,
    )
    mask = batch["pred_dense_atom_mask"][None, :, :, None]
    ref_xyz = ref_out["diffusion_samples"]["atom_positions"] * mask
    vf_xyz = vf_out["diffusion_samples"]["atom_positions"] * mask
    assert (vf_xyz - ref_xyz).abs().max().item() < 1e-4


# ------------------------------------------------------------------ Boltz-2 End-to-End Tests


@pytest.mark.parametrize("heteromer", [False, True], ids=["A2_homomer", "A2B2_heteromer"])
@pytest.mark.parametrize("force_ooc", [False, True], ids=["gpu_res", "force_ooc"])
def test_boltz2_virtualfold_symmetric_matches_dense(monkeypatch, heteromer, force_ooc):
    _ban_torch_fft(monkeypatch)
    params = boltz2_small_params(seed=3)
    unit_len = 6 if heteromer else 4
    feats = _boltz2_symmetric_batch(unit_len, m_copies=2, heteromer=heteromer, distinct_sym_ids=False, seed=11)

    # Exact FP32 reference vs VirtualFold FP32
    ref_prec_fp32 = boltz2_model.Boltz2Precision("fp32", "torch", band_rows=16, trimul_band_rows=16)
    ref_out = boltz2_model.fold(
        params,
        feats,
        recycling_steps=0,
        sampling_steps=3,
        samples=1,
        msa_indices=None,
        draws=boltz2_dm.SamplerDraws(generator=torch.Generator().manual_seed(17)),
        precision=ref_prec_fp32,
        config=BOLTZ2_SMALL_CONFIG,
    )

    phases: list[str] = []
    cfg_fp32 = VirtualFoldConfig(
        backend="torch",
        pair_dtype=torch.float32,
        l_orb_dtype=torch.float32,
        band_rows=16,
        trimul_band_rows=16,
        ooc_row_band=4,
        force_ooc=force_ooc,
    )
    vf_fp32 = boltz2_virtualfold_fold(
        params,
        feats,
        cfg_fp32,
        config=BOLTZ2_SMALL_CONFIG,
        recycling_steps=0,
        sampling_steps=3,
        samples=1,
        msa_indices=None,
        draws=boltz2_dm.SamplerDraws(generator=torch.Generator().manual_seed(17)),
        phase_hook=phases.append,
    )
    assert active_pinned_bytes() == 0
    assert phases == ["embedding", "trunk", "diffusion", "confidence"]
    _assert_vf_telemetry(
        vf_fp32["virtualfold_telemetry"],
        expected_m=2,
        expected_unit_len=unit_len,
        expected_layout_mode="pure_am",
        expected_bypassed=False,
        force_ooc=force_ooc,
    )

    atom_mask = feats["atom_pad_mask"][:, :, None].bool()
    assert vf_fp32["sample_atom_coords"].isfinite().all()
    torch.testing.assert_close(
        vf_fp32["sample_atom_coords"] * atom_mask,
        ref_out["sample_atom_coords"] * atom_mask,
        atol=5e-3,
        rtol=1e-4,
    )
    assert vf_fp32["pdistogram"] is not None
    torch.testing.assert_close(vf_fp32["pdistogram"], ref_out["pdistogram"], atol=5e-3, rtol=1e-4)
    torch.testing.assert_close(vf_fp32["plddt"], ref_out["plddt"], atol=5e-3, rtol=1e-4)

    # Production BF16 run
    cfg_bf16 = VirtualFoldConfig(
        backend="torch",
        pair_dtype=torch.bfloat16,
        l_orb_dtype=torch.bfloat16,
        band_rows=16,
        trimul_band_rows=16,
        ooc_row_band=4,
        force_ooc=force_ooc,
    )
    vf_bf16 = boltz2_virtualfold_fold(
        params,
        feats,
        cfg_bf16,
        config=BOLTZ2_SMALL_CONFIG,
        recycling_steps=0,
        sampling_steps=3,
        samples=1,
        msa_indices=None,
        draws=boltz2_dm.SamplerDraws(generator=torch.Generator().manual_seed(17)),
    )
    assert active_pinned_bytes() == 0
    for key in ("sample_atom_coords", "pdistogram", "plddt", "confidence_score"):
        assert vf_bf16[key].isfinite().all()


def test_boltz2_virtualfold_distinct_sym_ids_gpu_res_matches_force_ooc(monkeypatch):
    _ban_torch_fft(monkeypatch)
    params = boltz2_small_params(seed=5)
    feats = _boltz2_symmetric_batch(6, m_copies=2, heteromer=True, distinct_sym_ids=True, seed=23)

    out_gpu = boltz2_virtualfold_fold(
        params,
        feats,
        VirtualFoldConfig(
            backend="torch",
            pair_dtype=torch.bfloat16,
            l_orb_dtype=torch.bfloat16,
            band_rows=16,
            trimul_band_rows=16,
            ooc_row_band=4,
            force_ooc=False,
        ),
        config=BOLTZ2_SMALL_CONFIG,
        recycling_steps=0,
        sampling_steps=3,
        samples=1,
        msa_indices=None,
        draws=boltz2_dm.SamplerDraws(generator=torch.Generator().manual_seed(29)),
    )
    out_ooc = boltz2_virtualfold_fold(
        params,
        feats,
        VirtualFoldConfig(
            backend="torch",
            pair_dtype=torch.bfloat16,
            l_orb_dtype=torch.bfloat16,
            band_rows=16,
            trimul_band_rows=16,
            ooc_row_band=4,
            force_ooc=True,
        ),
        config=BOLTZ2_SMALL_CONFIG,
        recycling_steps=0,
        sampling_steps=3,
        samples=1,
        msa_indices=None,
        draws=boltz2_dm.SamplerDraws(generator=torch.Generator().manual_seed(29)),
    )
    assert active_pinned_bytes() == 0
    atom_mask = feats["atom_pad_mask"][:, :, None].bool()
    diff = ((out_gpu["sample_atom_coords"] - out_ooc["sample_atom_coords"]) * atom_mask).abs().max().item()
    assert diff < 1e-3
    assert out_gpu["virtualfold_telemetry"]["l_orb_offloaded"] is False
    assert out_ooc["virtualfold_telemetry"]["l_orb_offloaded"] is True


@pytest.mark.parametrize("force_ooc", [False, True], ids=["gpu_res", "force_ooc"])
def test_boltz2_virtualfold_m1_asymmetric_bypass_exact(monkeypatch, force_ooc):
    _ban_torch_fft(monkeypatch)
    params = boltz2_small_params(seed=9)
    feats = boltz2_tiny_batch(tokens=6, seed=9)

    ref_prec = boltz2_model.Boltz2Precision("native", "torch", band_rows=16, trimul_band_rows=16)
    ref_out = boltz2_model.fold(
        params,
        feats,
        recycling_steps=0,
        sampling_steps=3,
        samples=1,
        msa_indices=None,
        draws=boltz2_dm.SamplerDraws(generator=torch.Generator().manual_seed(41)),
        precision=ref_prec,
        config=BOLTZ2_SMALL_CONFIG,
    )

    phases: list[str] = []
    vf_out = boltz2_virtualfold_fold(
        params,
        feats,
        VirtualFoldConfig(
            backend="torch",
            pair_dtype=torch.bfloat16,
            l_orb_dtype=torch.bfloat16,
            band_rows=16,
            trimul_band_rows=16,
            force_ooc=force_ooc,
        ),
        config=BOLTZ2_SMALL_CONFIG,
        recycling_steps=0,
        sampling_steps=3,
        samples=1,
        msa_indices=None,
        draws=boltz2_dm.SamplerDraws(generator=torch.Generator().manual_seed(41)),
        phase_hook=phases.append,
    )
    assert active_pinned_bytes() == 0
    assert phases == ["embedding", "trunk", "diffusion", "confidence"]
    _assert_vf_telemetry(
        vf_out["virtualfold_telemetry"],
        expected_m=1,
        expected_unit_len=6,
        expected_layout_mode="dense_m1",
        expected_bypassed=True,
        force_ooc=force_ooc,
    )
    atom_mask = feats["atom_pad_mask"][:, :, None].bool()
    diff = ((vf_out["sample_atom_coords"] - ref_out["sample_atom_coords"]) * atom_mask).abs().max().item()
    assert diff < 1e-4


# ------------------------------------------------------------------ Safety & Refusal Tests


@pytest.mark.parametrize("inject_stage", ["trunk", "diffusion"])
def test_virtualfold_exception_safe_pinned_cleanup(random_af3_params, monkeypatch, inject_stage):
    from src.models.af3 import virtualfold as af3_vf_mod
    from src.models.boltz2 import virtualfold as b2_vf_mod

    _ban_torch_fft(monkeypatch)
    def _boom(*args, **kwargs):
        raise RuntimeError(f"injected {inject_stage} failure")

    if inject_stage == "trunk":
        monkeypatch.setattr(af3_vf_mod, "virtual_pairformer_stack", _boom)
        monkeypatch.setattr(b2_vf_mod, "virtual_pairformer_stack", _boom)
    else:
        monkeypatch.setattr(af3_vf_mod, "offset_bias_attention", _boom)
        monkeypatch.setattr(b2_vf_mod, "offset_bias_attention", _boom)

    cfg = VirtualFoldConfig(
        backend="torch",
        pair_dtype=torch.bfloat16,
        l_orb_dtype=torch.bfloat16,
        band_rows=16,
        trimul_band_rows=16,
        ooc_row_band=4,
        force_ooc=True,
    )

    af3_batch = _af3_symmetric_batch(4, m_copies=2, heteromer=False, seed=3)
    with pytest.raises(RuntimeError, match=f"injected {inject_stage} failure"):
        af3_virtualfold_fold(
            random_af3_params,
            af3_batch,
            cfg,
            config=OfficialAF3Config(num_msa=4),
            num_recycles=0,
            num_samples=1,
            steps=3,
            generator=torch.Generator().manual_seed(5),
        )
    assert active_pinned_bytes() == 0

    b2_params = boltz2_small_params(seed=3)
    b2_feats = _boltz2_symmetric_batch(4, m_copies=2, heteromer=False, seed=3)
    with pytest.raises(RuntimeError, match=f"injected {inject_stage} failure"):
        boltz2_virtualfold_fold(
            b2_params,
            b2_feats,
            cfg,
            config=BOLTZ2_SMALL_CONFIG,
            recycling_steps=0,
            sampling_steps=3,
            samples=1,
            msa_indices=None,
            draws=boltz2_dm.SamplerDraws(generator=torch.Generator().manual_seed(5)),
        )
    assert active_pinned_bytes() == 0


def test_virtualfold_cute_backend_refuses_cpu_no_silent_fallback(random_af3_params):
    cfg = VirtualFoldConfig(backend="cute", pair_dtype=torch.bfloat16, l_orb_dtype=torch.bfloat16)
    af3_batch = _af3_symmetric_batch(4, m_copies=2, heteromer=False, seed=1)
    with pytest.raises(RuntimeError, match="CUDA|cute"):
        af3_virtualfold_fold(
            random_af3_params,
            af3_batch,
            cfg,
            config=OfficialAF3Config(num_msa=4),
            num_recycles=0,
            num_samples=1,
            steps=2,
            generator=torch.Generator().manual_seed(1),
        )

    b2_params = boltz2_small_params(seed=1)
    b2_feats = _boltz2_symmetric_batch(4, m_copies=2, heteromer=False, seed=1)
    with pytest.raises(RuntimeError, match="CUDA|cute"):
        boltz2_virtualfold_fold(
            b2_params,
            b2_feats,
            cfg,
            config=BOLTZ2_SMALL_CONFIG,
            recycling_steps=0,
            sampling_steps=2,
            samples=1,
            msa_indices=None,
            draws=boltz2_dm.SamplerDraws(generator=torch.Generator().manual_seed(1)),
        )


def test_virtualfold_cuda_triton_without_explicit_l_orb_backend_refuses():
    """Blocker 1: CUDA + backend='triton' with l_orb_backend=None must never silently fall back to PyTorch."""
    from src.models.af3 import virtualfold as af3_vf_mod
    from src.models.boltz2 import virtualfold as b2_vf_mod

    cuda_dev = torch.device("cuda", 0)
    cfg_implicit = VirtualFoldConfig(backend="triton", l_orb_backend=None)
    for mod in (af3_vf_mod, b2_vf_mod):
        with pytest.raises(RuntimeError, match="no silent fallback"):
            mod._resolve_backends(cfg_implicit, cuda_dev)

    # Explicit opt-in l_orb_backend='torch' is respected and recorded cleanly.
    cfg_explicit = VirtualFoldConfig(backend="triton", l_orb_backend="torch")
    for mod in (af3_vf_mod, b2_vf_mod):
        assert mod._resolve_backends(cfg_explicit, cuda_dev) == ("triton", "torch")


@pytest.mark.parametrize("force_ooc", [False, True], ids=["gpu_res", "force_ooc"])
def test_boltz2_virtualfold_templates_match_dense(monkeypatch, force_ooc):
    """Blocker 2: banded Boltz-2 templates in GPU_RES and STREAM match dense Boltz-2 templates."""
    _ban_torch_fft(monkeypatch)
    params = boltz2_small_params(seed=13)
    unit_len, m_copies = 4, 2
    feats = _boltz2_symmetric_batch(unit_len, m_copies=m_copies, heteromer=False, distinct_sym_ids=False, seed=17)

    # Populate two templates: template 0 valid & copy-symmetric with disjoint per-copy visibility_ids; template 1 masked.
    g = torch.Generator().manual_seed(19)
    n = unit_len * m_copies
    unit_restype = F.one_hot(torch.randint(2, 22, (1, 1, unit_len), generator=g), 33)
    unit_ca = torch.randn((1, 1, unit_len, 3), generator=g) * 5.0
    unit_cb = unit_ca + torch.randn((1, 1, unit_len, 3), generator=g) * 1.5
    unit_t = torch.randn((1, 1, unit_len, 3), generator=g) * 2.0
    # Valid orthonormal rotation matrices per unit token.
    q_mat, _ = torch.linalg.qr(torch.randn((unit_len, 3, 3), generator=g))
    unit_rot = q_mat.view(1, 1, unit_len, 3, 3)

    t_restype = torch.zeros((1, 2, n, 33), dtype=torch.long)
    t_restype[:, 0] = unit_restype.repeat(1, 1, m_copies, 1)[:, 0]
    t_ca = torch.zeros((1, 2, n, 3))
    t_ca[:, 0] = unit_ca.repeat(1, 1, m_copies, 1)[:, 0]
    t_cb = torch.zeros((1, 2, n, 3))
    t_cb[:, 0] = unit_cb.repeat(1, 1, m_copies, 1)[:, 0]
    t_ft = torch.zeros((1, 2, n, 3))
    t_ft[:, 0] = unit_t.repeat(1, 1, m_copies, 1)[:, 0]
    t_rot = torch.eye(3).expand(1, 2, n, 3, 3).clone()
    t_rot[:, 0] = unit_rot.repeat(1, 1, m_copies, 1, 1)[:, 0]
    t_mask = torch.zeros((1, 2, n))
    t_mask[:, 0] = 1.0
    # Leave inactive slot 1 zero-padded (template_mask=0, visibility_ids=0), matching real Boltz-2 T=4 checkpoints.
    vis = torch.zeros((1, 2, n))
    vis[:, 0, :unit_len] = 1.0
    vis[:, 0, unit_len:] = 2.0

    feats.update({
        "template_restype": t_restype,
        "template_ca": t_ca,
        "template_cb": t_cb,
        "template_frame_rot": t_rot,
        "template_frame_t": t_ft,
        "template_mask": t_mask,
        "template_mask_cb": t_mask.clone(),
        "template_mask_frame": t_mask.clone(),
        "visibility_ids": vis,
    })

    ref_prec = boltz2_model.Boltz2Precision("fp32", "torch", band_rows=2, trimul_band_rows=2)
    ref_out = boltz2_model.fold(
        params,
        feats,
        recycling_steps=0,
        sampling_steps=2,
        samples=1,
        msa_indices=None,
        draws=boltz2_dm.SamplerDraws(generator=torch.Generator().manual_seed(23)),
        precision=ref_prec,
        config=BOLTZ2_SMALL_CONFIG,
    )

    cfg = VirtualFoldConfig(
        backend="torch",
        pair_dtype=torch.float32,
        l_orb_dtype=torch.float32,
        band_rows=2,
        trimul_band_rows=2,
        ooc_row_band=2,
        force_ooc=force_ooc,
    )
    vf_out = boltz2_virtualfold_fold(
        params,
        feats,
        cfg,
        config=BOLTZ2_SMALL_CONFIG,
        recycling_steps=0,
        sampling_steps=2,
        samples=1,
        msa_indices=None,
        draws=boltz2_dm.SamplerDraws(generator=torch.Generator().manual_seed(23)),
    )
    assert active_pinned_bytes() == 0
    tel = vf_out["virtualfold_telemetry"]
    assert tel["template_factored"] is True
    assert tel["template_copy_asymmetric"] is False
    atom_mask = feats["atom_pad_mask"][:, :, None].bool()
    torch.testing.assert_close(
        vf_out["sample_atom_coords"] * atom_mask,
        ref_out["sample_atom_coords"] * atom_mask,
        atol=5e-3,
        rtol=1e-4,
    )
    torch.testing.assert_close(vf_out["pdistogram"], ref_out["pdistogram"], atol=5e-3, rtol=1e-4)


def test_boltz2_distogram_virtual_host_param_not_shadowed(monkeypatch):
    """Blocker 3: host-backed pair_table with host=False must NOT shadow the host bool parameter."""
    from src.models.boltz2 import virtualfold as b2_vf_mod
    from src.runtime.block_table import HostOrbitTable, VirtualPairTable, detect_block_table

    params = boltz2_small_params(seed=2)
    unit_len, m = 4, 2
    asym = torch.cat([torch.full((unit_len,), u + 1, dtype=torch.long) for u in range(m)])
    ent = torch.ones((m * unit_len,), dtype=torch.long)
    layout = detect_block_table(asym, ent, asym).as_cyclic()
    g = torch.Generator().manual_seed(4)
    z_table = torch.randn((m, unit_len, unit_len, BOLTZ2_SMALL_CONFIG.token_z), generator=g, dtype=torch.float32) * 0.2

    host_tbl = HostOrbitTable(m, unit_len, BOLTZ2_SMALL_CONFIG.token_z, torch.float32, row_band=2, pin=False)
    host_tbl.copy_from_tensor(z_table)
    vpt = VirtualPairTable(host_tbl, layout, device="cpu")
    try:
        recorded_devs: list[torch.device] = []
        orig_zeros = torch.zeros

        def _spy_zeros(*args, **kwargs):
            if "device" in kwargs and isinstance(args[0], tuple) and len(args[0]) == 3:
                recorded_devs.append(torch.device(kwargs["device"]))
            return orig_zeros(*args, **kwargs)

        monkeypatch.setattr(torch, "zeros", _spy_zeros)
        # torch.device("cpu", 0) has index=0 whereas torch.device("cpu") has index=None, exposing shadowing on CPU.
        dev_indexed = torch.device("cpu", 0)
        pdist_dev, _ = b2_vf_mod._boltz2_distogram_virtual(
            params, vpt, dev_indexed, band_rows=2, materialize_logits=True, host=False,
        )
        assert pdist_dev is not None
        assert recorded_devs[-1] == dev_indexed and recorded_devs[-1].index == 0

        pdist_host, _ = b2_vf_mod._boltz2_distogram_virtual(
            params, vpt, dev_indexed, band_rows=2, materialize_logits=True, host=True,
        )
        assert pdist_host is not None
        assert recorded_devs[-1] == torch.device("cpu") and recorded_devs[-1].index is None
        torch.testing.assert_close(pdist_dev, pdist_host)
    finally:
        vpt.close()
    assert active_pinned_bytes() == 0


def test_af3_banded_distogram_virtual_matches_dense_and_m1_stream_guard(random_af3_params):
    """Blocker 4 (AF3 banded distogram) + Improvement 7 (M == 1 STREAM return_distogram guard)."""
    from src.models.af3 import heads as af3_heads
    from src.models.af3 import virtualfold as af3_vf_mod
    from src.models.af3.weights import ParamScope
    from src.runtime.block_table import HostOrbitTable, VirtualPairTable, detect_block_table

    unit_len, m, cz = 5, 2, 128
    asym = torch.cat([torch.full((unit_len,), u + 1, dtype=torch.long) for u in range(m)])
    ent = torch.ones((m * unit_len,), dtype=torch.long)
    layout = detect_block_table(asym, ent, asym).as_cyclic()
    g = torch.Generator().manual_seed(61)
    z_table = torch.randn((m, unit_len, unit_len, cz), generator=g, dtype=torch.float32) * 0.2
    seq_mask = torch.ones((m * unit_len,), dtype=torch.bool)
    dist_scope = ParamScope(random_af3_params, af3_heads.DISTOGRAM_HEAD_SCOPE)

    vpt_gpu = VirtualPairTable(z_table.clone(), layout, device="cpu")
    ref_dense = af3_heads.distogram_head(dist_scope, vpt_gpu.to_dense(), seq_mask, return_distogram=True)
    got_gpu = af3_vf_mod._af3_distogram_virtual(dist_scope, vpt_gpu, seq_mask, band_rows=2, return_distogram=True)
    torch.testing.assert_close(got_gpu["contact_probs"], ref_dense["contact_probs"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(got_gpu["distogram"], ref_dense["distogram"], atol=1e-5, rtol=1e-5)

    host_tbl = HostOrbitTable(m, unit_len, cz, torch.float32, row_band=2, pin=False)
    host_tbl.copy_from_tensor(z_table)
    vpt_host = VirtualPairTable(host_tbl, layout, device="cpu")
    try:
        got_host = af3_vf_mod._af3_distogram_virtual(dist_scope, vpt_host, seq_mask, band_rows=2, return_distogram=True)
        torch.testing.assert_close(got_host["contact_probs"], ref_dense["contact_probs"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(got_host["distogram"], ref_dense["distogram"], atol=1e-5, rtol=1e-5)
    finally:
        vpt_host.close()
    assert active_pinned_bytes() == 0

    # Improvement 7: M == 1 STREAM bypass refuses return_distogram=True cleanly before running trunk.
    batch_m1 = _af3_symmetric_batch(6, m_copies=1, heteromer=True, seed=62)
    with pytest.raises(ValueError, match="return_distogram"):
        af3_virtualfold_fold(
            random_af3_params,
            batch_m1,
            VirtualFoldConfig(backend="torch", pair_dtype=torch.bfloat16, force_ooc=True),
            config=OfficialAF3Config(num_msa=4),
            num_recycles=0,
            num_samples=1,
            steps=2,
            return_distogram=True,
        )


def test_af3_virtualfold_packed_vs_padded_and_batch_samples_parity(random_af3_params, monkeypatch):
    """Step 2B Patch 2: default packed vs explicit padded parity + num_samples=2 batch_samples parity."""
    from src.models.af3 import diffusion as af3_dm
    from src.models.af3 import features as af3_features
    from src.models.af3 import virtualfold as af3_vf_mod
    from src.models.af3.weights import ParamScope
    from src.runtime.block_table import VirtualPairTable, detect_block_table
    from src.runtime.virtualfold import plan_virtualfold

    _ban_torch_fft(monkeypatch)
    # unit_len=10, m_copies=2 -> 140 real atoms (>= MIN_PACKED_ATOMS=128) so packed gathers actually cut subsets.
    batch = _af3_symmetric_batch(10, m_copies=2, heteromer=False, distinct_sym_ids=True, seed=71)
    assert int(batch["pred_dense_atom_mask"].to(torch.bool).sum().item()) >= af3_features.MIN_PACKED_ATOMS
    config = OfficialAF3Config(num_msa=4)
    cfg = VirtualFoldConfig(
        backend="torch",
        pair_dtype=torch.float32,
        l_orb_dtype=torch.float32,
        band_rows=16,
        trimul_band_rows=16,
        force_ooc=False,
    )

    pack_calls: list[int] = []
    orig_pack = af3_features.pack_atom_gathers

    def _spy_pack(gathers, mask, *args, **kwargs):
        packed = orig_pack(gathers, mask, *args, **kwargs)
        pack_calls.append(int(packed.token_atoms_to_queries.shape[0]))
        return packed

    monkeypatch.setattr(af3_features, "pack_atom_gathers", _spy_pack)

    # Default atom_layout is "packed".
    out_packed = af3_virtualfold_fold(
        random_af3_params,
        batch,
        cfg,
        config=config,
        num_recycles=0,
        num_samples=2,
        steps=2,
        generator=torch.Generator().manual_seed(73),
    )
    assert len(pack_calls) == 1
    assert pack_calls[0] < int(af3_features.AtomCrossAtt.from_batch(batch).token_atoms_to_queries.shape[0])
    assert out_packed["virtualfold_telemetry"]["atom_layout"] == "packed"

    # Explicit atom_layout="padded" skips pack_atom_gathers and matches packed outputs.
    out_padded = af3_virtualfold_fold(
        random_af3_params,
        batch,
        cfg,
        config=config,
        num_recycles=0,
        num_samples=2,
        steps=2,
        generator=torch.Generator().manual_seed(73),
        atom_layout="padded",
    )
    assert len(pack_calls) == 1
    assert out_padded["virtualfold_telemetry"]["atom_layout"] == "padded"
    assert active_pinned_bytes() == 0

    mask = batch["pred_dense_atom_mask"][None, :, :, None]
    torch.testing.assert_close(
        out_packed["diffusion_samples"]["atom_positions"] * mask,
        out_padded["diffusion_samples"]["atom_positions"] * mask,
        atol=1e-4,
        rtol=1e-4,
    )
    torch.testing.assert_close(
        out_packed["distogram"]["contact_probs"],
        out_padded["distogram"]["contact_probs"],
        atol=1e-4,
        rtol=1e-4,
    )
    torch.testing.assert_close(out_packed["predicted_lddt"], out_padded["predicted_lddt"], atol=1e-4, rtol=1e-4)

    with pytest.raises(ValueError, match="atom_layout"):
        af3_virtualfold_fold(random_af3_params, batch, cfg, config=config, atom_layout="flat")

    # Direct batch_samples=True vs batch_samples=False parity for num_samples=2 on BOTH packed and padded gathers.
    monkeypatch.undo()
    seq_mask = batch["seq_mask"].to(torch.bool)
    layout = detect_block_table(batch["asym_id"], batch["entity_id"], batch["sym_id"], valid_mask=seq_mask)
    plan = plan_virtualfold(layout, v_gpu_bytes=80 * 1024**3, v_host_bytes=480 * 1024**3, cfg=cfg)
    g_gen = torch.Generator().manual_seed(79)
    n_pad = int(seq_mask.shape[0])
    single_full = torch.randn((n_pad, config.seq_channel), generator=g_gen, dtype=torch.float32) * 0.2
    target_feat = torch.randn((n_pad, 447), generator=g_gen, dtype=torch.float32) * 0.2
    z_table = torch.randn((layout.m, layout.unit_len, layout.unit_len, 128), generator=g_gen, dtype=torch.float32) * 0.2
    pair_table = VirtualPairTable(z_table, layout, device="cpu")
    diff_scope = ParamScope(random_af3_params, af3_dm.HEAD_SCOPE)
    raw_gathers = af3_features.AtomCrossAtt.from_batch(batch)
    packed_gathers = af3_features.pack_atom_gathers(raw_gathers, batch["pred_dense_atom_mask"])
    draws = af3_dm.SamplerDraws.draw(
        num_steps=2,
        num_samples=2,
        atom_shape=batch["pred_dense_atom_mask"].shape,
        generator=torch.Generator().manual_seed(83),
    )

    for label, g_obj in (("padded", raw_gathers), ("packed", packed_gathers)):
        diff_static = af3_vf_mod._af3_build_virtual_diffusion_static(
            diff_scope,
            batch,
            single_full,
            pair_table,
            layout_diff=layout,
            plan=plan,
            cfg=cfg,
            gathers=g_obj,
        )
        try:
            assert tuple(diff_static.u_flat.shape) == (layout.m * layout.unit_len,)
            assert diff_static.lut.dtype == torch.int32 and tuple(diff_static.lut.shape) == (layout.m, layout.m)
            assert diff_static.mask_u_1.dtype == torch.uint8
            assert tuple(diff_static.mask_u_1.shape) == (1, layout.m, layout.unit_len)

            def _step(positions_noisy, noise_level, _g=g_obj, _st=diff_static):
                return af3_vf_mod._af3_virtual_diffusion_head(
                    diff_scope,
                    positions_noisy,
                    noise_level,
                    batch,
                    single_full,
                    target_feat,
                    _st,
                    gathers=_g,
                    l_orb_backend="torch",
                    allow_tf32=False,
                )

            # Confirm _af3_virtual_diffusion_transformer reads only hoisted static.u_flat/lut/mask_u_1
            # (never re-reading or .to()-copying layout.unit_idx / layout.block_lut per step).
            import types

            seen_oba: list[tuple[torch.Tensor, torch.Tensor]] = []
            orig_oba = af3_vf_mod.offset_bias_attention

            def _spy_oba(*args, **kwargs):
                seen_oba.append((args[4], kwargs["key_mask"]))
                return orig_oba(*args, **kwargs)

            monkeypatch.setattr(af3_vf_mod, "offset_bias_attention", _spy_oba)
            diff_static.layout = types.SimpleNamespace(m=layout.m, unit_len=layout.unit_len)  # type: ignore[assignment]
            try:
                batched = af3_dm.sample(
                    _step, batch["pred_dense_atom_mask"], num_steps=2, num_samples=2, draws=draws, batch_samples=True,
                )
                assert seen_oba
                assert all(lut_arg is diff_static.lut for lut_arg, _ in seen_oba)
                assert all(
                    km.dtype == torch.uint8 and km.data_ptr() == diff_static.mask_u_1.data_ptr() and km.stride(0) == 0
                    for _, km in seen_oba
                )
                unbatched = af3_dm.sample(
                    _step, batch["pred_dense_atom_mask"], num_steps=2, num_samples=2, draws=draws, batch_samples=False,
                )
            finally:
                diff_static.layout = layout
                monkeypatch.setattr(af3_vf_mod, "offset_bias_attention", orig_oba)
            torch.testing.assert_close(
                batched["atom_positions"] * mask,
                unbatched["atom_positions"] * mask,
                atol=1e-5,
                rtol=1e-5,
                msg=f"batch_samples parity failed for {label} gathers",
            )
        finally:
            diff_static.close()


def test_af3_virtualfold_hoisted_static_allow_tf32_and_cuda_graph_guards(random_af3_params, monkeypatch):
    """Step 2B Patch 2: zero per-step LUT/index H2D copies, diffusion_allow_tf32 wiring, and CUDA graph guards."""
    from src.models.af3 import virtualfold as af3_vf_mod
    from src.ops import attention as attention_ops

    _ban_torch_fft(monkeypatch)
    batch = _af3_symmetric_batch(4, m_copies=2, heteromer=False, distinct_sym_ids=True, seed=91)
    config = OfficialAF3Config(num_msa=4)

    # 1. Verify allow_tf32 wiring for None (follows _tf32_allowed), True, and False.
    seen_tf32: list[bool] = []
    orig_oba = af3_vf_mod.offset_bias_attention

    def _spy_oba(*args, **kwargs):
        seen_tf32.append(bool(kwargs["allow_tf32"]))
        return orig_oba(*args, **kwargs)

    monkeypatch.setattr(af3_vf_mod, "offset_bias_attention", _spy_oba)

    for global_tf32, cfg_tf32, expected in (
        (False, None, False),
        (True, None, True),
        (False, True, True),
        (True, False, False),
    ):
        seen_tf32.clear()
        monkeypatch.setattr(attention_ops, "_tf32_allowed", lambda _v=global_tf32: _v)
        out = af3_virtualfold_fold(
            random_af3_params,
            batch,
            VirtualFoldConfig(
                backend="torch",
                pair_dtype=torch.bfloat16,
                l_orb_dtype=torch.bfloat16,
                band_rows=8,
                trimul_band_rows=8,
                diffusion_allow_tf32=cfg_tf32,
            ),
            config=config,
            num_recycles=0,
            num_samples=1,
            steps=2,
            generator=torch.Generator().manual_seed(92),
        )
        assert seen_tf32 and all(v is expected for v in seen_tf32)
        assert out["virtualfold_telemetry"]["diffusion_allow_tf32"] is expected
        assert out["virtualfold_telemetry"]["cuda_graph_captured"] is False

    # 2. Verify CUDA graph guard helper covers all five gating conditions (including l_orb_backend == "cute").
    dummy_static_gpu = af3_vf_mod._AF3VirtualDiffusionStatic(
        atoms=None,  # type: ignore[arg-type]
        layout=None,  # type: ignore[arg-type]
        u_flat=torch.zeros(1, dtype=torch.long),
        lut=torch.zeros((1, 1), dtype=torch.int32),
        mask_u_1=torch.ones((1, 1, 1), dtype=torch.uint8),
        l_orb=torch.zeros(1),
        host_l_orb=None,
    )
    dummy_static_host = af3_vf_mod._AF3VirtualDiffusionStatic(
        atoms=None,  # type: ignore[arg-type]
        layout=None,  # type: ignore[arg-type]
        u_flat=torch.zeros(1, dtype=torch.long),
        lut=torch.zeros((1, 1), dtype=torch.int32),
        mask_u_1=torch.ones((1, 1, 1), dtype=torch.uint8),
        l_orb=None,
        host_l_orb=object(),  # type: ignore[arg-type]
    )
    cuda_dev = torch.device("cuda", 0)
    cpu_dev = torch.device("cpu")
    cfg_on = VirtualFoldConfig(use_cuda_graph=True)
    cfg_off = VirtualFoldConfig(use_cuda_graph=False)
    assert af3_vf_mod._should_capture_cuda_graph(cuda_dev, dummy_static_gpu, cfg_on, 2, l_orb_backend="cute") is True
    assert af3_vf_mod._should_capture_cuda_graph(cuda_dev, dummy_static_gpu, cfg_on, 2, l_orb_backend="torch") is False
    assert af3_vf_mod._should_capture_cuda_graph(cpu_dev, dummy_static_gpu, cfg_on, 2, l_orb_backend="cute") is False
    assert af3_vf_mod._should_capture_cuda_graph(cuda_dev, dummy_static_host, cfg_on, 2, l_orb_backend="cute") is False
    assert af3_vf_mod._should_capture_cuda_graph(cuda_dev, dummy_static_gpu, cfg_off, 2, l_orb_backend="cute") is False
    assert af3_vf_mod._should_capture_cuda_graph(cuda_dev, dummy_static_gpu, cfg_on, 1, l_orb_backend="cute") is False

    # 3. Verify graphed_denoiser receives exact (eff_samples, *mask.shape, 3) shape when triggered.
    captured_shapes: list[tuple[int, ...]] = []

    def _fake_graphed(step_fn, shape, dev):
        captured_shapes.append(tuple(shape))
        return step_fn

    monkeypatch.setattr(af3_vf_mod, "_should_capture_cuda_graph", lambda *_a, **_k: True)
    monkeypatch.setattr(af3_vf_mod, "graphed_denoiser", _fake_graphed)
    out_g = af3_virtualfold_fold(
        random_af3_params,
        batch,
        VirtualFoldConfig(backend="torch", pair_dtype=torch.bfloat16, l_orb_dtype=torch.bfloat16, band_rows=8, trimul_band_rows=8),
        config=config,
        num_recycles=0,
        num_samples=2,
        steps=2,
        generator=torch.Generator().manual_seed(93),
    )
    assert captured_shapes == [(2, *batch["pred_dense_atom_mask"].shape, 3)]
    assert out_g["virtualfold_telemetry"]["cuda_graph_captured"] is True


def test_af3_resolve_sm90_triattn_preset(monkeypatch):
    """Step 2B Patch 3 + Blocker 4: auto-wire SM90 CHAMPION_PRESET only on CUDA (9, 0) + backend='cute' + 16-bit pairs."""
    from src.kernels.triattn_cute import CHAMPION_PRESET
    from src.models.af3 import virtualfold as af3_vf_mod

    cuda_dev = torch.device("cuda", 0)
    cpu_dev = torch.device("cpu")

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (9, 0))
    assert af3_vf_mod._resolve_sm90_triattn_preset("cute", cuda_dev, torch.bfloat16) == CHAMPION_PRESET
    assert af3_vf_mod._resolve_sm90_triattn_preset("cute", cuda_dev, torch.float16) == CHAMPION_PRESET
    assert af3_vf_mod._resolve_sm90_triattn_preset("cute", cuda_dev, torch.float32) is None
    assert af3_vf_mod._resolve_sm90_triattn_preset("triton", cuda_dev, torch.bfloat16) is None
    assert af3_vf_mod._resolve_sm90_triattn_preset("torch", cuda_dev, torch.bfloat16) is None

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (12, 0))
    assert af3_vf_mod._resolve_sm90_triattn_preset("cute", cuda_dev, torch.bfloat16) is None

    def _boom(_dev=None):
        raise AssertionError("CPU device must not query CUDA capability")

    monkeypatch.setattr(torch.cuda, "get_device_capability", _boom)
    assert af3_vf_mod._resolve_sm90_triattn_preset("cute", cpu_dev, torch.bfloat16) is None
    assert af3_vf_mod._resolve_sm90_triattn_preset("torch", cpu_dev, torch.bfloat16) is None


def test_af3_confidence_stream_policy_12k_vs_16k_32k():
    """Step 2B Patch 3: 12k fits <= 0.55*VRAM (no HostSlabs, cublas, chained) vs 16k/32k (HostSlabs + dynamic budget)."""
    from src.kernels.triattn_cute import CHAMPION_PRESET
    from src.models.af3 import virtualfold as af3_vf_mod
    from src.runtime.constants import GIB

    base_policy = FastPolicy(
        backend="cute",
        dtype=torch.bfloat16,
        band_rows=64,
        trimul_band_rows=256,
        triangle_attention_cute=CHAMPION_PRESET,
    )
    h100_bytes = 80 * GIB

    # 12k tier (36 GiB <= 0.55 * 80 GiB = 44 GiB): skip HostSlabs, cublas contraction, chained=True.
    pol_12k, slabs_12k, chained_12k = af3_vf_mod._confidence_stream_policy(
        base_policy,
        dtype=torch.bfloat16,
        band_rows=64,
        n_pad=12288,
        channels=128,
        v_gpu_bytes=h100_bytes,
    )
    assert slabs_12k is False
    assert chained_12k is True
    assert pol_12k.trimul_contraction == "cublas"
    assert pol_12k.stream_pair_logits is True
    assert pol_12k.triangle_attention_cute == CHAMPION_PRESET

    # 16k and 32k tiers (> 44 GiB): keep HostSlabs + chained=False + dynamic tile_a_budget_gib (~31.9 GiB on 80 GiB).
    for n_pad in (16384, 32768):
        pol_big, slabs_big, chained_big = af3_vf_mod._confidence_stream_policy(
            base_policy,
            dtype=torch.bfloat16,
            band_rows=64,
            n_pad=n_pad,
            channels=128,
            v_gpu_bytes=h100_bytes,
        )
        assert slabs_big is True
        assert chained_big is False
        assert pol_big.trimul_contraction == "triton"
        assert pol_big.trimul_band_rows is None
        assert pol_big.stream_pair_logits is True
        assert pol_big.trimul_tile_a_budget_gib == pytest.approx(31.9)
        assert pol_big.triangle_attention_cute == CHAMPION_PRESET

    # Small VRAM floor (24 GiB RTX 4090) clamps tile_a_budget_gib at 12.0 GiB.
    pol_24g, slabs_24g, chained_24g = af3_vf_mod._confidence_stream_policy(
        base_policy,
        dtype=torch.bfloat16,
        band_rows=64,
        n_pad=16384,
        channels=128,
        v_gpu_bytes=24 * GIB,
    )
    assert slabs_24g is True and chained_24g is False
    assert pol_24g.trimul_tile_a_budget_gib == pytest.approx(12.0)

    # PyTorch backend stays un-tiled and un-chained.
    torch_pol = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=64, trimul_band_rows=64)
    pol_cpu, slabs_cpu, chained_cpu = af3_vf_mod._confidence_stream_policy(
        torch_pol,
        dtype=torch.bfloat16,
        band_rows=64,
        n_pad=12288,
        channels=128,
        v_gpu_bytes=h100_bytes,
    )
    assert slabs_cpu is False and chained_cpu is False and pol_cpu.stream_pair_logits is True
