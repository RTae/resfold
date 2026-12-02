"""A tiny synthetic Boltz-2 batch and a reduced random parameter set, for CPU tests of the whole forward."""

from __future__ import annotations

import re

import torch
import torch.nn.functional as F  # noqa: N812

from src.models.boltz2.config import Boltz2Config
from src.models.boltz2.weights import _committed_inventory, random_params

# The layers each reduced stack keeps, by prefix: every deeper layer leaves the parameter set.
KEEP = {"pairformer_module.layers": 2, "msa_module.layers": 1, "confidence_module.pairformer_stack.layers": 2,
        "structure_module.score_model.token_transformer.layers": 2, "diffusion_conditioning.token_trans_proj_z": 2}
SMALL_CONFIG = Boltz2Config(pairformer_blocks=2, msa_blocks=1, confidence_pairformer_blocks=2)


def small_params(seed: int = 0):
    """Random weights with the release's names and shapes, without the layers that :data:`KEEP` drops."""
    def kept(key):
        for prefix, count in KEEP.items():
            if (m := re.match(rf"^{re.escape(prefix)}\.(\d+)\.", key)) and int(m[1]) >= count:
                return False
        return True
    return random_params(seed, expected={k: v for k, v in _committed_inventory().items() if kept(k)})


def tiny_batch(tokens: int = 6, atoms_per_token: int = 5, msa_rows: int = 5, seed: int = 0) -> dict:
    """One protein chain of ``tokens`` residues with ``atoms_per_token`` atoms each, padded to 32 atoms, no
    template and no constraints, in native's batch layout with a batch axis of 1."""
    g = torch.Generator().manual_seed(seed)
    n, real = tokens, tokens * atoms_per_token
    atoms = -(-real // 32) * 32
    token_of_atom = torch.arange(real) // atoms_per_token
    atom_to_token = torch.zeros(1, atoms, n, dtype=torch.long)
    atom_to_token[0, torch.arange(real), token_of_atom] = 1
    atom_mask = torch.zeros(1, atoms)
    atom_mask[0, :real] = 1
    rep = torch.zeros(1, n, atoms, dtype=torch.long)
    rep[0, torch.arange(n), torch.arange(n) * atoms_per_token + 1] = 1
    first = torch.arange(n) * atoms_per_token
    zeros_t = torch.zeros(1, 1, n)
    return {
        "token_index": torch.arange(n)[None], "residue_index": torch.arange(n)[None],
        "asym_id": torch.zeros(1, n, dtype=torch.long), "entity_id": torch.zeros(1, n, dtype=torch.long),
        "sym_id": torch.zeros(1, n, dtype=torch.long), "mol_type": torch.zeros(1, n, dtype=torch.long),
        "res_type": F.one_hot(torch.randint(2, 22, (1, n), generator=g), 33),
        "token_bonds": torch.zeros(1, n, n, 1), "type_bonds": torch.zeros(1, n, n, dtype=torch.long),
        "token_pad_mask": torch.ones(1, n),
        "contact_conditioning": F.one_hot(torch.zeros(1, n, n, dtype=torch.long), 5),
        "contact_threshold": torch.zeros(1, n, n), "contact_pair_index": torch.zeros(1, 2, 0, dtype=torch.long),
        "method_feature": torch.zeros(1, n, dtype=torch.long), "modified": torch.zeros(1, n, dtype=torch.long),
        "cyclic_period": torch.zeros(1, n),
        "ref_pos": torch.randn(1, atoms, 3, generator=g) * atom_mask[..., None],
        "ref_charge": torch.zeros(1, atoms),
        "ref_element": F.one_hot(torch.randint(1, 10, (1, atoms), generator=g), 128) * atom_mask[..., None].long(),
        "ref_atom_name_chars": F.one_hot(torch.randint(0, 64, (1, atoms, 4), generator=g), 64),
        "ref_space_uid": torch.cat([token_of_atom, torch.full((atoms - real,), n)])[None],
        "atom_pad_mask": atom_mask, "atom_to_token": atom_to_token, "token_to_rep_atom": rep,
        "frames_idx": torch.stack([first, first + 1, first + 2], -1)[None, None],
        "msa": torch.randint(0, 22, (1, msa_rows, n), generator=g), "msa_paired": torch.zeros(1, msa_rows, n),
        "deletion_value": torch.zeros(1, msa_rows, n), "has_deletion": torch.zeros(1, msa_rows, n, dtype=torch.bool),
        "deletion_mean": torch.zeros(1, n), "profile": torch.full((1, n, 33), 1 / 33),
        "msa_mask": torch.ones(1, msa_rows, n, dtype=torch.long),
        "template_restype": torch.zeros(1, 1, n, 33, dtype=torch.long),
        "template_frame_rot": torch.eye(3).expand(1, 1, n, 3, 3).clone(), "template_frame_t": torch.zeros(1, 1, n, 3),
        "template_cb": torch.zeros(1, 1, n, 3), "template_ca": torch.zeros(1, 1, n, 3), "template_mask_cb": zeros_t,
        "template_mask_frame": zeros_t, "template_mask": zeros_t, "visibility_ids": zeros_t,
    }


def vary_bonds(feats: dict, seed: int = 1) -> dict:
    """``feats`` with bonds that change across rows: about a tenth of the token pairs carry a bond of a random type.
    The contact classes stay at class 0, as any other class makes the port refuse the fold."""
    g = torch.Generator().manual_seed(seed)
    n = feats["token_bonds"].shape[1]
    bonded = torch.rand(1, n, n, 1, generator=g) < 0.1
    feats["token_bonds"] = bonded.float()
    feats["type_bonds"] = torch.randint(1, 7, (1, n, n), generator=g) * bonded[..., 0]
    return feats
