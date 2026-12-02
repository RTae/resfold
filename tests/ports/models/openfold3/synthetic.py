"""A random batch with the native batch keys and shapes of one example, for the tests that need no dump."""

import torch


def fake_batch(n_tok=12, atoms_per_tok=4, n_msa=9, n_templ=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    n_atom = n_tok * atoms_per_tok

    def oh(shape, k):
        return torch.nn.functional.one_hot(torch.randint(0, k, shape, generator=g), k).int()

    b = {
        "token_index": torch.arange(n_tok).int(), "restype": oh((n_tok,), 32), "is_protein": torch.ones(n_tok).int(),
        "is_rna": torch.zeros(n_tok).int(), "is_dna": torch.zeros(n_tok).int(), "is_ligand": torch.zeros(n_tok).int(),
        "is_atomized": torch.zeros(n_tok).int(), "token_mask": torch.ones(n_tok),
        "num_atoms_per_token": torch.full((n_tok,), atoms_per_tok).int(),
        "start_atom_index": (torch.arange(n_tok) * atoms_per_tok).int(), "atom_mask": torch.ones(n_atom),
        "residue_index": torch.arange(n_tok).int() + 1, "asym_id": torch.ones(n_tok).int(),
        "entity_id": torch.ones(n_tok).int(), "sym_id": torch.ones(n_tok).int(),
        "token_bonds": torch.zeros(n_tok, n_tok).int(),
        "atom_to_token_index": torch.arange(n_tok).repeat_interleave(atoms_per_tok).int(),
        "cyclic_mask": torch.zeros(n_tok, dtype=torch.bool), "ref_pos": torch.randn(n_atom, 3, generator=g),
        "ref_mask": torch.ones(n_atom).int(), "ref_element": oh((n_atom,), 119), "ref_charge": torch.zeros(n_atom),
        "ref_atom_name_chars": oh((n_atom, 4), 64), "ref_space_uid": torch.arange(n_tok).repeat_interleave(atoms_per_tok).int(),
        "msa": oh((n_msa, n_tok), 32), "has_deletion": torch.zeros(n_msa, n_tok), "deletion_value": torch.zeros(n_msa, n_tok),
        "deletion_mean": torch.zeros(n_tok), "profile": torch.rand(n_tok, 32, generator=g),
        "num_paired_seqs": torch.tensor(0).int(), "msa_mask": torch.ones(n_msa, n_tok),
        "template_pseudo_beta_mask": torch.zeros(n_templ, n_tok), "template_backbone_frame_mask": torch.zeros(n_templ, n_tok),
        "template_restype": torch.zeros(n_templ, n_tok, 32).int(), "template_distogram": torch.zeros(n_templ, n_tok, n_tok, 39),
        "template_unit_vector": torch.zeros(n_templ, n_tok, n_tok, 3),
    }
    return b


def fake_inputs(n_tok=12, atoms_per_tok=4, seed=0):
    """``(batch, s_input, s, z)``: a fake batch and random trunk outputs."""
    g = torch.Generator().manual_seed(seed + 1)
    batch = fake_batch(n_tok=n_tok, atoms_per_tok=atoms_per_tok, seed=seed)
    return (batch, torch.randn(n_tok, 449, generator=g), torch.randn(n_tok, 384, generator=g),
            torch.randn(n_tok, n_tok, 128, generator=g))


def reduced_params(seed: int = 5, release=None, blocks: int = 2):
    """Random weights of ``release`` (default preview2) with the first ``blocks`` blocks of every stack, for a quick
    whole fold on the CPU. The modules count their blocks from the weights."""
    import re

    from src.models.openfold3.config import DEFAULT_RELEASE
    from src.models.openfold3.weights import _committed_inventory, random_params

    release = release or DEFAULT_RELEASE

    def block(key):
        match = re.search(r"\.blocks\.(\d+)\.", key)
        return int(match.group(1)) if match else -1

    inventory = {key: value for key, value in _committed_inventory(release).items() if block(key) < blocks}
    return random_params(seed=seed, release=release, expected=inventory)


def fold_batch(n_tok: int, n_msa: int = 9, n_templ: int = 2, seed: int = 0, *, varied: bool = False):
    """A fake batch of ``n_tok`` protein tokens of the 20 amino acids, 8 atoms each, so every token has its
    representative atom (``heads.representative_atoms``).

    ``varied`` gives two chains, random template masks, residue types, distograms and unit vectors, and 9 atoms per
    token. The template features and the chain mask then vary over the pair grid, and a band of tokens can end inside
    a block of 32 atom queries.
    """
    batch = fake_batch(n_tok=n_tok, atoms_per_tok=9 if varied else 8, n_msa=n_msa, n_templ=n_templ, seed=seed)
    batch["restype"] = torch.nn.functional.one_hot(torch.arange(n_tok) % 20, 32).int()
    if varied:
        g = torch.Generator().manual_seed(seed + 2)
        chain = (torch.arange(n_tok) >= n_tok // 2).int()
        batch["asym_id"] = batch["entity_id"] = chain + 1
        batch["residue_index"] = torch.arange(n_tok).int() - chain * (n_tok // 2) + 1
        for key in ("template_pseudo_beta_mask", "template_backbone_frame_mask"):
            batch[key] = (torch.rand(n_templ, n_tok, generator=g) > 0.2).float()
        batch["template_restype"] = torch.nn.functional.one_hot(
            torch.randint(0, 32, (n_templ, n_tok), generator=g), 32).int()
        bins = torch.randint(0, 39, (n_templ, n_tok, n_tok), generator=g)
        batch["template_distogram"] = torch.nn.functional.one_hot(bins, 39).float()
        unit = torch.randn(n_templ, n_tok, n_tok, 3, generator=g)
        batch["template_unit_vector"] = unit / unit.norm(dim=-1, keepdim=True)
    return batch
