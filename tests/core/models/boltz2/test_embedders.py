"""The Boltz-2 input embeddings on random weights and against the native dumps."""

import pytest
import torch

from src.models.boltz2 import embedders as em
from src.models.boltz2.weights import _committed_inventory, random_params
from tests.core.models.boltz2._parity import case_path, check, load_batch, load_npz

REFERENCE_GROUP = "trunk"
NO_TEMPLATE = ("protein", "complex", "cyclic")


def _scoped_params(*prefixes):
    inventory = {k: v for k, v in _committed_inventory().items() if k.startswith(prefixes)}
    return random_params(0, expected=inventory)


# ---- parity with the native dumps (fuse0, the released weights) ----


@pytest.mark.parametrize("case", [pytest.param("complex", id="complex"), pytest.param("cyclic", id="cyclic")])
def test_the_input_embedding_and_pair_init_match_native(case, boltz2_params, reference_dir):
    dump = load_npz(case_path(reference_dir, case))
    feats = load_batch(reference_dir, case)
    s_inputs = em.input_embedding(boltz2_params, feats)
    check(f"{case}/s_inputs", s_inputs, dump["s_inputs"])
    s_init, z_init, rel = em.pair_init(boltz2_params, dump["s_inputs"], feats)
    check(f"{case}/s_init", s_init, dump["s_init"])
    check(f"{case}/z_init", z_init, dump["z_init"])
    check(f"{case}/rel_pos", rel, dump["rel_pos"])
    full = em.pair_init(boltz2_params, dump["s_inputs"], feats, shortcut=False)[1]
    assert torch.equal(z_init, full), "the contact shortcut changed z_init"


@pytest.mark.parametrize("case", [pytest.param("complex", id="complex")])
def test_recycling_and_the_msa_embedding_match_native(case, boltz2_params, reference_dir):
    dump = load_npz(case_path(reference_dir, case))
    feats = load_batch(reference_dir, case)
    s_prev, z_prev = torch.zeros_like(dump["s_init"]), torch.zeros_like(dump["z_init"])
    for i in range(2):
        s, z = em.recycle(boltz2_params, dump["s_init"], dump["z_init"], s_prev, z_prev)
        check(f"{case}/pass/{i}/s_recycled", s, dump[f"pairformer_block0/{i}/args/0"])
        if case in NO_TEMPLATE:
            assert not em.has_template(feats)
            assert not dump[f"template/{i}/out"].any(), "native's template module added a nonzero term"
            check(f"{case}/pass/{i}/z_recycled", z, dump[f"msa_block0/{i}/args/0"])
        indices = dump[f"draw/{i:03d}/randperm"][:1024]
        m, msa_mask = em.msa_embedding(boltz2_params.scope("msa_module"), dump["s_inputs"], feats, indices)
        check(f"{case}/pass/{i}/msa_embedding", m, dump[f"msa_block0/{i}/args/1"])
        check(f"{case}/pass/{i}/msa_mask", msa_mask, dump[f"msa_block0/{i}/args/3"])
        s_prev, z_prev = dump[f"pass/{i}/s"], dump[f"pass/{i}/z"]


@pytest.mark.parametrize("case", [pytest.param("complex", id="complex")])
def test_the_trunk_heads_match_native(case, boltz2_params, reference_dir):
    dump = load_npz(case_path(reference_dir, case))
    check(f"{case}/pdistogram", em.distogram(boltz2_params.scope("distogram_module"), dump["out/z"]),
          dump["out/pdistogram"])
    check(f"{case}/pbfactor", em.bfactor(boltz2_params.scope("bfactor_module"), dump["out/s"]), dump["out/pbfactor"])
