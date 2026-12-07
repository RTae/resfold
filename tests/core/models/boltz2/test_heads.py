"""The Boltz-2 confidence init, heads and scores: the sample loop on random weights, and the parts against the native
dumps with the native pairformer outputs."""

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

from src.models.boltz2 import heads as hd
from src.models.boltz2 import trunk
from src.models.boltz2.config import Boltz2Config
from src.models.boltz2.embedders import contact_conditioning, relative_position_encoding, token_bonds
from src.models.boltz2.model import Boltz2Precision
from src.models.boltz2.weights import native_boundaries
from tests.core.models.boltz2._parity import STACK_LIMIT, case_path, check, load_batch, load_npz
from tests.helpers.boltz2_batch import SMALL_CONFIG, small_params, tiny_batch

REFERENCE_GROUP = "heads"


def _flat(out: dict) -> dict:
    flat = {k: v for k, v in out.items() if k != "pair_chains_iptm"}
    for i, row in out["pair_chains_iptm"].items():
        for j, value in row.items():
            flat[f"pair_chains_iptm/{i}/{j}"] = value
    return flat


# ---- the sample loop against a plain loop on random weights ----


@pytest.fixture(scope="module")
def small():
    return small_params()


def _two_chain_inputs(device="cpu", samples: int = 3, seed: int = 0, tokens: int = 6):
    """A tiny batch of two chains, so the inter-chain heads and the chain-pair ipTM run, and random trunk outputs."""
    feats = tiny_batch(tokens)
    feats["asym_id"][0, 3:] = 1
    feats["entity_id"][0, 3:] = 1
    n, atoms, cfg = feats["token_pad_mask"].shape[1], feats["atom_pad_mask"].shape[1], Boltz2Config()
    g = torch.Generator().manual_seed(seed)
    inputs = dict(s_inputs=torch.randn(1, n, cfg.token_s, generator=g), s=torch.randn(1, n, cfg.token_s, generator=g),
                  z=torch.randn(1, n, n, cfg.token_z, generator=g), x_pred=4 * torch.randn(samples, atoms, 3, generator=g),
                  pdist=torch.randn(1, n, n, 64, generator=g))
    return {k: v.to(device) for k, v in feats.items()}, {k: v.to(device) for k, v in inputs.items()}


def _plain_init(params, s_inputs, s, z, x_pred, feats):
    """``confidence_init`` with every term added out of place, in the order of ``confidencev2.py:156-203``."""
    p = params.scope(hd.CONFIDENCE)
    s_inputs = hd._ln(p, "s_inputs_norm", s_inputs)
    s = hd._ln(p, "s_norm", s) + hd._linear(p, "s_input_to_s", s_inputs)
    z = hd._ln(p, "z_norm", z)
    z = z + relative_position_encoding(p.child("rel_pos"), feats)
    z = z + token_bonds(p, feats)
    z = z + contact_conditioning(p.child("contact_conditioning"), feats)
    z = (z + hd._linear(p, "s_to_z", s_inputs)[:, :, None, :]
         + hd._linear(p, "s_to_z_transpose", s_inputs)[:, None, :, :])
    z = z + hd._linear(p, "s_to_z_prod_out", hd._linear(p, "s_to_z_prod_in1", s_inputs)[:, :, None, :]
                       * hd._linear(p, "s_to_z_prod_in2", s_inputs)[:, None, :, :])
    x_repr = torch.bmm(feats["token_to_rep_atom"].float(), x_pred)
    d = torch.cdist(x_repr, x_repr)
    bins = (d.unsqueeze(-1) > native_boundaries().to(d.device)).sum(dim=-1).long()
    z = z + F.embedding(bins, p.get("dist_bin_pairwise_embed.weight"))
    mask = feats["token_pad_mask"]
    return s, z, mask, mask[:, :, None] * mask[:, None, :], d


def _plain_confidence(params, inputs, feats, policy):
    """The sample loop as native runs it: every sample's outputs on the device, then ``torch.cat``."""
    outs = []
    for i in range(inputs["x_pred"].shape[0]):
        x = inputs["x_pred"][i:i + 1]
        s, z, mask, pair_mask, d = _plain_init(params, inputs["s_inputs"], inputs["s"], inputs["z"], x, feats)
        s, z = trunk.pairformer(params, s, z, mask, pair_mask, scope=f"{hd.CONFIDENCE}.pairformer_stack",
                                num_blocks=SMALL_CONFIG.confidence_pairformer_blocks, policy=policy)
        outs.append(hd.confidence_heads(params, s.float(), z.float(), x, d, feats, inputs["pdist"]))
    flat = [_flat(o) for o in outs]
    return {k: torch.cat([o[k] for o in flat], dim=0) for k in flat[0]}


# The logits that :func:`hd.confidence` returns in host memory, named here so the tests run on code without them.
LOGITS = ("pae_logits", "pde_logits")


def _check_the_sample_loop(params, feats, inputs, policy, probe=None):
    run = hd.confidence_pairformer(params, num_blocks=SMALL_CONFIG.confidence_pairformer_blocks, policy=policy)
    got = _flat(hd.confidence(params, inputs["s_inputs"], inputs["s"], inputs["z"], inputs["x_pred"], feats,
                              inputs["pdist"], run, probe=probe))
    want = _plain_confidence(params, inputs, feats, policy)
    assert set(got) == set(want) and len(got) > len(LOGITS) + 1
    for key, value in want.items():
        assert torch.equal(got[key].to(value.device), value), key
    return got


@pytest.mark.parametrize("precision", ["native"])
def test_the_sample_loop_equals_a_plain_loop(small, precision):
    feats, inputs = _two_chain_inputs()
    got = _check_the_sample_loop(small, feats, inputs, Boltz2Precision(precision, "torch").policy())
    assert got["pae_logits"].shape == (3, 6, 6, 64) and got["pde_logits"].shape == (3, 6, 6, 64)


def test_a_pairformer_with_a_dtype_gets_the_pair_in_that_dtype(small):
    feats, inputs = _two_chain_inputs(samples=2)
    seen = []

    def pairformer(s, z, mask, pair_mask):
        seen.append(z.dtype)
        return s, z.float()
    pairformer.dtype = torch.bfloat16
    hd.confidence(small, inputs["s_inputs"], inputs["s"], inputs["z"], inputs["x_pred"], feats, inputs["pdist"],
                  pairformer)
    assert seen == [torch.bfloat16, torch.bfloat16]
    assert hd.confidence_pairformer(small, policy=Boltz2Precision("native", "torch").policy()).dtype == torch.bfloat16


@pytest.mark.cuda
def test_the_confidence_logits_come_back_in_host_memory(small):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    feats, inputs = _two_chain_inputs("cuda", tokens=64)
    allocated = {}

    def probe(stage, sample):
        if stage == "heads":
            allocated[sample] = torch.cuda.memory_allocated()
    got = _check_the_sample_loop(small.to("cuda"), feats, inputs, Boltz2Precision("fp32", "torch").policy(), probe)
    assert all(not got[key].is_cuda for key in LOGITS)
    assert got["pae"].is_cuda and got["plddt"].is_cuda
    # The device holds no sample's logits after its heads: two more samples grow it by far less than one sample's.
    one_sample = sum(got[key][:1].nbytes for key in LOGITS)
    assert allocated[2] - allocated[0] < one_sample / 2, (allocated, one_sample)


# ---- parity with the native dumps (fuse0, the released weights) ----


@pytest.mark.parametrize("case", [pytest.param("complex", id="complex")])
def test_the_confidence_init_and_heads_match_native(case, boltz2_params, reference_dir):
    dump = load_npz(case_path(reference_dir, case))
    feats = load_batch(reference_dir, case)
    x_pred = dump["in/x_pred"]
    pdist = dump["in/pdistogram"][:, :, :, 0]
    for i in range(x_pred.shape[0]):
        x = x_pred[i:i + 1]
        s, z, mask, pair_mask, d = hd.confidence_init(boltz2_params, dump["in/s_inputs"], dump["in/s"], dump["in/z"],
                                                      x, feats)
        bins = (d.unsqueeze(-1) > native_boundaries()).sum(dim=-1)
        check(f"{case}/sample/{i}/dist_bins", bins, dump[f"dist_bins/{i}/args/0"])
        check(f"{case}/sample/{i}/init/s", s, dump[f"pairformer_stack/{i}/args/0"])
        check(f"{case}/sample/{i}/init/z", z, dump[f"pairformer_stack/{i}/args/1"])
        check(f"{case}/sample/{i}/mask", mask, dump[f"pairformer_stack/{i}/kwargs/mask"])
        check(f"{case}/sample/{i}/pair_mask", pair_mask, dump[f"pairformer_stack/{i}/kwargs/pair_mask"])
        out = _flat(hd.confidence_heads(boltz2_params, dump[f"pairformer_stack/{i}/out/0"],
                                        dump[f"pairformer_stack/{i}/out/1"], x, d, feats, pdist))
        want = {k.removeprefix(f"heads/{i}/out/"): v for k, v in dump.items() if k.startswith(f"heads/{i}/out/")}
        assert set(out) == set(want), f"{case}: outputs {sorted(set(out) ^ set(want))} differ"
        for key, value in want.items():
            check(f"{case}/sample/{i}/{key}", out[key], value)


@pytest.mark.parametrize("case", [pytest.param("protein", id="protein"), pytest.param("complex", id="complex")])
def test_the_sequential_confidence_and_score_match_native(case, boltz2_params, reference_dir):
    dump = load_npz(case_path(reference_dir, case))
    feats = load_batch(reference_dir, case)
    calls = []

    def pairformer(s, z, mask, pair_mask):
        i = len(calls)
        calls.append(i)
        return dump[f"pairformer_stack/{i}/out/0"], dump[f"pairformer_stack/{i}/out/1"]

    out = hd.confidence(boltz2_params, dump["in/s_inputs"], dump["in/s"], dump["in/z"], dump["in/x_pred"], feats,
                        dump["in/pdistogram"][:, :, :, 0], pairformer)
    out = _flat(out) | {"confidence_score": hd.confidence_score(out)}
    want = {k.removeprefix("out/"): v for k, v in dump.items() if k.startswith("out/")}
    assert set(out) == set(want)
    for key in sorted(want):
        check(f"{case}/all/{key}", out[key], want[key])


@pytest.mark.parametrize("case", [pytest.param("complex", id="complex")])
def test_the_confidence_pairformer_and_module_match_native(case, boltz2_params, reference_dir):
    dump = load_npz(case_path(reference_dir, case))
    feats = load_batch(reference_dir, case)
    run = hd.confidence_pairformer(boltz2_params)
    for i in range(dump["in/x_pred"].shape[0]):
        key = f"pairformer_stack/{i}"
        s, z = run(dump[f"{key}/args/0"], dump[f"{key}/args/1"], dump[f"{key}/kwargs/mask"],
                   dump[f"{key}/kwargs/pair_mask"])
        check(f"{case}/sample/{i}/pairformer/s", s, dump[f"{key}/out/0"], rtol=STACK_LIMIT, per_vector=STACK_LIMIT)
        check(f"{case}/sample/{i}/pairformer/z", z, dump[f"{key}/out/1"], rtol=STACK_LIMIT, per_vector=STACK_LIMIT)
    out = hd.confidence(boltz2_params, dump["in/s_inputs"], dump["in/s"], dump["in/z"], dump["in/x_pred"], feats,
                        dump["in/pdistogram"][:, :, :, 0], run)
    out = _flat(out) | {"confidence_score": hd.confidence_score(out)}
    for key in sorted(k.removeprefix("out/") for k in dump if k.startswith("out/")):
        check(f"{case}/module/{key}", out[key], dump[f"out/{key}"], rtol=STACK_LIMIT, per_vector=STACK_LIMIT)


def test_compute_ptms_pair_chains_keeps_native_column_row_orientation():
    """Chunked ``compute_ptms`` matches native ``(asym_id[:, None, :] == idx1) * (asym_id[:, :, None] == idx2)``."""
    feats, inputs = _two_chain_inputs(samples=2, seed=7, tokens=6)
    g = torch.Generator().manual_seed(11)
    logits = torch.randn(2, 6, 6, 64, generator=g)
    logits[:, :3, 3:, 0] += 8.0
    logits[:, 3:, :3, -1] += 8.0
    _, _, _, _, pair_chains = hd.compute_ptms(logits, inputs["x_pred"], feats, multiplicity=2)

    maski = hd.frame_mask(inputs["x_pred"], feats, multiplicity=2).reshape(-1, 6)
    mask_pad = feats["token_pad_mask"].repeat_interleave(2, 0)
    pad_pair = mask_pad[:, None, :] * mask_pad[:, :, None]
    asym_id = feats["asym_id"].repeat_interleave(2, 0)
    tm_val = hd._tm_value(feats, logits.shape[-1], logits.device, multiplicity=2)
    tm_exp = torch.sum(F.softmax(logits, dim=-1) * tm_val, dim=-1)
    for idx1 in (0, 1):
        for idx2 in (0, 1):
            mask = maski[:, :, None] * (asym_id[:, None, :] == idx1) * (asym_id[:, :, None] == idx2) * pad_pair
            want = (torch.sum(tm_exp * mask, dim=-1) / (torch.sum(mask, dim=-1) + 1e-5)).amax(dim=1)
            torch.testing.assert_close(pair_chains[idx1][idx2], want, atol=0.0, rtol=0.0)
    assert not torch.allclose(pair_chains[0][1], pair_chains[1][0], atol=1e-2)
