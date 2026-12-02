"""Parity of the OpenFold3 trunk against native v0.5.0: each operation and block (``ops`` dumps, which carry their
own weights), then the trunk stages of two passes (``trunk`` dumps, with the released weights).

The ``pad`` cases pad 5 tokens and the ``asym`` cases hold an asymmetric pair mask. Native multiplies the pair,
single and template transitions by their masks (``benchmarks-models/openfold3/openfold3/core/model/layers/transition.py:267-276``). The
port passes no mask there, as inference has no padded token (``src/models/openfold3/trunk.py``), so a block's output
is compared on the token pairs that every mask keeps. A standalone transition takes the native mask.
"""

import pytest
import torch

from src.models.openfold3 import bind
from src.models.openfold3.trunk import (
    FLOAT32_POLICY,
    Draws,
    trunk,
    trunk_conventions,
    unbatch,
)
from src.runtime.policy import FastPolicy
from src.stacks import gpu
from tests.ports.models.openfold3.parity import RELEASE, STACK_LIMIT, check, load_dump

POLICY = FLOAT32_POLICY
CONV = trunk_conventions(RELEASE)
MASKS = ("asym", "pad")


def _op(name: str, mask: str):
    arrays, meta = load_dump("ops", f"{name}_{mask}")
    module = meta["module"]
    params = bind.repack({f"{module}.{key[2:]}": t for key, t in arrays.items() if key.startswith("w/")},
                         release=RELEASE)
    return arrays, params.scope(module)


def _in(arrays, name):
    return arrays[f"in/{name}"][0].float()


def _kept_pairs(pair_mask):
    return pair_mask.bool()


@pytest.mark.parametrize("mask", [pytest.param("asym", id="asym")])
def test_template_block(mask):
    arrays, p = _op("template_block", mask)
    t, pair_mask = arrays["in/t"][0, 0].float(), arrays["in/mask"][0, 0].float()
    got = gpu.pairformer_iteration(bind.template_block(p), t, pair_mask, policy=POLICY, conventions=CONV)
    check(f"template_block_{mask}", got, arrays["out"][0, 0], per_vector=STACK_LIMIT, select=_kept_pairs(pair_mask))


@pytest.mark.parametrize("mask", MASKS)
def test_pairformer_block(mask):
    arrays, p = _op("pairformer_block", mask)
    s, z = _in(arrays, "s"), _in(arrays, "z")
    single_mask, pair_mask = _in(arrays, "single_mask"), _in(arrays, "pair_mask")
    got_z, got_s = gpu.pairformer_iteration(bind.pairformer_block(p), z, pair_mask, s, single_mask, policy=POLICY,
                                            conventions=CONV)
    check(f"pairformer_block_{mask}_z", got_z, arrays["out/1"][0], per_vector=STACK_LIMIT,
          select=_kept_pairs(pair_mask))
    if mask == "pad":   # an asymmetric pair mask also changes the single track through the masked transition
        check(f"pairformer_block_{mask}_s", got_s, arrays["out/0"][0], per_vector=STACK_LIMIT,
              select=single_mask.bool())


@pytest.mark.parametrize(("last", "mask"), [
    pytest.param(False, "asym", id="False-asym"),
    pytest.param(True, "pad", id="True-pad"),
])
def test_msa_block(last, mask):
    name = "msa_block_last" if last else "msa_block"
    arrays, p = _op(name, mask)
    m, z = _in(arrays, "m"), _in(arrays, "z")
    msa_mask, pair_mask = _in(arrays, "msa_mask"), _in(arrays, "pair_mask")
    got_m, got_z = gpu.msa_iteration(bind.msa_block(p), m, z, msa_mask, pair_mask, policy=POLICY, conventions=CONV,
                                     skip_msa_update=last)
    check(f"{name}_{mask}_z", got_z, arrays["out/1"][0], per_vector=STACK_LIMIT, select=_kept_pairs(pair_mask))
    check(f"{name}_{mask}_m", got_m, arrays["out/0"][0], per_vector=STACK_LIMIT)


TRUNK_CASES = ("peptide", "protein", "complex", "peptide_deep")


def _batch(case):
    arrays, _ = load_dump("batch", case, weights=False)
    return unbatch(arrays)


@pytest.mark.parametrize("case", [
    pytest.param("complex", id="complex"),
    pytest.param("peptide_deep", id="peptide_deep"),
])
def test_trunk_two_passes(of3_params, case):
    arrays, meta = load_dump("trunk", case)
    batch = _batch(case)
    draws = [arrays[key][...] for key in sorted(k for k in arrays if k.startswith("draw/"))]
    stages = {}

    def keep(name, cycle, value):   # the stacks update the pair in place, so keep a copy of each stage
        stages[(name, cycle)] = tuple(t.clone() for t in value) if isinstance(value, tuple) else value.clone()

    s, z = trunk(of3_params, batch, arrays["input_embedder/0/out/0"][0], num_passes=2, draws=Draws(iter(draws)),
                 on_stage=keep)
    for cycle in range(2):
        check(f"trunk_{case}_template_{cycle}", stages[("template", cycle)],
              arrays[f"template_embedder/{cycle}/in/z"][0] + arrays[f"template_embedder/{cycle}/out"][0],
              per_vector=STACK_LIMIT)
        check(f"trunk_{case}_msa_module_{cycle}", stages[("msa_module", cycle)],
              arrays[f"msa_module/{cycle}/out"][0], per_vector=STACK_LIMIT)
        got_s, got_z = stages[("pairformer", cycle)]
        check(f"trunk_{case}_pairformer_s_{cycle}", got_s, arrays[f"pairformer_stack/{cycle}/out/0"][0],
              per_vector=STACK_LIMIT)
        check(f"trunk_{case}_pairformer_z_{cycle}", got_z, arrays[f"pairformer_stack/{cycle}/out/1"][0],
              per_vector=STACK_LIMIT)
    check(f"trunk_{case}_s", s, arrays["out/s"][0], per_vector=STACK_LIMIT)
    check(f"trunk_{case}_z", z, arrays["out/z"][0], per_vector=STACK_LIMIT)


needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
TRITON_POLICY = FastPolicy(backend="triton", dtype=torch.float32)


@pytest.mark.cuda
@needs_gpu
@pytest.mark.parametrize(("name", "mask"), [
    pytest.param("pairformer_block", "asym", id="pairformer_block-asym"),
    pytest.param("msa_block", "pad", id="msa_block-pad"),
])
def test_blocks_on_the_fused_kernels(name, mask):
    """Each block on the fused Triton kernels in float32 with TF32 off, against the native CPU dump."""
    torch.backends.cuda.matmul.allow_tf32 = False
    arrays, meta = load_dump("ops", f"{name}_{mask}")
    module = meta["module"]
    params = bind.repack({f"{module}.{key[2:]}": t for key, t in arrays.items() if key.startswith("w/")},
                         release=RELEASE).to("cuda")
    p = params.scope(module)
    if name == "template_block":
        t, pair_mask = arrays["in/t"][0, 0].cuda(), arrays["in/mask"][0, 0].cuda()
        got = gpu.pairformer_iteration(bind.template_block(p), t, pair_mask, policy=TRITON_POLICY, conventions=CONV)
        check(f"cuda_{name}_{mask}", got, arrays["out"][0, 0], per_vector=STACK_LIMIT, select=pair_mask.bool().cpu())
        return
    z, pair_mask = arrays["in/z"][0].cuda(), arrays["in/pair_mask"][0].cuda()
    select = pair_mask.bool().cpu()
    if name == "pair_block":
        got = z.clone()
        gpu.pair_updates(bind.pair_updates(p), got, pair_mask, TRITON_POLICY, CONV)
        check(f"cuda_{name}_{mask}", got, arrays["out"][0], per_vector=STACK_LIMIT, select=select)
    elif name == "pairformer_block":
        got_z, _ = gpu.pairformer_iteration(bind.pairformer_block(p), z, pair_mask, arrays["in/s"][0].cuda(),
                                            arrays["in/single_mask"][0].cuda(), policy=TRITON_POLICY,
                                            conventions=CONV)
        check(f"cuda_{name}_{mask}_z", got_z, arrays["out/1"][0], per_vector=STACK_LIMIT, select=select)
    else:
        got_m, got_z = gpu.msa_iteration(bind.msa_block(p), arrays["in/m"][0].cuda(), z,
                                         arrays["in/msa_mask"][0].cuda(), pair_mask, policy=TRITON_POLICY,
                                         conventions=CONV, skip_msa_update=name == "msa_block_last")
        check(f"cuda_{name}_{mask}_z", got_z, arrays["out/1"][0], per_vector=STACK_LIMIT, select=select)
        check(f"cuda_{name}_{mask}_m", got_m, arrays["out/0"][0], per_vector=STACK_LIMIT)
