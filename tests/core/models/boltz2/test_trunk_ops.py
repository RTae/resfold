"""The shared operations under Boltz-2's conventions and bindings against the native ``ops`` dumps.

Each dump holds its module's own weights (``param/``), so these tests need no checkpoint. The inputs have padded
rows and asymmetric masks."""

import pytest
import torch

from src.models.boltz2 import bind, trunk
from src.models.boltz2.weights import Boltz2Params
from src.runtime.policy import FastPolicy
from src.stacks import gpu
from tests.core.models.boltz2._parity import case_path, check, load_npz

REFERENCE_GROUP = "ops"
CONV = trunk.BOLTZ2_TRUNK_CONVENTIONS
POLICY = trunk.PARITY_POLICY
PF = "pairformer_module.layers.0"
MSA = "msa_module.layers.0"
TPL = "template_module.pairformer.layers.0"


def _load(reference_dir, case):
    dump = load_npz(case_path(reference_dir, case))
    tensors = {k.removeprefix("param/"): v for k, v in dump.items() if k.startswith("param/")}
    params = Boltz2Params(tensors, bind.repack(tensors))
    return {k.removeprefix("in/"): v[0] for k, v in dump.items() if k.startswith("in/")}, dump, params


def _real(x, pair_mask):
    """``x`` at the real tokens only: ``[N, C]``, ``[S, N, C]`` or ``[N, N, C]``. A token whose pair mask row is all
    zero is padding. Native and the shared operations differ there by design: native's additive 1e6 against 1e9
    in the MSA averaging, and the order of the mask and bias adds of a fully masked triangle attention row, which
    native leaves nonuniform. Real tokens never read a padded row, as every operation masks the padded keys."""
    real = pair_mask.any(-1)
    if x.ndim == 3 and x.shape[0] == x.shape[1] == real.shape[0]:
        return x[real][:, real]
    return x[..., real, :]


def test_pairformer_layer(reference_dir):
    x, dump, params = _load(reference_dir, "pairformer_layer")
    w = trunk.pairformer_block(params.scope(PF))
    z, s = gpu.pairformer_iteration(w, x["z"], x["pair_mask"], x["s"], x["token_mask"], policy=POLICY,
                                    conventions=CONV)
    check("ops/pairformer_layer/s", _real(s, x["pair_mask"]), _real(dump["out/0"][0], x["pair_mask"]))
    check("ops/pairformer_layer/z", _real(z, x["pair_mask"]), _real(dump["out/1"][0], x["pair_mask"]))


def test_msa_layer(reference_dir):
    x, dump, params = _load(reference_dir, "msa_layer")
    m, z = gpu.msa_iteration(trunk.msa_block(params.scope(MSA)), x["m"], x["z"], x["msa_mask"], x["pair_mask"],
                             policy=POLICY, conventions=CONV)
    check("ops/msa_layer/z", _real(z, x["pair_mask"]), _real(dump["out/0"][0], x["pair_mask"]))
    check("ops/msa_layer/m", _real(m, x["pair_mask"]), _real(dump["out/1"][0], x["pair_mask"]))


@pytest.mark.parametrize("case,prefix,key", [("template_layer", TPL, "z64")])
def test_pair_only_layer(case, prefix, key, reference_dir):
    x, dump, params = _load(reference_dir, case)
    w = trunk.pairformer_block(params.scope(prefix), single=False)
    z = gpu.pairformer_iteration(w, x[key], x["pair_mask"], policy=POLICY, conventions=CONV)
    check(f"ops/{case}", _real(z, x["pair_mask"]), _real(dump["out"][0], x["pair_mask"]))


@pytest.mark.cuda
@pytest.mark.parametrize("case", ["pairformer_layer", "msa_layer"])
def test_the_triton_layers_match_native_in_float32(case, reference_dir):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA and Triton")
    torch.backends.cuda.matmul.allow_tf32 = False
    x, dump, params = _load(reference_dir, case)
    x = {k: v.cuda() for k, v in x.items()}
    params = params.to("cuda")
    policy = FastPolicy(backend="triton", dtype=torch.float32)
    mask = x["pair_mask"].cpu()
    if case == "pairformer_layer":
        z, s = gpu.pairformer_iteration(trunk.pairformer_block(params.scope(PF)), x["z"], x["pair_mask"], x["s"],
                                        x["token_mask"], policy=policy, conventions=CONV)
        got = {"out/0": s, "out/1": z}
    elif case == "msa_layer":
        m, z = gpu.msa_iteration(trunk.msa_block(params.scope(MSA)), x["m"], x["z"], x["msa_mask"], x["pair_mask"],
                                 policy=policy, conventions=CONV)
        got = {"out/0": z, "out/1": m}
    else:
        prefix, key = (f"{MSA}.pairformer_layer", "z") if case == "pair_only_layer" else (TPL, "z64")
        got = {"out": gpu.pairformer_iteration(trunk.pairformer_block(params.scope(prefix), single=False), x[key],
                                               x["pair_mask"], policy=policy, conventions=CONV)}
    for key, value in got.items():
        check(f"cuda/ops/{case}/{key}", _real(value.cpu(), mask), _real(dump[key][0], mask))
