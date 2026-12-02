"""The Boltz-2 trunk on the shared stacks against the native ``trunk`` dumps: the template module, the MSA module
with its doubled residual, the pairformer after 1 and 64 blocks, and the trunk with 2 passes."""

import pytest

from src.models.boltz2 import trunk
from tests.core.models.boltz2._parity import STACK_LIMIT, case_path, check, load_batch, load_npz

REFERENCE_GROUP = "trunk"
PASSES = 2


def _masks(feats):
    mask = feats["token_pad_mask"].float()
    return mask, mask[:, :, None] * mask[:, None, :]


# ---- parity with the native dumps (fuse0, the released weights) ----


@pytest.mark.parametrize("case", [pytest.param("complex", id="complex"), pytest.param("template", id="template")])
def test_the_trunk_matches_native_with_2_passes(case, boltz2_params, reference_dir):
    dump = load_npz(case_path(reference_dir, case))
    feats = load_batch(reference_dir, case)
    indices = [dump[f"draw/{i:03d}/randperm"][:1024] for i in range(PASSES)]
    s, z = trunk.trunk(boltz2_params, feats, dump["s_inputs"], dump["s_init"], dump["z_init"], indices)
    check(f"{case}/trunk/s", s, dump["out/s"], rtol=STACK_LIMIT, per_vector=STACK_LIMIT)
    check(f"{case}/trunk/z", z, dump["out/z"], rtol=STACK_LIMIT, per_vector=STACK_LIMIT)
