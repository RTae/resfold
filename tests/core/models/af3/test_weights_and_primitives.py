import torch

from src.models.af3 import ParamScope, random_official_params


def test_random_params_match_the_inventory_and_scopes_slice_layers():
    params = random_official_params(seed=1)
    assert params.num_tensors() == 404 and params.num_elements() == 368_384_538
    trunk = ParamScope(params, "diffuser/evoformer/__layer_stack_no_per_layer_1/trunk_pairformer", layer=5)
    q = trunk.get("pair_attention1/q_projection", "weights")
    assert tuple(q.shape) == (4, 32, 128) and q.dtype == torch.bfloat16
    full = params.get("diffuser/evoformer/__layer_stack_no_per_layer_1/trunk_pairformer/pair_attention1/q_projection",
                      "weights")
    assert torch.equal(q, full[5])


