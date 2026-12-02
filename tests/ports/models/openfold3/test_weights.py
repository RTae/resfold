"""The OpenFold3 checkpoint reader, its checks and the repacks of ``bind``, on random and released weights."""

import pytest
import torch
import torch.nn.functional as F

from src.kernels.triangle_multiplication import reference_triangle_multiplication
from src.models.openfold3 import bind
from src.models.openfold3.weights import (
    inventory,
    load_params,
    random_params,
)

RELEASE_KEYS = 4890
TWINS = 740  # every tensor of diffusion_module, stored again under sample_diffusion.diffusion_module


@pytest.fixture(scope="module")
def params():
    return random_params(seed=1)


def _native_trimul(z, mask, t: dict, outgoing: bool):
    """``TriangleMultiplicativeUpdate`` (``triangular_multiplicative_update.py:655-760``), transcribed."""
    x = F.layer_norm(z, z.shape[-1:], t["layer_norm_in.weight"], t["layer_norm_in.bias"])
    m = mask[..., None]
    a = m * torch.sigmoid(F.linear(x, t["linear_a_g.weight"])) * F.linear(x, t["linear_a_p.weight"])
    b = m * torch.sigmoid(F.linear(x, t["linear_b_g.weight"])) * F.linear(x, t["linear_b_p.weight"])
    p = torch.einsum("ikc,jkc->ijc", a, b) if outgoing else torch.einsum("kic,kjc->ijc", a, b)
    p = F.layer_norm(p, p.shape[-1:], t["layer_norm_out.weight"], t["layer_norm_out.bias"])
    return F.linear(p, t["linear_z.weight"]) * torch.sigmoid(F.linear(x, t["linear_g.weight"]))


@pytest.mark.parametrize("outgoing", [True, False])
def test_the_trimul_repack_matches_the_native_layout(outgoing):
    g = torch.Generator().manual_seed(3)
    c, n = 8, 6
    side = "out" if outgoing else "in"
    names = ("linear_a_p", "linear_a_g", "linear_b_p", "linear_b_g", "linear_g", "linear_z")
    t = {f"{name}.weight": torch.randn(c, c, generator=g, dtype=torch.float64) for name in names}
    t |= {f"layer_norm_{s}.weight": 1 + torch.randn(c, generator=g, dtype=torch.float64) for s in ("in", "out")}
    t |= {f"layer_norm_{s}.bias": torch.randn(c, generator=g, dtype=torch.float64) for s in ("in", "out")}
    prefix = f"pairformer_stack.blocks.0.pair_stack.tri_mul_{side}"
    params = bind.repack({f"{prefix}.{key}": value for key, value in t.items()})
    w = bind.triangle_multiplication(params.scope(prefix))
    z = torch.randn(n, n, c, generator=g, dtype=torch.float64)
    mask = (torch.rand(n, n, generator=g) > 0.2).double()
    got = reference_triangle_multiplication(z, mask, w, outgoing=outgoing, fast_variance=False)
    # The reference computes its LayerNorms in float32, so the bound is float32 rounding.
    torch.testing.assert_close(got.double(), _native_trimul(z, mask, t, outgoing), rtol=1e-5, atol=1e-5)


def test_the_reader_refuses_another_file_and_a_changed_twin(tmp_path):
    inv = {"version_tensor": [[3], "float32"], "a.weight": [[2, 2], "float32"],
           "diffusion_module.x.weight": [[2], "float32"], "sample_diffusion.diffusion_module.x.weight": [[2], "float32"]}
    state = {"version_tensor": torch.tensor([2.0, 0.0, 0.0]), "a.weight": torch.ones(2, 2),
             "diffusion_module.x.weight": torch.ones(2), "sample_diffusion.diffusion_module.x.weight": torch.ones(2)}
    path = tmp_path / "tiny.pt"
    torch.save(state, path)
    with pytest.raises(ValueError, match="SHA-256"):
        load_params(path, expected=inv)
    loaded = load_params(path, expected_sha256=None, expected=inv)
    assert sorted(loaded.tensors) == ["a.weight", "diffusion_module.x.weight"]
    assert inventory(state) == inv
    torch.save(state | {"sample_diffusion.diffusion_module.x.weight": torch.zeros(2)}, path)
    with pytest.raises(ValueError, match="differ"):
        load_params(path, expected_sha256=None, expected=inv)
    torch.save(state | {"version_tensor": torch.tensor([1.0, 0.0, 0.0])}, path)
    with pytest.raises(ValueError, match="version_tensor"):
        load_params(path, expected_sha256=None, expected=inv)
    torch.save({k: v for k, v in state.items() if k != "a.weight"}, path)
    with pytest.raises(KeyError, match="missing"):
        load_params(path, expected_sha256=None, expected=inv)


