"""The Boltz-2 checkpoint reader, its checks and the repacks of ``bind``, on synthetic and random weights."""

import json

import pytest
import torch

from src.models.boltz2 import bind
from src.models.boltz2.weights import (
    BOUNDARIES_KEY,
    inventory,
    load_params,
    native_boundaries,
    random_params,
    sha256,
    sidecar_path,
)

RELEASE_KEYS = 5102
RELEASE_PARAMETERS = 521_047_871
TWINS = 33  # AdaLN-zero gates stored twice: 24 token-transformer and 9 atom-transformer layers


def _randn(*shape, generator):
    return torch.randn(*shape, generator=generator, dtype=torch.float64)


def _tiny_state(c=4, seed=0):
    """One block of each layout that ``bind.repack`` touches, with non-trivial LayerNorm scales and offsets."""
    g = torch.Generator().manual_seed(seed)
    state = {}
    for side in ("out", "in"):
        m = f"pairformer_module.layers.0.tri_mul_{side}"
        state |= {f"{m}.norm_in.weight": 1 + _randn(c, generator=g), f"{m}.norm_in.bias": _randn(c, generator=g),
                  f"{m}.p_in.weight": _randn(2 * c, c, generator=g), f"{m}.g_in.weight": _randn(2 * c, c, generator=g),
                  f"{m}.norm_out.weight": 1 + _randn(c, generator=g), f"{m}.norm_out.bias": _randn(c, generator=g),
                  f"{m}.p_out.weight": _randn(c, c, generator=g), f"{m}.g_out.weight": _randn(c, c, generator=g)}
    t = "pairformer_module.layers.0.transition_z"
    state |= {f"{t}.norm.weight": 1 + _randn(c, generator=g), f"{t}.norm.bias": _randn(c, generator=g),
              f"{t}.fc1.weight": _randn(3 * c, c, generator=g), f"{t}.fc2.weight": _randn(3 * c, c, generator=g),
              f"{t}.fc3.weight": _randn(c, 3 * c, generator=g)}
    for layer in range(3):
        p = f"{bind.TOKEN_BIAS_PREFIX}.{layer}"
        state |= {f"{p}.0.weight": 1 + _randn(c, generator=g), f"{p}.0.bias": _randn(c, generator=g),
                  f"{p}.1.weight": _randn(2, c, generator=g)}
    a = "structure_module.score_model.token_transformer.layers.0"
    gate, gate_bias = _randn(c, c, generator=g), _randn(c, generator=g)
    state |= {f"{a}.output_projection_linear.weight": gate, f"{a}.output_projection_linear.bias": gate_bias,
              f"{a}.output_projection.0.weight": gate, f"{a}.output_projection.0.bias": gate_bias}
    return {key: t.float() for key, t in state.items()} | {BOUNDARIES_KEY: native_boundaries()}


def _write(tmp_path, state):
    path = tmp_path / "tiny.state_dict.pt"
    torch.save(state, path)
    sidecar_path(path).write_text(json.dumps({"state_dict_sha256": sha256(path)}))
    return path


def test_the_reader_refuses_a_wrong_sha256(tmp_path):
    state = _tiny_state()
    path = _write(tmp_path, state)
    sidecar_path(path).write_text(json.dumps({"state_dict_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="SHA-256"):
        load_params(path, expected=inventory(state))
    sidecar_path(path).unlink()
    with pytest.raises(FileNotFoundError, match="sidecar"):
        load_params(path, expected=inventory(state))


def test_the_reader_names_every_missing_and_extra_key(tmp_path):
    state = _tiny_state()
    expected = inventory(state)
    missing = "pairformer_module.layers.0.transition_z.norm.bias"
    extra = "pairformer_module.layers.0.not_in_boltz.weight"
    changed = {key: t for key, t in state.items() if key != missing} | {extra: torch.zeros(2)}
    with pytest.raises(KeyError) as error:
        load_params(_write(tmp_path, changed), expected=expected)
    assert missing in str(error.value) and extra in str(error.value)


def test_the_reader_refuses_a_wrong_shape_twins_that_differ_and_other_boundaries(tmp_path):
    state = _tiny_state()
    expected = inventory(state)
    twin = "structure_module.score_model.token_transformer.layers.0.output_projection.0.bias"
    for key, value, error in (
        (twin, state[twin] + 1, "twins"),
        (BOUNDARIES_KEY, torch.linspace(2, 21, 63), "boundaries"),
        ("pairformer_module.layers.0.transition_z.norm.bias", torch.zeros(5), "shapes"),
    ):
        folder = tmp_path / error
        folder.mkdir()
        with pytest.raises(ValueError, match=error):
            load_params(_write(folder, state | {key: value}), expected=expected)


@pytest.fixture(scope="module")
def released_shapes():
    return random_params(seed=1)


def test_random_params_match_the_release_inventory(released_shapes):
    params = released_shapes
    assert params.num_tensors() == RELEASE_KEYS - 1  # the boundaries buffer is dropped
    assert params.num_elements() == RELEASE_PARAMETERS - 63
    assert len(params.packed) == 156 + 158 + 1  # triangle multiplications, transitions, the token-bias fold
    assert len(bind.repack(params.tensors)) == len(params.packed)
    assert torch.equal(params.get("pairformer_module.layers.5.pre_norm_s.weight"), torch.ones(384))
    assert torch.equal(params.get("pairformer_module.layers.5.pre_norm_s.bias"), torch.zeros(384))
    gate = params.get("structure_module.score_model.atom_attention_decoder.atom_decoder.diffusion_transformer"
                      ".layers.2.output_projection_linear.weight")
    assert gate.abs().max() > 0  # random where native starts from zeros
    fourier = params.get("structure_module.score_model.single_conditioner.fourier_embed.proj.weight")
    assert 0.5 < fourier.std() < 1.5
    from src.models.boltz2.weights import twin_keys

    assert len({key.rsplit(".", 1)[0] for key, _ in twin_keys(params.tensors)}) == TWINS


