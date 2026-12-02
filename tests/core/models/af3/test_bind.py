"""The AF3 bindings make views only.

A binding runs per call, inside the adapter that reads the parameters. A copy or a cast there would add
an allocation and move the later ones, so every tensor field must share storage with a stored parameter.
"""

import dataclasses

import torch

from src.models.af3 import ParamScope, bind, random_official_params
from src.models.af3.templates import TEMPLATE_EMBEDDING_SCOPE, TEMPLATE_ITERATION_SUBSCOPE
from src.models.af3.trunk import CONFIDENCE_PAIRFORMER_SCOPE, MSA_STACK_SCOPE, TRUNK_PAIRFORMER_SCOPE


def _single_pair_logits(p):
    return bind.pair_logits(p, "single_pair_logits_norm", "single_pair_logits_projection")


_TEMPLATE_STACK = f"{TEMPLATE_EMBEDDING_SCOPE}/single_template_embedding/{TEMPLATE_ITERATION_SUBSCOPE}"
# (binding, module scope below the layer, or None for the layer itself): the modules that the fused
# stacks bind. Every layer has the pair track, a pairformer layer the single track, and an MSA stack
# layer the MSA track.
_PAIR = [
    (bind.triangle_multiplication, "triangle_multiplication_outgoing"),
    (bind.triangle_multiplication, "triangle_multiplication_incoming"),
    (bind.triangle_attention, "pair_attention1"),
    (bind.triangle_attention, "pair_attention2"),
    (bind.transition, "pair_transition"),
]
_SINGLE = [(_single_pair_logits, None), (bind.pair_bias_attention, None), (bind.transition, "single_transition")]
_MSA = [
    (bind.outer_product_mean, "outer_product_mean"),
    (bind.msa_attention, "msa_attention1"),
    (bind.transition, "msa_transition"),
]
_LAYERS = [
    (TRUNK_PAIRFORMER_SCOPE, 2, _PAIR + _SINGLE),
    (CONFIDENCE_PAIRFORMER_SCOPE, 1, _PAIR + _SINGLE),
    (MSA_STACK_SCOPE, 1, _PAIR + _MSA),
    (_TEMPLATE_STACK, 1, _PAIR),
]


def _bind_all(params):
    for scope, layer, bindings in _LAYERS:
        p = ParamScope(params, scope, layer=layer)
        for binding, sub in bindings:
            yield f"{scope}/{sub or ''} {binding.__name__}", binding(p if sub is None else p.child(sub))


def _tensor_fields(weights, prefix=""):
    for field in dataclasses.fields(weights):
        value = getattr(weights, field.name)
        if isinstance(value, torch.Tensor):
            yield prefix + field.name, value
        elif dataclasses.is_dataclass(value):
            yield from _tensor_fields(value, f"{prefix}{field.name}.")


def test_every_bound_tensor_is_a_view_of_a_stored_parameter():
    params = random_official_params(seed=0)
    stored = {t.untyped_storage().data_ptr(): t.dtype for leaves in params.tree.values() for t in leaves.values()}
    checked = 0
    for name, weights in _bind_all(params):
        for field, t in _tensor_fields(weights):
            assert stored.get(t.untyped_storage().data_ptr()) == t.dtype, f"{name}: {field} is a copy"
            checked += 1
    assert checked


