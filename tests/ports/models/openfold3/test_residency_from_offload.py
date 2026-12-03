"""CPU tests of the OpenFold3 port's residency and fold switches of an offload list (``offload.residency_from_offload``,
``model._switches``): each list gives those of the driver's flags that spell it."""

import pytest

from src.models.openfold3 import model, offload
from src.models.openfold3.offload_rules import RULES
from src.runtime.legacy.offload_list import Item, Offload, parse
from tests.core.models.af3.test_offload_golden import literal

EVERY = "pair:trunk+diffusion+confidence"


# Step A's residency of each list, offload.residency_of of the phases that spell it, taken before the rename: (the
# placements as (tensor, phase, placement), the chain, the outputs in bands, the prefetch depth), as the AF3
# golden freezes it
STEP_A = {
    ("none", None): (
        (),
        "none", (), 1),
    ("pair:diffusion+confidence", None): (
        (
            ("pair", "confidence", "pinned"),
            ("pair", "diffusion", "pinned"),
        ),
        "none", ("sampler",), 1),
    (EVERY, None): (
        (
            ("confidence_pair", "confidence", "pinned"),
            ("pair", "confidence", "pinned"),
            ("pair", "diffusion", "pinned"),
            ("pair", "template", "pinned"),
            ("pair", "trunk", "pinned"),
            ("pair_inputs", "trunk", "pageable"),
            ("template_activations", "template", "pinned"),
            ("template_sum", "template", "pinned"),
        ),
        "all", ("sampler",), 1),
    (EVERY, "none"): (
        (
            ("confidence_pair", "confidence", "pinned"),
            ("pair", "confidence", "pinned"),
            ("pair", "diffusion", "pinned"),
            ("pair", "template", "pinned"),
            ("pair", "trunk", "pinned"),
            ("pair_inputs", "trunk", "pageable"),
            ("template_activations", "template", "pinned"),
            ("template_sum", "template", "pinned"),
        ),
        "none", ("sampler",), 1),
}


@pytest.mark.parametrize(("text", "chain"), list(STEP_A))
def test_each_list_gives_the_residency_of_step_a(text, chain):
    """The residency of each list equals step A's, frozen, so the test holds after step A's functions go."""
    residency = offload.residency_from_offload(parse(text, RULES, mode="store", chain=chain))
    assert literal(residency) == STEP_A[(text, chain)]


def test_an_item_that_the_port_does_not_run_is_refused():
    with pytest.raises(ValueError, match="pair:diffusion"):
        offload.residency_from_offload(Offload((Item("pair", ("diffusion",)),)))


# The phases of fold's offload_whole that today's flags of each list gave (offload.offload_whole_phases of
# --offload-whole and --offload-whole-phases), taken before those flags go
@pytest.mark.parametrize(("text", "chain", "phases"), [
    ("none", None, ()),
    ("pair:diffusion+confidence", None, ("diffusion", "confidence")),
    (EVERY, None, ("diffusion", "confidence", "template", "trunk", "chained")),
    (EVERY, "none", ("diffusion", "confidence", "template", "trunk")),
])
def test_each_list_gives_the_fold_switches_of_its_flags(text, chain, phases):
    """The switches that ``fold`` reads from the residency of each list (``model._switches``) are the phases of
    ``fold``'s keyword that today's flags of the same configuration gave, frozen."""
    listed = parse(text, RULES, mode="store", chain=chain)
    assert model._switches(offload.residency_from_offload(listed)) == phases
