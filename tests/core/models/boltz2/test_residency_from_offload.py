"""CPU tests of the Boltz-2 port's residency and fold switches of an offload list (``model.residency_from_offload``,
``model._switches``): each list gives those of the driver's flags that spell it."""

import pytest

from src.models.boltz2 import model
from src.models.boltz2.offload_rules import RULES
from src.runtime.legacy.offload_list import Item, Offload, parse
from tests.core.models.af3.test_offload_golden import literal

EVERY = "pair:trunk+diffusion+confidence"


# Step A's residency of each list, model.residency_of of the phases that spell it, taken before the rename: (the
# placements as (tensor, phase, placement), the chain, the outputs in bands, the prefetch depth), as the AF3
# golden freezes it
STEP_A = {
    ("none", None): (
        (),
        "none", (), 1),
    ("pair:diffusion", None): (
        (
            ("pair", "diffusion", "pageable"),
        ),
        "none", (), 1),
    ("pair:diffusion+confidence", None): (
        (
            ("distogram_logits", "distogram", "pageable"),
            ("pair", "confidence", "pinned"),
            ("pair", "diffusion", "pinned"),
            ("pair", "distogram", "pinned"),
        ),
        "none", (), 1),
    (EVERY, None): (
        (
            ("confidence_pair", "confidence", "pinned"),
            ("distogram_logits", "distogram", "pageable"),
            ("pair", "confidence", "pinned"),
            ("pair", "diffusion", "pinned"),
            ("pair", "distogram", "pinned"),
            ("pair", "template", "pinned"),
            ("pair", "trunk", "pinned"),
        ),
        "all", (), 1),
    (EVERY, "none"): (
        (
            ("confidence_pair", "confidence", "pinned"),
            ("distogram_logits", "distogram", "pageable"),
            ("pair", "confidence", "pinned"),
            ("pair", "diffusion", "pinned"),
            ("pair", "distogram", "pinned"),
            ("pair", "template", "pinned"),
            ("pair", "trunk", "pinned"),
        ),
        "none", (), 1),
}


@pytest.mark.parametrize(("text", "chain"), list(STEP_A))
def test_each_list_gives_the_residency_of_step_a(text, chain):
    """The residency of each list equals step A's, frozen, so the test holds after step A's functions go."""
    residency = model.residency_from_offload(parse(text, RULES, mode="store", chain=chain))
    assert literal(residency) == STEP_A[(text, chain)]


def test_an_item_that_the_port_does_not_run_is_refused():
    with pytest.raises(ValueError, match="logits:diffusion"):
        model.residency_from_offload(Offload((Item("logits", ("diffusion",)),)))


# The keywords of fold that today's flags of each list gave (model.offload_whole_phases of --offload-whole and
# --offload-whole-phases, and --offload-diffusion), taken before those flags go
@pytest.mark.parametrize(("text", "chain", "want"), [
    ("none", None, {"offload_diffusion": False, "offload_whole": ()}),
    ("pair:diffusion", None, {"offload_diffusion": True, "offload_whole": ()}),
    ("pair:diffusion+confidence", None, {"offload_diffusion": False, "offload_whole": ("diffusion", "confidence")}),
    (EVERY, None, {"offload_diffusion": False, "offload_whole": ("diffusion", "confidence", "template", "trunk", "chained")}),
    (EVERY, "none", {"offload_diffusion": False, "offload_whole": ("diffusion", "confidence", "template", "trunk")}),
])
def test_each_list_gives_the_fold_switches_of_its_flags(text, chain, want):
    """The switches that ``fold`` reads from the residency of each list (``model._switches``, and the pair in ordinary
    host memory) are the keywords of ``fold`` that today's flags of the same configuration gave, frozen."""
    residency = model.residency_from_offload(parse(text, RULES, mode="store", chain=chain))
    got = {"offload_diffusion": residency.placement("pair", "diffusion") == "pageable",
           "offload_whole": model._switches(residency)}
    assert got == want
