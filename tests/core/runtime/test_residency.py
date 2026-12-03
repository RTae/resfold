"""CPU tests of ``src/runtime/residency.py``: the placement of each tensor, the copy plan and the rule check that refuses
a residency the bands cannot run. Each model's presets are tested beside the model, for AF3 in
``tests/core/models/af3/test_residency_presets.py``."""

import pytest

from src.runtime.legacy.residency import CopyPlan, Residency, TensorPlan

PLANS = (
    TensorPlan("pair", "trunk", "rows+columns", "update"),
    TensorPlan("pair", "diffusion", "rows", "read"),
    TensorPlan("operand", "trunk", "broadcast", "read"),
    TensorPlan("slabs", "trunk", "tiles", "write"),
)


def test_a_residency_places_each_tensor_and_reads_its_stage_depths():
    placements = {("pair", "trunk"): "pinned", ("pair", "diffusion"): "pageable", ("pair", "template"): "device"}
    residency = Residency(placements, chain="all", copy=CopyPlan(2, {"heads": 0}))
    residency.check(PLANS, stages=("trunk", "heads"))
    assert residency.pinned("pair", "trunk") and not residency.pinned("pair", "diffusion")
    assert residency.in_host("pair", "diffusion") and residency.placement("pair", "confidence") == "device"
    assert (residency.copy.depth("trunk"), residency.copy.depth("heads")) == (2, 0)
    # A device placement is the default, so it adds nothing: two equal plans compare equal.
    assert Residency({("pair", "template"): "device"}) == Residency() and CopyPlan().default
    # Keep or rebuild: a rebuilt tensor lives nowhere, and the copy plan holds the band of triangle multiplication.
    rebuilt = Residency(rebuilt=[("pair", "diffusion")], copy=CopyPlan(trimul_band_rows=256))
    rebuilt.check(PLANS)
    assert rebuilt.rebuilt == {("pair", "diffusion")} and rebuilt.copy.trimul_band_rows == 256
    assert not rebuilt.in_host("pair", "diffusion") and CopyPlan().trimul_band_rows is None
    # The tiles of the tile schedule read their tensor from host memory with chain none.
    Residency({("pair", "trunk"): "pinned", ("slabs", "trunk"): "pinned"}).check(PLANS)


@pytest.mark.parametrize(("residency", "error"), [
    pytest.param(Residency({("operand", "trunk"): "pinned"}), "stays on the device", id="broadcast"),
    pytest.param(Residency({("pair", "trunk"): "pinned", ("slabs", "trunk"): "pinned"}, chain="all"),
                 "with chain none only, not chain all", id="tiles-chained"),
    pytest.param(Residency({("pair", "confidence"): "pinned"}), "names no pair in confidence", id="no-row"),
    pytest.param(Residency({("pair", "diffusion"): "pinned"}, chain="all"), "rides on the update", id="chain"),
    pytest.param(Residency(banded={"sampler"}), "no sampler in bands", id="banded"),
    pytest.param(Residency(copy=CopyPlan(stages={"msa": 0})), "no stage msa", id="stage"),
    pytest.param(Residency({("pair", "diffusion"): "pageable"}, rebuilt={("pair", "diffusion")}),
                 "rebuilds pair in diffusion and keeps it nowhere", id="rebuilt-in-host"),
    pytest.param(Residency(rebuilt={("logits", "diffusion")}), "names no logits in diffusion", id="rebuilt-no-row"),
])
def test_the_check_refuses_a_residency_that_the_bands_cannot_run(residency, error):
    with pytest.raises(ValueError, match=error):
        residency.check(PLANS, stages=("trunk",))


@pytest.mark.parametrize("make", [
    pytest.param(lambda: Residency({("pair", "trunk"): "mapped"}), id="placement"),
    pytest.param(lambda: Residency(chain="small"), id="chain"),
    pytest.param(lambda: CopyPlan(-1), id="depth"),
    pytest.param(lambda: CopyPlan(trimul_band_rows=0), id="trimul-band"),
    pytest.param(lambda: Residency(rebuilt={("pair",)}), id="rebuilt"),
    pytest.param(lambda: TensorPlan("pair", "trunk", "blocks", "read"), id="access"),
])
def test_a_value_outside_the_vocabulary_is_refused(make):
    with pytest.raises(ValueError):
        make()
