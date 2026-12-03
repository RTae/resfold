"""The pair products of the Boltz-2 fold in row bands, the same in every mode (owner decision 419).

A spy records every matrix product of the port's own code (``boltz2_spy.py``). The shared stacks, the fused transitions
and the fixed-tile projection of the token logits stay out of it: their Triton kernels act on each token pair on its own
(``src/runtime/pair_stream.py:14-25``). The folds run the reduced random weights of ``tests/helpers/boltz2_batch.py`` at
40 tokens in bands of 16 rows (a tail band of 8) and at 52 tokens (a tail band of 4), so a band is never the whole grid.
"""

import pytest
import torch

from src.models.boltz2 import diffusion as dm
from src.models.boltz2 import heads, model, trunk
from src.models.boltz2.offload_rules import RULES
from src.runtime import memory
from src.runtime.legacy.offload_list import parse
from src.runtime.legacy.residency import CopyPlan
from src.runtime.pair_stream import PairStream
from tests.helpers.boltz2_batch import SMALL_CONFIG, small_params, tiny_batch

BAND = 16
LENGTHS = (40, 52)


@pytest.fixture(scope="module")
def small():
    return small_params()


def _fold(params, feats, *, mode="store", precision=None, **kwargs):
    """A reduced fold: two passes, three sampling steps and two samples, with fixed draws."""
    g = torch.Generator().manual_seed(0)
    precision = precision or model.Boltz2Precision("fp32", band_rows=BAND)
    return model.fold(params, feats, recycling_steps=1, sampling_steps=3, samples=2, mode=mode,
                      msa_indices=model.msa_indices_for_passes(feats, 2, g), draws=dm.SamplerDraws(generator=g),
                      precision=precision, config=SMALL_CONFIG, **kwargs)


# ---- the whole-run offload: every mode issues the same products and gives the same bits ----

# Each fold of a family: the mode and its offload list (src/runtime/offload_list.py), which the fold takes. Store mode
# without the offload is the reference.
# "store+offload" is the pair after the trunk (decision 421) and "recompute+offload" the pair in every phase (decision
# 422).
LISTS = {
    "store": ("store", "none"),
    "recompute": ("recompute", "none"),
    "store+offload": ("store", "pair:diffusion+confidence"),
    "recompute+offload": ("recompute", "pair:trunk+diffusion+confidence"),
    "store+whole": ("store", "pair:trunk+diffusion+confidence"),
}
FOLDS = {name: (mode, parse(text, RULES, mode=mode)) for name, (mode, text) in LISTS.items()}
WHOLE = FOLDS["store+whole"][1]
FOUR_MODES = ("store", "recompute", "store+offload", "recompute+offload")
PRECISIONS = {"fp32": model.Boltz2Precision("fp32", band_rows=BAND),
              "native": model.Boltz2Precision("native", "torch", band_rows=BAND)}


class _Grids:
    """Records the host grids that the fold makes."""

    def __init__(self, monkeypatch):
        grids = self.grids = []

        class Recording(model.HostGrid):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                grids.append(self)

        # memory: the shared whole move of the pair after the trunk (memory.to_host_grid)
        for module in (model, trunk, heads, memory):
            monkeypatch.setattr(module, "HostGrid", Recording)


def _grid_count(offload) -> int:
    """The host grids of a fold: two in the trunk and one for the confidence pair with the pair in host memory in the
    trunk, one for the trunk pair after the trunk, none without a pair item in page-locked memory."""
    pair = offload.phases("pair")
    if "trunk" in pair:
        return 3
    return 1 if "confidence" in pair else 0


def _flat(out: dict) -> dict:
    flat = {k: v for k, v in out.items() if k != "pair_chains_iptm"}
    for i, row in out["pair_chains_iptm"].items():
        flat |= {f"pair_chains_iptm/{i}/{j}": v for j, v in row.items()}
    return flat


def _assert_same_outputs(got: dict, want: dict, label: str) -> None:
    got, want = _flat(got), _flat(want)
    assert set(got) == set(want), label
    for key, value in want.items():
        other = got[key]
        assert other.dtype == value.dtype and other.shape == value.shape, f"{label}: {key}"
        assert torch.equal(other.cpu(), value.cpu()), f"{label}: {key} differs"


@pytest.mark.slow
@pytest.mark.parametrize(("n", "precision", "folds"), [
    pytest.param(40, "fp32", ("store", "recompute", "store+offload", "recompute+offload", "store+whole"),
                 id="40-fp32"),
])
def test_four_modes_give_identical_arrays_on_the_cpu(small, monkeypatch, n, precision, folds):
    """Every output of every fold equals store mode's bit for bit, and the offload's host grids are closed."""
    feats = tiny_batch(n)
    want = _fold(small, feats, precision=PRECISIONS[precision])
    for name in folds:
        mode, offload = FOLDS[name]
        recorder = _Grids(monkeypatch)
        got = _fold(small, feats, mode=mode, offload=offload, precision=PRECISIONS[precision])
        _assert_same_outputs(got, want, f"{name} N={n} {precision}")
        assert len(recorder.grids) == _grid_count(offload), name
        assert all(grid.data is None for grid in recorder.grids), f"{name}: a host grid is still open"
        monkeypatch.undo()



def test_the_copy_plan_hands_each_stream_the_depth_of_its_stage_on_the_cpu(small, monkeypatch):
    """The trunk's two streams take the trunk stage's depth and each sample's confidence pair the confidence stage's
    (``model.STAGES``). On the CPU a stream copies its bands plainly, so the outputs are those of the default plan."""
    feats = tiny_batch(40)
    want = _fold(small, feats, offload=WHOLE)
    made, init = [], PairStream.__init__

    def spy(self, grid, device, band_rows, **kw):
        made.append(kw.get("prefetch_depth"))
        init(self, grid, device, band_rows, **kw)

    monkeypatch.setattr(PairStream, "__init__", spy)
    got = _fold(small, feats, offload=WHOLE, copy_plan=CopyPlan(stages={"trunk": 0, "confidence": 3}))
    _assert_same_outputs(got, want, "copy plan")
    assert made == [0, 0, 3, 3]   # the trunk's two grids, then the confidence pair of each of the two samples

def test_a_template_input_refuses_the_pair_in_the_trunk_before_any_work(small, monkeypatch):
    feats = tiny_batch(6)
    feats["template_mask"][:] = 1
    monkeypatch.setattr(model.embedders, "input_embedding", lambda *a, **k: pytest.fail("the fold started"))
    with pytest.raises(NotImplementedError, match="streamed template module"):
        _fold(small, feats, offload=WHOLE)


@pytest.mark.cuda
@pytest.mark.parametrize("n", [1024, 2048])
def test_four_modes_keep_every_bit_on_a_gpu(small, n):
    """The reduced fold on the Triton kernels with a BF16 pair, as the benchmark arms run it, in bands of 128 rows:
    every fold of :data:`FOLDS` gives every output of store mode bit for bit. Two lengths, as one fold can match by
    luck."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA and Triton")
    params = small.to("cuda")
    feats = {k: v.cuda() for k, v in tiny_batch(n).items()}
    precision = model.Boltz2Precision("native")

    def run(mode, offload):
        g = torch.Generator().manual_seed(0)
        return model.fold(params, feats, recycling_steps=1, sampling_steps=3, samples=2, mode=mode,
                          msa_indices=model.msa_indices_for_passes(feats, 2, g),
                          draws=dm.SamplerDraws(generator=torch.Generator("cuda").manual_seed(0)),
                          precision=precision, config=SMALL_CONFIG, offload=offload)

    before = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")  # as the driver runs (benchmarks/run/boltz2_model.py)
    try:
        want = run("store", FOLDS["store"][1])
        assert torch.isfinite(want["sample_atom_coords"]).all()
        for name, (mode, offload) in FOLDS.items():
            if name != "store":
                _assert_same_outputs(run(mode, offload), want, f"{name} N={n}")
    finally:
        torch.set_float32_matmul_precision(before)
    print(f"{torch.cuda.get_device_name()} N={n}: {', '.join(FOLDS)} give every output bit for bit")


