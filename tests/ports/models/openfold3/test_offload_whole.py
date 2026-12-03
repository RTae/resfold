"""The whole-run offload of the OpenFold3 port changes no bit (owner decisions 419-422).

Four modes fold each input: store, recompute, store with the offload after the trunk ("store + offload", decision
421) and recompute with every phase of the offload ("recompute + offload"). On one device every array of the four
must be identical. The products of the port over the pair grid must run with the same shapes and strides in every
mode (``products.ProductSpy``), as a cuBLAS product of another shape or other strides can round differently. The fold
is reduced: two blocks per stack, two trunk passes, three steps and two samples. On the CPU the pair grid in host
memory is an unpinned ``HostGrid``. The CPU tests prove the wiring only; the Triton bits need the GPU tests.
"""

from pathlib import Path

import pytest
import torch

import src
import src.models.openfold3
from src.models.openfold3 import offload
from src.models.openfold3.config import PREVIEW2
from src.models.openfold3.model import fold
from src.models.openfold3.offload_rules import RULES
from src.models.openfold3.trunk import Draws
from src.runtime.legacy.offload_list import parse
from src.runtime.legacy.residency import CopyPlan
from src.runtime.pair_stream import PairStream
from src.runtime.policy import FastPolicy
from tests.ports.models.openfold3.products import ProductSpy
from tests.ports.models.openfold3.synthetic import fold_batch, reduced_params

# The four modes as offload lists (src/runtime/offload_list.py), which the fold takes
LISTS = {"store": ("store", "none"), "recompute": ("recompute", "none"),
         "store + offload": ("store", "pair:diffusion+confidence"),
         "recompute + offload": ("recompute", "pair:trunk+diffusion+confidence")}
MODES = {name: (mode, parse(text, RULES, mode=mode)) for name, (mode, text) in LISTS.items()}
AFTER_TRUNK, EVERY_PHASE = MODES["store + offload"][1], MODES["recompute + offload"][1]
RELEASES = pytest.mark.parametrize("release", (PREVIEW2,), ids=lambda r: r.name)
# Triangle multiplication in bands of 16 rows, so N = 40 and 52 run several triangle bands and a tail band.
TRIMUL_BAND = 16


def run_fold(params, batch, name, *, band_rows=16, device="cpu", backend="torch", **kwargs):
    """One reduced fold of mode ``name``. Triangle multiplication runs as the driver runs it
    (``benchmarks/run/openfold3_model.py``, ``policy_for``): in bands in recompute mode and in the trunk phase, else
    as one band."""
    mode, listed = MODES[name]
    trimul = TRIMUL_BAND if mode == "recompute" or "trunk" in listed.phases("pair") else None
    policy = FastPolicy(backend=backend, dtype=torch.float32, band_rows=band_rows, trimul_band_rows=trimul)
    return fold(params, batch, policy=policy, mode=mode, num_recycles=1, num_samples=2, steps=3,
                draws=Draws(generator=torch.Generator(device=device).manual_seed(0)), offload=listed, **kwargs)


def assert_same_arrays(got: dict, want: dict, label: str):
    assert list(got) == list(want), label
    for key, value in want.items():
        assert got[key].dtype == value.dtype and got[key].shape == value.shape, f"{label}: {key}"
        assert torch.equal(got[key].cpu(), value.cpu()), f"{label}: {key} differs"


@RELEASES
def test_offload_modes_issue_the_same_products(monkeypatch, release):
    n = 40
    params, batch = reduced_params(release=release), fold_batch(n)
    spy = ProductSpy(monkeypatch, n)
    signatures = {}
    for name in MODES:
        run_fold(params, batch, name)
        calls = spy.take()
        assert spy.whole_grid(calls) == [], f"{name}: products over the whole [N, N, C] grid"
        signatures[name] = set(calls)
    for name, found in signatures.items():
        assert found == signatures["store"], f"{name}: {sorted(found ^ signatures['store'])}"


@RELEASES
@pytest.mark.parametrize("n", (40,))
def test_four_modes_give_identical_arrays_on_the_cpu(release, n):
    params, batch = reduced_params(release=release), fold_batch(n, varied=True)
    want = run_fold(params, batch, "store")
    assert torch.isfinite(want["atom_positions_predicted"]).all()
    for name in list(MODES)[1:]:
        assert_same_arrays(run_fold(params, batch, name), want, f"{name} N={n}")



def test_the_copy_plan_hands_each_stream_the_depth_of_its_stage_on_the_cpu(monkeypatch):
    """The trunk's three streams take the trunk stage's depth and each sample's confidence pair the confidence stage's
    (``offload.STAGES``). On the CPU a stream copies its bands plainly, so the outputs are those of the default plan."""
    params, batch = reduced_params(release=PREVIEW2), fold_batch(40)
    want = run_fold(params, batch, "recompute + offload")
    made, init = [], PairStream.__init__

    def spy(self, grid, device, band_rows, **kw):
        made.append(kw.get("prefetch_depth"))
        init(self, grid, device, band_rows, **kw)

    monkeypatch.setattr(PairStream, "__init__", spy)
    got = run_fold(params, batch, "recompute + offload", copy_plan=CopyPlan(stages={"trunk": 0, "confidence": 3}))
    assert_same_arrays(got, want, "copy plan")
    assert made == [0, 0, 0, 3, 3]   # the pair, a slot's activations and the slots' sum, then each sample's pair

SRC = str(Path(src.__file__).resolve().parent)
PORT = str(Path(src.models.openfold3.__file__).resolve().parent)


# ------------------------------------------------------------------ on a GPU

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture
def tf32():
    """TF32 products, as the benchmark arms' ``--precision native`` sets them (``benchmarks/run/openfold3_model.py``)."""
    saved = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    yield
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("release", "n"), [pytest.param(PREVIEW2, 1040, id="preview2-1040")])
def test_four_modes_keep_every_bit_on_a_gpu(tf32, release, n):
    """The four modes on the Triton kernels, with the driver's triangle bands: one band in store mode without the
    trunk phase, else 256 rows. Store mode with every phase (the arm ``OF3p2-S-offload-whole``) runs too. Every array
    must be identical on one GPU. ``N`` = 1040 leaves a tail band of 16 rows in bands of 128 and of 256. The batch
    is placed as the driver places it: with the trunk phase its inputs over the token pairs stay in host memory."""
    params = reduced_params(release=release).to("cuda")
    host_batch = fold_batch(n, varied=True)
    outs = {}
    for name, (mode, listed) in {**MODES, "store + every phase": ("store", EVERY_PHASE)}.items():
        batch = offload.place_batch(host_batch, "cuda", listed)
        trimul = 256 if mode == "recompute" or "trunk" in listed.phases("pair") else None
        policy = FastPolicy(backend="triton", dtype=torch.float32, band_rows=128, trimul_band_rows=trimul)
        out = fold(params, batch, policy=policy, mode=mode, num_recycles=1, num_samples=2, steps=3,
                   draws=Draws(generator=torch.Generator(device="cuda").manual_seed(0)), offload=listed)
        outs[name] = {key: value.cpu() for key, value in out.items()}
        del out, batch
        torch.cuda.empty_cache()
    want = outs["store"]
    assert torch.isfinite(want["atom_positions_predicted"]).all()
    for name in list(outs)[1:]:
        assert_same_arrays(outs[name], want, f"{name} N={n}")
    print(f"{torch.cuda.get_device_name()} {release.name} N={n}: the four modes and store mode with every phase are "
          "bit-identical")
