"""CPU tests of AF3's configurations (``src/models/af3/residency.py``): for every legal offload list, the ``Model``
built from ``residency_from_offload`` holds the trunk ops, and hands the sampler the keywords, that today's flags that
spell the list give, so a run with a list takes today's code path.

The reference is today's sequence of the drivers (``benchmarks/run/official_model.py`` and ``fold_target.py``):
the ``Model`` keywords of the phases, frozen in the golden (``test_offload_golden.MODEL``), the depth of
``SF_PREFETCH_DEPTH`` added only when it is set, and the sampling keywords of ``modes.sampling_settings``: those of the
mode (``modes.run_settings``), the phases' (the golden's ``MODEL``) and the cache's
(``ModeRequest.cache_settings``). Both paths meet at ``diffusion.sample_diffusion``,
whose keywords the test captures. The test proves the keywords only. A change inside the model that both paths reach
needs the GPU checks of the build plan, which compare the old and the new commit bit for bit. The phase sets that no
list spells keep their reference in ``test_offload_golden.py``.
"""

import argparse
import dataclasses
import functools
import importlib.util
import itertools
import types

import pytest
import torch

from src.models.af3 import diffusion, templates
from src.models.af3.config import OfficialAF3Config, PrecisionPolicy
from src.models.af3.model import Model
from src.models.af3.modes import LADDER, ModeError, add_mode_arguments, mode_request, run_settings
from src.models.af3.offload_rules import RULES
from src.models.af3.residency import (
    PRESETS,
    residency_from_offload,
    run_keywords,
    sampling_keywords,
    template_output_in_bands,
    with_decision,
)
from src.runtime.legacy.offload_list import Item, Offload, parse
from src.runtime.legacy.residency import Residency
from src.runtime.policy import FastPolicy
from tests.core.models.af3.test_offload_golden import MODEL

POLICY = PrecisionPolicy()
FAST = FastPolicy(backend="torch", dtype=POLICY.trunk_dtype)
OPS_FIELDS = ("band_rows", "keep_16bit_pair", "offload_whole_template", "offload_whole_trunk", "prefetch_depth",
              "copy", "trimul_tiles", "template_sum_in_host")
AFTER, EVERY = "pair:diffusion+confidence", "pair:trunk+diffusion+confidence"
LISTS = ("none", "pair:diffusion", AFTER, EVERY, f"{AFTER},logits:diffusion", f"{EVERY},logits:diffusion",
         "pair:diffusion,logits:diffusion")


def flag_lists():
    """The argument lists of the mode flags with every offload list and setting."""
    settings = [[], ["--chain", "none"], ["--sampler-bands", "on"], ["--template-output", "whole"],
                ["--prefetch", "0"], ["--prefetch", "2"], ["--chain", "none", "--prefetch", "3"]]
    for mode, text, setting, cache, band, kernels in itertools.product(
            ["store", "recompute", "auto"], LISTS, settings, [[], ["--diffusion-cache", "bf16"]],
            [[], ["--trimul-band", "256"]], ["triton", "reference"]):
        yield ["--mode", mode, "--offload", text, *setting, *cache, *band, "--kernels", kernels]


def todays_phases(offload):
    """The phases of ``--offload-whole`` that spell an offload list, with the depth and the template switch of the
    drivers' variables."""
    pair = offload.phases("pair")
    phases = {(): (), ("diffusion",): (), ("diffusion", "confidence"): ("diffusion", "confidence"),
              ("trunk", "diffusion", "confidence"): ("diffusion", "confidence", "template", "trunk", "chained")}[pair]
    phases = tuple(phase for phase in phases if not (phase == "chained" and offload.chain == "none"))
    if offload.sampler_bands and "diffusion" not in phases:
        phases = ("diffusion", *phases)
    template = None if offload.template_output is None else offload.template_output == "bands"
    return phases, offload.prefetch, template


def decisions(request):
    """The decisions that a request can resolve to: the rung of a named mode, any rung that auto may pick."""
    for rung in LADDER:
        if request.requested not in ("auto", rung.mode) or (request.force_offload and not rung.offload):
            continue
        if request.requested != "auto" and rung.offload != request.force_offload:
            continue
        settings = dict(rung.settings, trimul_band_rows=request.trimul_band or rung.settings["trimul_band_rows"])
        yield types.SimpleNamespace(mode=rung.mode, offload=rung.offload, settings=settings)


def _stack(op):
    """A stack of the trunk ops as a comparable value: a partial's function and keywords."""
    return (op.func, op.keywords) if isinstance(op, functools.partial) else op


def built(fast, sampling, **model_keywords):
    """The trunk ops of the Model of ``model_keywords`` and the keywords its sampler hands ``diffusion``, or the
    error that the Model raises."""
    try:
        model = Model(types.SimpleNamespace(), OfficialAF3Config(), POLICY, fast_policy=fast, **model_keywords)
    except ValueError as exc:
        return type(exc)
    seen = {}
    real, diffusion.sample_diffusion = diffusion.sample_diffusion, lambda *args, **kwargs: seen.update(kwargs)
    try:
        model.sample_diffusion({}, {}, num_steps=1, num_samples=1, **sampling)
    finally:
        diffusion.sample_diffusion = real
    ops = model.trunk_ops
    return ({name: getattr(ops, name) for name in OPS_FIELDS},
            [_stack(op) for op in (ops.pairformer_stack, ops.msa_stack, ops.template_iteration)], seen)


def today(phases, request, decision, depth, bands, fast):
    """The model, the sampler's keywords and the record fields of today's drivers (official_model.py, before the
    presets)."""
    model, sampling_offload = (dict(keywords) for keywords in MODEL[phases])
    model.update({} if depth is None else {"prefetch_depth": depth})
    band_rows, sampling = run_settings(decision)
    sampling.update(sampling_offload, **request.cache_settings())
    cache = request.diffusion_cache
    template = (templates.TEMPLATE_OUTPUT_IN_BANDS if bands is None else bands) if "template" in phases else None
    return built(fast, sampling, **model), band_rows, cache, 1 if depth is None else depth, template


def with_list(offload, request, decision, fast):
    """The same through the offload list."""
    residency = residency_from_offload(offload)
    template = template_output_in_bands(residency)
    residency = with_decision(residency, decision)
    band_rows, sampling, cache = run_keywords(decision, request, residency)
    return built(fast, sampling, residency=residency), band_rows, cache, residency.copy.prefetch_depth, template


def test_every_offload_list_gives_todays_model_and_sampler():
    parser = argparse.ArgumentParser()
    add_mode_arguments(parser, default="auto")
    parser.add_argument("--kernels", default="triton")
    checked = refused = 0
    for argv in flag_lists():
        args = parser.parse_args(argv)
        try:
            request = mode_request(args)
        except ModeError:
            refused += 1   # both paths share the request's checks
            continue
        phases, depth, bands = todays_phases(request.offload)
        fast = None if args.kernels == "reference" else FAST   # the drivers' fast policy
        for decision in decisions(request):
            want = today(phases, request, decision, depth, bands, fast)
            assert with_list(request.offload, request, decision, fast) == want, argv
            checked += 1
    assert checked > 100 and refused > 0


@pytest.mark.parametrize(("name", "model", "sampling"), [
    ("S", (False, False, False), {}),
    ("S-recompute", (False, False, False), {}),
    ("S-offload-pair-diffusion", (False, False, False), {}),
    ("S-recompute-offload-pair-diffusion", (False, False, False), {}),
    ("S-recompute-samplerbands", (False, False, False), {"host_pair": False, "offload_whole": True}),
    ("S-offload-pair-diffusion-confidence", (False, False, False), {"host_pair": True, "offload_whole": True}),
    ("S-offload-pair-trunk-diffusion-confidence", (True, True, True), {"host_pair": True, "offload_whole": True}),
    ("S-recompute-offload-pair-trunk-diffusion-confidence", (True, True, True),
     {"host_pair": True, "offload_whole": True}),
    ("S-offload-pair-trunk-diffusion-confidence-logits-diffusion", (True, True, True),
     {"host_pair": True, "offload_whole": True, "host_logits": True}),
    ("S-offload-pair-trunk-diffusion-confidence-logits-diffusion-chainnone", (True, True, False),
     {"host_pair": True, "offload_whole": True, "host_logits": True}),
])
def test_each_configuration_builds_the_model_of_its_flags(name, model, sampling):
    mode, offload = PRESETS[name]
    residency = residency_from_offload(offload)
    force = offload.has("pair:diffusion")
    decision = types.SimpleNamespace(offload=force, settings={"cache_pair_logits": mode == "store",
                                                              "trimul_band_rows": None})
    _, keywords, _ = run_keywords(decision, types.SimpleNamespace(diffusion_cache="float32"), residency)
    ops, stacks, seen = built(FAST, keywords, residency=residency)
    chained = stacks[0][1].get("chained", False)
    assert (ops["offload_whole_template"], ops["offload_whole_trunk"], chained) == model
    assert {key: seen[key] for key in ("offload_pair", *sampling)} == {"offload_pair": force, **sampling}
    assert "host_logits" in seen or "host_logits" not in sampling


@pytest.mark.parametrize(("mode", "text", "chain"), [
    pytest.param("recompute", EVERY, None, id="every-phase"),
    pytest.param("store", f"{EVERY},logits:diffusion", "none", id="baseline"),
])
def test_the_msa_item_places_the_msa_and_changes_nothing_else(mode, text, chain):
    """``msa:trunk`` adds one placement, which the Model hands to the MSA stack only: the other stacks, the trunk ops
    and the sampler's keywords stay those of the list without it."""
    without = residency_from_offload(parse(text, RULES, mode=mode, chain=chain))
    placed = residency_from_offload(parse(f"{text},msa:trunk", RULES, mode=mode, chain=chain))
    assert placed == dataclasses.replace(without, placements=(*without.placements, (("msa", "trunk"), "pinned")))
    assert sampling_keywords(placed) == sampling_keywords(without)
    ops, stacks, seen = built(FAST, {}, residency=placed)
    want_ops, want_stacks, want_seen = built(FAST, {}, residency=without)
    assert (ops, seen, stacks[0], stacks[2]) == (want_ops, want_seen, want_stacks[0], want_stacks[2])
    assert stacks[1] == (want_stacks[1][0], {**want_stacks[1][1], "msa_placement": "pinned"})
    assert "msa_placement" not in want_stacks[1][1]   # the MSA stack of every other run stays as it was


def test_the_msa_in_host_memory_needs_the_pair_in_host_memory_in_the_trunk():
    with pytest.raises(ValueError, match="msa:trunk needs pair:trunk"):
        residency_from_offload(Offload((Item("msa", ("trunk",)),)))
    assert built(FAST, {}, residency=Residency({("msa", "trunk"): "pinned"})) is ValueError
    assert built(None, {}, residency=Residency({("msa", "trunk"): "pinned"})) is ValueError


OPERAND = "operand:trunk+confidence"
TRITON = FastPolicy(backend="triton", dtype=POLICY.trunk_dtype)   # the tile schedule's policy; the Model builds no kernel


@pytest.mark.parametrize("text", [
    pytest.param(EVERY, id="every-phase"),
    pytest.param(f"{EVERY},logits:diffusion,msa:trunk", id="baseline-msa"),
])
def test_the_operand_item_places_operand_b_and_changes_nothing_else(text):
    """``operand:trunk+confidence`` adds two placements, which the Model hands to its trunk ops as ``trimul_tiles``
    only: the stacks and the sampler's keywords stay those of the list without it."""
    without = residency_from_offload(parse(text, RULES, mode="store", chain="none"))
    placed = residency_from_offload(parse(f"{text},{OPERAND}", RULES, mode="store", chain="none"))
    operand = ((("trimul_operand", "confidence"), "pinned"), (("trimul_operand", "trunk"), "pinned"))
    assert placed == dataclasses.replace(without, placements=(*without.placements, *operand))
    assert sampling_keywords(placed) == sampling_keywords(without)
    ops, stacks, seen = built(TRITON, {}, residency=placed)
    want_ops, want_stacks, want_seen = built(TRITON, {}, residency=without)
    assert (stacks, seen) == (want_stacks, want_seen) and not want_ops["trimul_tiles"]
    assert ops == {**want_ops, "trimul_tiles": True}
    assert not built(TRITON, {}, residency=residency_from_offload(parse(EVERY, RULES, mode="store")))[0]["trimul_tiles"]


_TILED = {("pair", "trunk"): "pinned", ("pair", "template"): "pinned", ("template_activations", "template"): "pinned",
          ("confidence_pair", "confidence"): "pinned", ("pair", "diffusion"): "pinned",
          ("pair", "confidence"): "pinned", ("trimul_operand", "trunk"): "pinned",
          ("trimul_operand", "confidence"): "pinned"}


@pytest.mark.parametrize(("fast", "placements", "chain"), [
    pytest.param(FAST, _TILED, "none", id="torch-backend"),
    pytest.param(dataclasses.replace(TRITON, trimul_contraction="cublas"), _TILED, "none", id="cublas"),
    pytest.param(dataclasses.replace(TRITON, trimul_band_rows=128), _TILED, "none", id="band-128"),
    pytest.param(TRITON, _TILED, "all", id="chained"),
    pytest.param(TRITON, {("trimul_operand", "trunk"): "pinned", ("trimul_operand", "confidence"): "pinned"}, "none",
                 id="no-trunk-pair"),
    pytest.param(TRITON, {**_TILED, ("trimul_operand", "confidence"): "device"}, "none", id="trunk-only"),
    pytest.param(None, _TILED, "none", id="no-fast-policy"),
])
def test_operand_b_in_host_memory_refuses_a_run_that_holds_no_tile(fast, placements, chain):
    """The PyTorch backend computes on the whole grid, cuBLAS picks its kernel by shape, a band of 128 rows is no slab,
    a chained round trip builds the whole operand, and the slabs ride on the pair streams of the trunk."""
    residency = Residency(placements, chain=chain, banded={"sampler", "template_output"})
    assert built(fast, {}, residency=residency) is ValueError
    assert built(dataclasses.replace(TRITON, trimul_band_rows=256), {}, residency=Residency(
        _TILED, chain="none", banded={"sampler", "template_output"}))[0]["trimul_tiles"]   # the driver's band


SUM = "template-sum:trunk"


@pytest.mark.parametrize(("mode", "text", "chain"), [
    pytest.param("recompute", EVERY, None, id="every-phase"),
    pytest.param("store", f"{EVERY},logits:diffusion,msa:trunk,{OPERAND}", "none", id="end-state"),
])
def test_the_template_sum_item_places_the_sum_and_changes_nothing_else(mode, text, chain):
    """``template-sum:trunk`` adds one placement, which the Model hands to its trunk ops as ``template_sum_in_host``
    only: the stacks and the sampler's keywords stay those of the list without it."""
    fast = TRITON if OPERAND in text else FAST
    without = residency_from_offload(parse(text, RULES, mode=mode, chain=chain))
    placed = residency_from_offload(parse(f"{text},{SUM}", RULES, mode=mode, chain=chain))
    assert placed == dataclasses.replace(without, placements=(*without.placements,
                                                              (("template_sum", "template"), "pinned")))
    assert sampling_keywords(placed) == sampling_keywords(without)
    ops, stacks, seen = built(fast, {}, residency=placed)
    want_ops, want_stacks, want_seen = built(fast, {}, residency=without)
    assert (stacks, seen) == (want_stacks, want_seen) and ops == {**want_ops, "template_sum_in_host": True}


_PAIR_IN_TRUNK = {key: value for key, value in _TILED.items() if key[0] != "trimul_operand"}
_SUMMED = {**_PAIR_IN_TRUNK, ("template_sum", "template"): "pinned"}


@pytest.mark.parametrize(("placements", "banded"), [
    pytest.param({("template_sum", "template"): "pinned"}, {"template_output"}, id="no-trunk-pair"),
    pytest.param(_SUMMED, {"sampler"}, id="whole-product"),
])
def test_the_template_sum_in_host_memory_refuses_a_run_without_its_module(placements, banded):
    """The streamed template module keeps the sum, and the whole output product reads the whole sum on the GPU."""
    assert built(FAST, {}, residency=Residency(placements, chain="none", banded=banded)) is ValueError
    with pytest.raises(ValueError, match="needs pair:trunk"):
        residency_from_offload(Offload((Item("template-sum", ("trunk",)),)))
    kept = Residency(_SUMMED, chain="none", banded={"sampler", "template_output"})
    assert built(FAST, {}, residency=kept)[0]["template_sum_in_host"]


def test_each_call_site_reads_the_depth_of_its_stage_on_the_cpu(monkeypatch, random_af3_params):
    """A copy plan with a different depth per stage reaches the trunk's stream, the template module's stream, the
    confidence head's reads and stream, the distogram's reads and the sampler's reads, each with its own stage's depth.
    On the CPU a stream copies its bands plainly, so the outputs are those of the default plan."""
    from src.models.af3 import heads
    from src.runtime.legacy.residency import CopyPlan
    from src.runtime.pair_stream import PairStream
    from tests.core.models.af3.test_heads_offload import _assert_same_outputs, _flat
    from tests.helpers.af3_stand_ins import synthetic_model_batch

    batch, _ = synthetic_model_batch(seed=6)
    params = random_af3_params.to(dtype=torch.float32)
    fast = FastPolicy(backend="torch", dtype=torch.float32, band_rows=6, trimul_band_rows=6)
    kwargs = {"num_recycles": 1, "return_embeddings": True, "sampling": {"num_steps": 1, "num_samples": 2}}
    config = OfficialAF3Config(num_msa=4)

    def fold(residency):
        model = Model(params, config, fast_policy=fast, residency=residency)
        return model(batch, generator=torch.Generator().manual_seed(7), **kwargs)

    every = residency_from_offload(PRESETS["S-offload-pair-trunk-diffusion-confidence"][1])
    want = fold(every)
    made, init = [], PairStream.__init__

    def spy(self, grid, device, band_rows, **kw):
        made.append((grid.channels, kw.get("prefetch_depth")))
        init(self, grid, device, band_rows, **kw)

    monkeypatch.setattr(PairStream, "__init__", spy)
    reads = []
    for module, name, reader in ((templates, "templates", "read_bands"), (heads, "heads", "read_bands"),
                                 (diffusion, "diffusion", "read_bands"), (diffusion, "diffusion", "pair_bands")):
        def read(*args, _real=getattr(module, reader), _name=name, **kw):
            reads.append((_name, kw.get("prefetch_depth")))
            return _real(*args, **kw)

        monkeypatch.setattr(module, reader, read)
    depths = {"trunk": 0, "template": 2, "confidence": 3, "distogram": 4, "diffusion": 5}
    got = fold(type(every)(every.placements, chain=every.chain, banded=every.banded, copy=CopyPlan(stages=depths)))
    _assert_same_outputs(_flat(got), _flat(want))
    # the trunk pass's pair (128 channels), the template activations (64) and each sample's confidence pair (128)
    assert set(made) == {(128, 0), (64, 2), (128, 3)}, made
    # The template module's reads of the pair (templates.template_embedding_from_host) run without the trunk phase only,
    # where a depth other than one band is refused (TrunkOps), so they never read a staged depth.
    assert set(reads) == {("heads", 3), ("heads", 4), ("diffusion", 5)}, reads


needs_cuda = pytest.mark.skipif(not (torch.cuda.is_available() and importlib.util.find_spec("triton")),
                                reason="needs CUDA and Triton")


_LOGITS = f"{EVERY},logits:diffusion"


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("num_tokens", "text", "chain"), [
    pytest.param(1024, _LOGITS, None, id="1024-every phase"),
    pytest.param(2048, _LOGITS, None, id="2048-every phase"),
    pytest.param(1024, _LOGITS, "none", id="1024-chain none"),
    pytest.param(2048, _LOGITS, "none", id="2048-chain none"),
    # operand b in host memory, the tile schedule, beside the MSA in host memory (gate 25's C5 alone)
    pytest.param(1024, f"{_LOGITS},msa:trunk,{OPERAND}", "none", id="1024-operand b"),
    pytest.param(2048, f"{_LOGITS},msa:trunk,{OPERAND}", "none", id="2048-operand b"),
    # gate 25's end state: operand b and the template sum in host memory
    pytest.param(1024, f"{_LOGITS},msa:trunk,{OPERAND},{SUM}", "none", id="1024-end state"),
    pytest.param(2048, f"{_LOGITS},msa:trunk,{OPERAND},{SUM}", "none", id="2048-end state"),
])
def test_a_configuration_with_the_logits_in_host_memory_keeps_every_bit_of_plain_store_mode(num_tokens, text, chain,
                                                                                            random_af3_params):
    """The Model built from a configuration, the pair in every phase with or without the chain (the baseline of the
    length searches), with the logits in host memory, equals plain store mode in every output, as H-d of
    ``test_host_logits.py`` shows. Triangle multiplication runs bands of 256 rows with the configuration and one band in
    plain store mode. With operand b in host memory, the trunk's and the confidence pairformer's triangle
    multiplications run the tile schedule, in slabs of 256 tokens, and the template module's run their bands. With the
    template sum in host memory the template module adds into a host grid of zeros."""
    import dataclasses

    from tests.core.models.af3.test_diffusion_offload import float32_matmul_precision
    from tests.core.models.af3.test_heads_offload import _assert_same_outputs, _flat, _model_batch

    batch = {k: v.to("cuda") for k, v in _model_batch(num_tokens).items()}
    params = random_af3_params.to(device="cuda")
    config = OfficialAF3Config(num_msa=4)

    def run(trimul_band_rows, residency):
        fast = dataclasses.replace(FastPolicy(), band_rows=128, trimul_band_rows=trimul_band_rows)
        model = Model(params, config, PrecisionPolicy("official"), fast_policy=fast, residency=residency)
        generator = torch.Generator(device="cuda").manual_seed(0)
        sampling = dict(num_steps=3, num_samples=2, batch_samples=True, cuda_graph=True)
        return _flat(model(batch, num_recycles=1, generator=generator, sampling=sampling, return_embeddings=True))

    with float32_matmul_precision("high"):
        want = run(None, None)   # plain store mode, one band of triangle multiplication
        got = run(256, residency_from_offload(parse(text, RULES, mode="store", chain=chain)))
    _assert_same_outputs(got, want)
    assert torch.isfinite(want["atom_positions"]).all()
    print(f"{torch.cuda.get_device_name()} {text} chain={chain or 'all'}, N={num_tokens}: every output "
          "bit-identical to plain store mode")
