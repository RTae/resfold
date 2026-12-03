"""Each run of equal template slots embedded once: ``TrunkOps.template_slots``, gate 38.

An input with fewer than four templates fills each empty slot with zero arrays, a blank slot. With
``template_slots="once"`` the three loops over the slots (``templates.template_embedding``,
``template_embedding_from_host`` and ``template_embedding_streamed``) embed the first slot of each run of equal
consecutive slots once and add its output once for each slot of the run, in slot order. Four claims:

1. ``template_slot_runs`` finds the runs by the bits of all three arrays of a slot, and it joins consecutive slots
   only.
2. On the CPU each loop with ``once`` gives the bits of ``each``: four blank slots, one template before three blank
   slots, and slots with no equal neighbour. Its two template layers run once for each run. The PyTorch backend runs
   in bands of 4 rows: 13 tokens leave a tail band of 1, in float32 and BF16, and 40 tokens run in BF16. The streamed
   loop keeps its sum on the GPU or in host memory.
3. ``Model`` sets the switch on its trunk ops, with the reference stacks, the fused ones and a residency, and refuses
   any other value.
4. On a GPU the whole model with four blank slots gives every output of ``each`` (CUDA, 2 trunk passes, 2 samples,
   3 steps) at 208 tokens, a tail band of 80, and at 1,024 tokens. It runs without offload, with the pair in host
   memory in the template phase only, and with the pair in host memory for the whole trunk, the sum on the GPU and
   in host memory.

A blank slot here is zero arrays. The slots of ``_model_batch`` and ``_template_inputs`` are random and never equal,
so a test on them alone would check no reuse.
"""

import dataclasses
import importlib.util
import types

import pytest
import torch

from src.models.af3 import OfficialAF3Config, OfficialParams, ParamScope, PrecisionPolicy
from src.models.af3 import evoformer as ev
from src.models.af3.fast_trunk import fast_trunk_ops
from src.models.af3.model import Model
from src.models.af3.offload_rules import RULES
from src.models.af3.residency import residency_from_offload
from src.models.af3.templates import TEMPLATE_SLOT_KEYS, template_slot_runs
from src.models.af3.trunk import TrunkOps
from src.runtime.host_grid import HostGrid
from src.runtime.legacy.offload_list import parse
from src.runtime.policy import FastPolicy
from tests.core.models.af3.test_heads_offload import (
    _assert_same_outputs,
    _flat,
    _model_batch,
    float32_matmul_precision,
    same_bits,
)
from tests.core.models.af3.test_template_offload import _template_inputs
from tests.core.models.af3.test_trunk_offload import _on_stream

needs_cuda = pytest.mark.skipif(not (torch.cuda.is_available() and importlib.util.find_spec("triton")),
                                reason="needs CUDA and Triton")
# The template slots of a test, one letter each: B a blank slot, R and S the two templates of _template_inputs.
PATTERNS = {"four blank": ("BBBB", [4]), "one template then three blank": ("RBBB", [1, 3]),
            "no equal neighbours": ("BRBS", [1, 1, 1, 1])}
EVERY_PHASE = "pair:trunk+diffusion+confidence"


def _with_slots(batch, pattern):
    """``batch`` with the template slots of ``pattern``: blank slots of zeros and the batch's own first two slots."""
    def slot(letter, key):
        array = batch[key]
        return torch.zeros_like(array[0]) if letter == "B" else array["RS".index(letter)]

    return {**batch, **{key: torch.stack([slot(letter, key) for letter in pattern]) if pattern else batch[key][:0]
                        for key in TEMPLATE_SLOT_KEYS}}


@pytest.fixture(scope="module")
def evoformer_params(random_af3_params):
    """Random weights of the Evoformer, the template module and its 2-layer stack included."""
    params = random_af3_params
    return OfficialParams({s: v for s, v in params.tree.items() if s.startswith(ev.EVOFORMER_SCOPE + "/")})


# ------------------------------------------------------------------ the runs


@pytest.mark.parametrize("pattern, runs", [
    ("", []), ("B", [1]), ("BBBB", [4]), ("RBBB", [1, 3]), ("BRB", [1, 1, 1]), ("RRBB", [2, 2]),
])
def test_the_runs_join_equal_consecutive_slots(pattern, runs):
    batch, _, _ = _template_inputs(13, 2, dtype=torch.float32)
    slots = _with_slots(batch, pattern)
    assert template_slot_runs(*(slots[key] for key in TEMPLATE_SLOT_KEYS)) == runs


@pytest.mark.parametrize("key, value", [
    ("template_aatype", 1), ("template_atom_positions", 1.0), ("template_atom_positions", -0.0),
    ("template_atom_mask", True),
], ids=["aatype", "positions", "minus-zero", "mask"])
def test_two_slots_that_differ_in_one_array_only_are_two_runs(key, value):
    """A blank slot beside a slot with one element changed. A -0.0 equals 0.0 by value but not by its bits."""
    batch, _, _ = _template_inputs(13, 2, dtype=torch.float32)
    slots = _with_slots(batch, "BB")
    slots[key][1].view(-1)[5] = value
    assert template_slot_runs(*(slots[k] for k in TEMPLATE_SLOT_KEYS)) == [1, 1]


# ------------------------------------------------------------------ the loops on the CPU


def _ops(loop, policy):
    if loop == "in place":
        return fast_trunk_ops(policy)
    if loop == "from host":
        return fast_trunk_ops(policy, offload_whole_template=True)
    return fast_trunk_ops(policy, offload_whole_trunk=True, template_sum_in_host=loop == "streamed, sum in host")


def _template_module(p, batch, pair, pair_mask, loop, policy, template_slots):
    """The pair after the template module of ``loop``, and the calls of its template layers."""
    ops = _ops(loop, policy)
    iteration, calls = ops.template_iteration, []

    def counted(*args, **kwargs):
        calls.append(None)
        return iteration(*args, **kwargs)

    ops = dataclasses.replace(ops, template_iteration=counted, template_slots=template_slots)
    if loop == "in place":
        out = ev.embed_template_pair(p, batch, pair.clone(), pair_mask, ops=ops, inplace=True)
    elif loop == "from host":
        grid = HostGrid(pair.shape[0], pair.shape[-1], pair.dtype, pin=False)
        try:
            grid.copy_from_dense(pair)
            out = ev.embed_template_pair(p, batch, grid, pair_mask, ops=ops)
        finally:
            grid.close()
    else:
        out, _ = _on_stream(pair, policy.band_rows, lambda stream: ev.embed_template_pair(p, batch, stream, pair_mask,
                                                                                          ops=ops))
    return out, len(calls)


@pytest.mark.parametrize("pattern, n, dtype", [
    *(pytest.param(pattern, 13, torch.float32, id=f"{pattern}-13-float32") for pattern in PATTERNS),
    pytest.param("one template then three blank", 13, torch.bfloat16, id="one template then three blank-13-bf16"),
    # 40 tokens in BF16 with the runs that reuse a slot
    *(pytest.param(pattern, 40, torch.bfloat16, id=f"{pattern}-40-bf16") for pattern in list(PATTERNS)[:2]),
])
@pytest.mark.parametrize("loop", ["in place", "from host", "streamed", "streamed, sum in host"])
def test_once_gives_the_bits_of_each_in_every_loop_on_the_cpu(evoformer_params, loop, pattern, n, dtype):
    letters, runs = PATTERNS[pattern]
    p = ParamScope(evoformer_params.to(dtype=dtype), ev.EVOFORMER_SCOPE)
    batch, pair, pair_mask = _template_inputs(n, 2, dtype=dtype, seed=n)
    batch = _with_slots(batch, letters)
    policy = FastPolicy(backend="torch", dtype=dtype, band_rows=4, trimul_band_rows=4)
    want, each_calls = _template_module(p, batch, pair, pair_mask, loop, policy, "each")
    got, once_calls = _template_module(p, batch, pair, pair_mask, loop, policy, "once")
    assert (each_calls, once_calls) == (2 * len(letters), 2 * len(runs))   # two template layers for each slot embedded
    if not same_bits(got, want):
        diff = (got.float() - want.float()).abs().max().item()
        pytest.fail(f"{loop}, {pattern}, N={n} {dtype}: max abs difference {diff:.3e}")


# ------------------------------------------------------------------ the switch


def test_the_model_sets_the_switch_on_every_kind_of_trunk_ops():
    fast = FastPolicy(backend="torch", dtype=PrecisionPolicy().trunk_dtype)
    residency = residency_from_offload(parse(f"{EVERY_PHASE},template-sum:trunk", RULES, mode="store"))
    for keywords in ({}, {"fast_policy": fast}, {"fast_policy": fast, "residency": residency}):
        for slots in ("each", "once"):
            model = Model(types.SimpleNamespace(), OfficialAF3Config(), PrecisionPolicy(), template_slots=slots,
                          **keywords)
            assert model.trunk_ops.template_slots == slots, keywords
        assert Model(types.SimpleNamespace(), OfficialAF3Config(), PrecisionPolicy(),
                     **keywords).trunk_ops.template_slots == "each"
        with pytest.raises(ValueError, match="template_slots"):
            Model(types.SimpleNamespace(), OfficialAF3Config(), PrecisionPolicy(), template_slots="twice", **keywords)
    assert model.trunk_ops.template_sum_in_host   # the residency's own ops, with the switch set on them
    with pytest.raises(ValueError, match="template_slots"):
        TrunkOps(template_slots="all")


# ------------------------------------------------------------------ on a GPU


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize("variant", ["no offload", "template phase", "whole trunk", "whole trunk, sum in host"])
@pytest.mark.parametrize("num_tokens", [208, 1024])
def test_the_model_with_four_blank_slots_once_keeps_every_bit(random_af3_params, num_tokens, variant):
    """``once`` against ``each``, with the same placement of the pair and the template sum in both runs."""
    batch = {k: v.to("cuda") for k, v in _model_batch(num_tokens).items()}
    batch.update({key: torch.zeros((4, *batch[key].shape[1:]), dtype=batch[key].dtype, device="cuda")
                  for key in TEMPLATE_SLOT_KEYS})
    assert template_slot_runs(*(batch[key] for key in TEMPLATE_SLOT_KEYS)) == [4]
    params = random_af3_params.to(device="cuda")
    policy = dataclasses.replace(FastPolicy(), band_rows=128, trimul_band_rows=256)
    config = OfficialAF3Config(num_msa=4)
    placement = {"no offload": {}, "template phase": {"offload_whole_template": True},
                 "whole trunk": {"offload_whole_template": True, "offload_whole_trunk": True},
                 "whole trunk, sum in host": {"residency": residency_from_offload(parse(
                     f"{EVERY_PHASE},template-sum:trunk", RULES, mode="store"))}}[variant]

    def run(template_slots):
        model = Model(params, config, PrecisionPolicy("official"), fast_policy=policy, template_slots=template_slots,
                      **placement)
        generator = torch.Generator(device="cuda").manual_seed(0)
        sampling = dict(num_steps=3, num_samples=2, batch_samples=True, cuda_graph=True)
        return _flat(model(batch, num_recycles=1, generator=generator, sampling=sampling, return_embeddings=True))

    with float32_matmul_precision("high"):
        each = run("each")
        once = run("once")
    _assert_same_outputs(once, each)
    assert torch.isfinite(each["atom_positions"]).all()
    print(f"{torch.cuda.get_device_name()} model N={num_tokens} four blank slots, {variant}: once keeps every output "
          "bit-identical")
