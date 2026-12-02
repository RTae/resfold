"""``benchmarks/accuracy/operation_error.py``, the writer of the error that each BF16 operation adds.

The CPU tests pin the shared measure and inputs, which ``test_fast_trunk.py`` also uses, the chunked plain port,
and the writer end to end in its CPU dry mode. The CUDA tests run the writer's cases at 96 tokens with the released
weights and hold them to the bounds of the BF16 tests, and hold the job's chunks at 1024 tokens to float32 rounding.
"""

import collections
import csv
import importlib.util
import math

import pytest
import torch

from benchmarks.accuracy import operation_error
from benchmarks.accuracy.operation_error import (
    COLUMNS,
    MIB,
    OPERATIONS,
    ChunkRows,
    _trunk_pairformer,
    chunk_plan,
    main,
    operation_test_policy,
    pair_inputs,
    per_vector,
    per_vector_errors,
    plain_pairformer_iteration,
    plain_transition,
    plain_triangle_attention,
    plain_triangle_multiplication,
    run_length,
)
from src.models.af3 import ParamScope, random_official_params
from src.models.af3.trunk import (
    INCOMING,
    OUTGOING,
    TRUNK_PAIRFORMER_SCOPE,
    grid_self_attention,
    pairformer_iteration,
    transition_block,
    triangle_multiplication,
)


def _whole_per_vector(got, want, valid, reduce="max"):
    # The measure in one piece, as the BF16 tests computed it before it moved.
    got, want = got[valid].float(), want[valid].float()
    rel = (got - want).abs().amax(-1) / want.abs().amax(-1).clamp_min(1e-12)
    return float(rel.max() if reduce == "max" else rel.median())


def test_the_measure_in_row_chunks_gives_the_bits_of_one_piece():
    pair, single, pair_mask, seq_mask = pair_inputs(20, "cpu")
    got = pair + 1e-3 * torch.randn(pair.shape, generator=torch.Generator().manual_seed(1))
    got_single = single + 1e-3 * torch.randn(single.shape, generator=torch.Generator().manual_seed(2))
    valid = pair_mask.bool()
    for rows in (None, 3, 7, 20, 64):
        for reduce in ("max", "median"):
            assert per_vector(got, pair, valid, reduce, rows=rows) == _whole_per_vector(got, pair, valid, reduce)
            assert (per_vector(got_single, single, seq_mask.bool(), reduce, rows=rows)
                    == _whole_per_vector(got_single, single, seq_mask.bool(), reduce))
    assert per_vector_errors(got, pair, valid, rows=7).shape == (17 * 17,)


def _layer3(dtype):
    params = random_official_params(seed=4, scale=0.05).to(dtype=dtype)
    return ParamScope(params, TRUNK_PAIRFORMER_SCOPE, layer=3)


def _asymmetric(pair_mask):
    # One extra masked pair (i, j) whose mirror (j, i) stays valid catches a mask read the wrong way round.
    pair_mask = pair_mask.clone()
    pair_mask[2, 5] = 0
    return pair_mask


def _operations(p, pair_mask, rows):
    """Each plain operation in chunks of ``rows`` rows, beside the port's own call."""
    return [
        (lambda a: plain_triangle_multiplication(p.child("triangle_multiplication_outgoing"), a, pair_mask,
                                                 equation=OUTGOING, rows=rows),
         lambda a: triangle_multiplication(p.child("triangle_multiplication_outgoing"), a, pair_mask,
                                           equation=OUTGOING)),
        (lambda a: plain_triangle_multiplication(p.child("triangle_multiplication_incoming"), a, pair_mask,
                                                 equation=INCOMING, rows=rows),
         lambda a: triangle_multiplication(p.child("triangle_multiplication_incoming"), a, pair_mask,
                                           equation=INCOMING)),
        (lambda a: plain_triangle_attention(p.child("pair_attention1"), a, pair_mask, transpose=False, rows=rows),
         lambda a: grid_self_attention(p.child("pair_attention1"), a, pair_mask, transpose=False)),
        (lambda a: plain_triangle_attention(p.child("pair_attention2"), a, pair_mask, transpose=True, rows=rows),
         lambda a: grid_self_attention(p.child("pair_attention2"), a, pair_mask, transpose=True)),
        (lambda a: plain_transition(p.child("pair_transition"), a, rows),
         lambda a: transition_block(p.child("pair_transition"), a)),
    ]


@pytest.mark.parametrize(("asymmetric", "dtype"), [
    pytest.param(True, torch.float32, id="True-dtype0"),
    pytest.param(True, torch.bfloat16, id="True-dtype1"),
])
def test_one_chunk_gives_the_bits_of_the_port(dtype, asymmetric):
    p = _layer3(dtype)
    pair, single, pair_mask, seq_mask = pair_inputs(20, "cpu")
    pair, single = pair.to(dtype), single.to(dtype)
    if asymmetric:
        pair_mask = _asymmetric(pair_mask)
    for index, (plain, port) in enumerate(_operations(p, pair_mask, 20)):
        assert torch.equal(plain(pair), port(pair)), f"operation {index}"
    whole = ChunkRows(attention=20, trimul=20, transition=20, error=20)
    got = plain_pairformer_iteration(p, pair, pair_mask, single, seq_mask, whole)
    want = pairformer_iteration(p, pair, pair_mask, single, seq_mask)
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])


@pytest.mark.parametrize("rows", [3])
@pytest.mark.parametrize("asymmetric", [True])
def test_row_chunks_with_a_tail_stay_within_float32_rounding(rows, asymmetric):
    p = _layer3(torch.float32)
    pair, single, pair_mask, seq_mask = pair_inputs(20, "cpu")
    if asymmetric:
        pair_mask = _asymmetric(pair_mask)
    valid = seq_mask.bool()
    mask = valid[:, None] & valid[None, :]
    for index, (plain, port) in enumerate(_operations(p, pair_mask, rows)):
        assert per_vector(plain(pair), port(pair), mask) < 1e-6, f"operation {index}"
    chunks = ChunkRows(attention=rows, trimul=rows, transition=rows, error=rows)
    got = plain_pairformer_iteration(p, pair, pair_mask, single, seq_mask, chunks)
    want = pairformer_iteration(p, pair, pair_mask, single, seq_mask)
    assert per_vector(got[0], want[0], mask) < 1e-6 and per_vector(got[1], want[1], valid) < 1e-6


def _rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def test_the_dry_run_writes_every_operation_output_precision_and_form(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_RESTART_COUNT", raising=False)
    out = tmp_path / "errors.csv"
    assert main(["--dry", "--out", str(out)]) == 0
    with open(out, newline="") as handle:
        assert next(csv.reader(handle)) == COLUMNS
    assert "cold_seconds" in COLUMNS and "seconds" not in COLUMNS   # one cold run, compilation included
    rows = _rows(out)
    assert len(rows) == 28
    cases = {(r["operation"], r["output"], r["form"], r["precision"]) for r in rows}
    assert len(cases) == 28
    assert {r["operation"] for r in rows} == {"triangle_multiplication_outgoing", "triangle_multiplication_incoming",
                                              "pair_attention1", "pair_attention2", "pair_transition",
                                              "pairformer_iteration"}
    for r in rows:
        assert (r["gpu"], r["n"], r["masked_tokens"], r["status"], r["layer"], r["seed"]) == (
            "cpu", "20", "3", "ok", "3", "0")
        assert r["weights"].startswith("random") and r["matmul_precision"] == "highest" and r["commit"]
        median, worst = float(r["median_per_vector"]), float(r["worst_per_vector"])
        assert math.isfinite(median) and 0.0 <= median <= worst
        assert r["backend"] == ("port" if r["form"] == "plain" else "torch")
        if r["precision"] == "float32":
            assert worst == 0.0 if r["form"] == "plain" else worst < 1e-5
        else:
            assert worst > 1e-4   # BF16 rounding shows
    assert {r["restart"] for r in rows} == {"0"}
    # A second run, such as a try that Slurm requeued, appends rows under the one header with its restart count.
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    assert main(["--dry", "--out", str(out)]) == 0
    rows = _rows(out)
    assert len(rows) == 56 and [r["restart"] for r in rows] == ["0"] * 28 + ["1"] * 28


def test_the_writer_fails_when_a_plain_float32_control_is_off(tmp_path, monkeypatch, capsys):
    # The reference of an operation is its first float32 plain call, and the plain float32 form its second. Shift
    # the second of pair_transition, so that its control row is not 0.0.
    original = operation_error._plain_operation
    calls = collections.Counter()

    def shifted(name, p, act, pair_mask, chunks):
        out = original(name, p, act, pair_mask, chunks)
        if act.dtype == torch.float32:
            calls[name] += 1
            if name == "pair_transition" and calls[name] == 2:
                out = out + 1e-3
        return out

    monkeypatch.setattr(operation_error, "_plain_operation", shifted)
    out = tmp_path / "errors.csv"
    assert main(["--dry", "--out", str(out)]) == 1
    assert "FAIL" in capsys.readouterr().err.splitlines()[-1]
    rows = _rows(out)
    assert len(rows) == 28   # every row is written before the writer fails
    [off] = [r for r in rows if (r["form"], r["precision"]) == ("plain", "float32") and float(r["worst_per_vector"])]
    assert off["operation"] == "pair_transition"


def test_a_form_or_a_reference_out_of_memory_writes_its_rows_and_the_run_goes_on(tmp_path, monkeypatch):
    # The iteration's reference and the fused pair transition run out of memory.
    iteration, fused = operation_error.plain_pairformer_iteration, operation_error._fused_operation
    calls = collections.Counter()

    def iteration_oom(*args, **kwargs):
        calls["iteration"] += 1
        if calls["iteration"] == 1:
            raise torch.OutOfMemoryError("reference")
        return iteration(*args, **kwargs)

    def fused_oom(name, *args, **kwargs):
        if name == "pair_transition":
            raise torch.OutOfMemoryError("fused")
        return fused(name, *args, **kwargs)

    monkeypatch.setattr(operation_error, "plain_pairformer_iteration", iteration_oom)
    monkeypatch.setattr(operation_error, "_fused_operation", fused_oom)
    out = tmp_path / "errors.csv"
    assert main(["--dry", "--out", str(out)]) == 0   # a row that is not ok skips the control check
    rows = _rows(out)
    assert len(rows) == 28
    assert collections.Counter(r["status"] for r in rows) == {"ok": 18, "reference_oom": 8, "oom": 2}
    for r in rows:
        if r["status"] == "reference_oom":
            assert r["operation"] == "pairformer_iteration"
        if r["status"] == "oom":
            assert (r["operation"], r["form"]) == ("pair_transition", "fused")
        broken = r["status"] != "ok"
        assert math.isnan(float(r["median_per_vector"])) == broken
        assert math.isnan(float(r["worst_per_vector"])) == broken


_TRITON = importlib.util.find_spec("triton") is not None
needs_gpu = pytest.mark.skipif(not (_TRITON and torch.cuda.is_available()), reason="needs a GPU with Triton")


@pytest.mark.cuda
@needs_gpu
def test_the_cases_at_96_tokens_hold_the_bounds_of_the_bfloat16_tests(official_params):
    rows = []
    run_length(_trunk_pairformer(official_params), 96, "cuda", policy16=operation_test_policy(), emit=rows.append)
    assert len(rows) == 28 and all(r["status"] == "ok" for r in rows)
    error = {(r["operation"], r["output"], r["form"], r["precision"]): (r["median_per_vector"], r["worst_per_vector"])
             for r in rows}
    for (operation, output, form, precision), (median, worst) in error.items():
        if precision == "float32":
            assert worst == 0.0 if form == "plain" else worst < 1e-3, (operation, output, form)
            continue
        if form == "plain":
            continue
        plain_median, plain_worst = error[operation, output, "plain", "bfloat16"]
        if operation == "pairformer_iteration":   # tests/core/models/af3/test_fast_trunk.py:134-135
            assert median <= 1.5 * plain_median + 1e-3 and worst <= 2.0 * plain_worst + 1e-2, (operation, output)
        else:                                     # tests/core/models/af3/test_fast_trunk.py:110
            assert median <= 1.1 * plain_median and worst <= 1.25 * plain_worst, operation


@pytest.mark.cuda
@needs_gpu
def test_row_chunks_on_the_gpu_stay_within_float32_rounding(official_params):
    params = _trunk_pairformer(official_params).to(device="cuda", dtype=torch.float32)
    p = ParamScope(params, TRUNK_PAIRFORMER_SCOPE, layer=3)
    pair, _, pair_mask, seq_mask = pair_inputs(96, "cuda")
    valid = seq_mask.bool()
    mask = valid[:, None] & valid[None, :]
    for index, ((chunked, _), (whole, _)) in enumerate(zip(_operations(p, pair_mask, 7), _operations(p, pair_mask, 96),
                                                           strict=True)):
        assert per_vector(chunked(pair), whole(pair), mask) < 1e-6, f"operation {index}"


@pytest.mark.cuda
@needs_gpu
def test_the_job_chunks_at_1024_tokens_stay_within_float32_rounding(official_params):
    # The job's 512 MiB chunks (32, 512 and 256 rows) against 64 MiB chunks (4, 64 and 32 rows), at the job's
    # "highest" float32 matmul precision. A whole-grid reference does not fit: its logits alone take 16 GiB.
    params = _trunk_pairformer(official_params).to(device="cuda", dtype=torch.float32)
    p = ParamScope(params, TRUNK_PAIRFORMER_SCOPE, layer=3)
    pair, single, pair_mask, seq_mask = pair_inputs(1024, "cuda")
    valid = seq_mask.bool()
    mask = valid[:, None] & valid[None, :]
    job, small = chunk_plan(p, 1024, 512 * MIB), chunk_plan(p, 1024, 64 * MIB)
    assert job == ChunkRows(attention=32, trimul=512, transition=256, error=256)
    assert small == ChunkRows(attention=4, trimul=64, transition=32, error=32)
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        for name in OPERATIONS:
            got = operation_error._plain_operation(name, p, pair, pair_mask, job)
            want = operation_error._plain_operation(name, p, pair, pair_mask, small)
            assert per_vector(got, want, mask, rows=job.error) < 1e-6, name
            del got, want
        got = plain_pairformer_iteration(p, pair, pair_mask, single, seq_mask, job)
        want = plain_pairformer_iteration(p, pair, pair_mask, single, seq_mask, small)
        assert per_vector(got[0], want[0], mask, rows=job.error) < 1e-6 and per_vector(got[1], want[1], valid) < 1e-6
    finally:
        torch.set_float32_matmul_precision(precision)
