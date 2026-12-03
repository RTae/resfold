"""The error that each BF16 operation of the trunk pairformer adds, level 2 of the evidence ladder.

The error of a vector is the largest absolute difference over its channels, divided by the largest absolute value of
the float32 reference over the same channels. A case reports the median and the worst vector over the valid
tokens. ``tests/core/models/af3/test_fast_trunk.py`` uses the same measure, inputs and fused cases.

Plain operations chunk rows to bound intermediate tensors while retaining the port's calls.
A one-chunk run gives the port's bits; a zero-error control checks determinism and aliasing,
not the rounding introduced by chunk boundaries. All float32 products use highest precision.
Fused and plain BF16/float32 forms share the plain float32 reference. Peaks include the held
reference outputs and BF16 input; cold timing can include compilation and is not timing evidence.
Inputs, statuses and CUDA checks: benchmarks/accuracy/README-numerical.md.
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

    # Before torch loads, so that PyTorch reads it: StreamFold's default allocator, expandable segments.
    if not any(name in os.environ for name in VARIABLES):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
import importlib.metadata  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy._records import commit  # noqa: E402
from src.kernels.primitives import gated_linear_unit, linear  # noqa: E402
from src.models.af3 import (  # noqa: E402
    OfficialParams,
    ParamScope,
    load_official_params,
    random_official_params,
)
from src.models.af3.blocks import self_attention  # noqa: E402
from src.models.af3.fast_trunk import (  # noqa: E402
    _grid_self_attention,
    _transition,
    _triangle_multiplication,
    fast_pairformer_iteration,
)
from src.models.af3.trunk import (  # noqa: E402
    _CHANNEL_FIRST,
    INCOMING,
    OUTGOING,
    TRUNK_PAIRFORMER_SCOPE,
    _grid_attention,
    _ln,
    transition_block,
)
from src.runtime.allocator import allocator_in_effect  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402

__all__ = ["COLUMNS", "ChunkRows", "bf16_cases", "chunk_plan", "chunk_rows", "main", "pair_inputs", "per_vector",
           "per_vector_errors", "plain_pairformer_iteration", "plain_transition", "plain_triangle_attention",
           "plain_triangle_multiplication", "run_length", "operation_test_policy"]

MIB = 1 << 20
FLOAT32_BYTES = 4  # the plain port's logits and GLU products are float32 in both precisions

GIB = 1 << 30
# The fused BF16 policy of the operation tests at 96 tokens.
TEST_LENGTH = 96
TEST_BAND_ROWS = 40
TEST_TRIMUL_BAND_ROWS = 64
LAYER = 3
SEED = 0
CHUNK_MIB = 512
# --dry: 20 tokens on the CPU, bands of 7 and 5 rows as in the CPU tests, and chunks of 19, 6 and 3 rows and 3 error
# rows, so that every chunked loop ends in a tail chunk.
DRY_LENGTH = 20
DRY_BAND_ROWS = 7
DRY_TRIMUL_BAND_ROWS = 5
DRY_CHUNK_MIB = 0.12
DRY_WEIGHTS_SEED = 4
DRY_WEIGHTS_SCALE = 0.05

OPERATIONS = ("triangle_multiplication_outgoing", "triangle_multiplication_incoming", "pair_attention1",
              "pair_attention2", "pair_transition")
ITERATION = "pairformer_iteration"
PRECISIONS = {"bfloat16": torch.bfloat16, "float32": torch.float32}
FORMS = (("fused", "bfloat16"), ("plain", "bfloat16"), ("fused", "float32"), ("plain", "float32"))
COLUMNS = ["gpu", "n", "masked_tokens", "operation", "output", "precision", "form", "backend", "band_rows",
           "trimul_band_rows", "trimul_contraction", "chunk_mib", "matmul_precision", "allocator", "weights", "layer",
           "seed", "median_per_vector", "worst_per_vector", "cold_seconds", "peak_allocated_gib", "peak_reserved_gib",
           "status", "torch", "triton", "commit", "job", "restart"]


def per_vector_errors(got, want, valid, rows=None):
    """The error of each valid vector, in the order of ``got[valid]``, computed ``rows`` leading rows at a time.

    ``valid`` masks the leading axes of ``got``, such as ``[N, N]`` for the pair or ``[N]`` for the single track.
    """
    num = got.shape[0]
    rows = num if rows is None else rows
    parts = []
    for r0 in range(0, num, rows):
        keep = valid[r0:r0 + rows]
        g, w = got[r0:r0 + rows][keep].float(), want[r0:r0 + rows][keep].float()
        parts.append((g - w).abs().amax(-1) / w.abs().amax(-1).clamp_min(1e-12))
    return torch.cat(parts)


def per_vector(got, want, valid, reduce="max", rows=None):
    """The worst (``"max"``) or the median vector's error of :func:`per_vector_errors`."""
    rel = per_vector_errors(got, want, valid, rows)
    return float(rel.max() if reduce == "max" else rel.median())


def pair_inputs(n, device, seed=0):
    """Random pair ``[n, n, 128]`` and single ``[n, 384]`` activations from a CPU generator, so every device gets
    the same values. The last three tokens are masked."""
    g = torch.Generator().manual_seed(seed)
    pair = torch.randn(n, n, 128, generator=g).to(device)
    single = torch.randn(n, 384, generator=g).to(device)
    seq_mask = torch.ones(n)
    seq_mask[-3:] = 0
    pair_mask = seq_mask[:, None] * seq_mask[None, :]
    return pair, single, pair_mask.to(device), seq_mask.to(device)


def operation_test_policy():
    """The fused BF16 policy of the operation tests."""
    return FastPolicy(backend="triton", dtype=torch.bfloat16, band_rows=TEST_BAND_ROWS,
                      trimul_band_rows=TEST_TRIMUL_BAND_ROWS)


def bf16_cases(official_params, n=96, device="cuda", policy=None):
    """Layer 3 of the trunk pairformer in the stored dtype and in float32, the inputs of :func:`pair_inputs`, and
    the fused BF16 policy, by default that of the operation tests."""
    params = official_params.to(device=device)
    p16 = ParamScope(params, TRUNK_PAIRFORMER_SCOPE, layer=3)
    p32 = ParamScope(params.to(dtype=torch.float32), TRUNK_PAIRFORMER_SCOPE, layer=3)
    pair, single, pair_mask, seq_mask = pair_inputs(n, device)
    policy = operation_test_policy() if policy is None else policy
    return p16, p32, pair, single, pair_mask, seq_mask, policy


def chunk_rows(n, bytes_per_row, budget):
    """The rows of a chunk whose largest tensor holds ``bytes_per_row`` bytes per row: at most ``budget`` bytes,
    and at least one row."""
    return max(1, min(n, budget // bytes_per_row))


@dataclasses.dataclass(frozen=True)
class ChunkRows:
    """Rows per chunk of each plain operation and of the error measure."""

    attention: int
    trimul: int
    transition: int
    error: int


def chunk_plan(p: ParamScope, n, budget):
    """The rows per chunk at ``n`` tokens for a budget of ``budget`` bytes per chunk tensor.

    The largest tensor of a chunk of ``r`` rows is the attention logits ``[r, H, n, n]``, the triangle
    multiplication GLU product ``[r * n, 2C]`` and the transition GLU product ``[r * n, I]``, all float32. The error
    measure takes a quarter of the budget for its float32 rows ``[r, n, C]``.
    """
    heads = p.child("pair_attention1").get("q_projection", "weights").shape[0]
    projection = p.child("triangle_multiplication_outgoing").get("projection", "weights").shape[1]
    intermediate = p.child("pair_transition").get("transition1", "weights").shape[1] // 2
    channels = p.child("pair_transition").get("transition1", "weights").shape[0]
    return ChunkRows(attention=chunk_rows(n, heads * n * n * FLOAT32_BYTES, budget),
                     trimul=chunk_rows(n, n * projection * FLOAT32_BYTES, budget),
                     transition=chunk_rows(n, n * intermediate * FLOAT32_BYTES, budget),
                     error=chunk_rows(n, n * channels * FLOAT32_BYTES, budget // 4))


@torch.no_grad()
def plain_transition(p: ParamScope, act, rows):
    """``trunk.transition_block`` on chunks of ``rows`` rows. Rows are independent."""
    out = torch.empty_like(act)
    for r0 in range(0, act.shape[0], rows):
        out[r0:r0 + rows] = transition_block(p, act[r0:r0 + rows])
    return out


@torch.no_grad()
def plain_triangle_attention(p: ParamScope, act, pair_mask, *, transpose: bool, rows):
    """``trunk.grid_self_attention`` with ``trunk._grid_attention`` on chunks of ``rows`` rows.

    The swapped mask, the LayerNorm and the pair bias ``[H, N, N]`` from the untransposed ``act`` are those of
    ``src/models/af3/trunk.py:142-147``, built once for the whole grid.
    """
    pair_mask = pair_mask.transpose(-1, -2)
    act = _ln(p, "act_norm", act)
    bias = linear(act, p.get("pair_bias_projection", "weights")).permute(2, 0, 1)
    if transpose:
        act = act.transpose(-2, -3)
    mask = pair_mask[:, None, None, :].to(torch.bool)
    out = torch.empty_like(act)
    for r0 in range(0, act.shape[0], rows):
        out[r0:r0 + rows] = _grid_attention(p, act[r0:r0 + rows], mask[r0:r0 + rows], bias)
    return out.transpose(-2, -3) if transpose else out


@torch.no_grad()
def plain_triangle_multiplication(p: ParamScope, act, mask, *, equation: str, rows):
    """``trunk.triangle_multiplication`` on chunks of ``rows`` rows (``src/models/af3/trunk.py:167-182``).

    The projection ``[2C, N, N]`` is built in row chunks. Each chunk of output rows ``i`` then contracts its rows of
    ``a`` (outgoing) or its columns of ``b`` (incoming) with the whole other operand.
    """
    if equation not in _CHANNEL_FIRST:
        raise ValueError(f"unknown triangle equation {equation!r}")
    n, num_channels = act.shape[0], act.shape[-1]
    act = _ln(p, "left_norm_input", act)
    weights_glu = torch.stack([p.get("gate", "weights"), p.get("projection", "weights")], dim=1)
    projection = torch.empty((2 * num_channels, n, act.shape[1]), device=act.device, dtype=act.dtype)
    for r0 in range(0, n, rows):
        part = gated_linear_unit(act[r0:r0 + rows], weights_glu, "sigmoid").permute(2, 0, 1)
        projection[:, r0:r0 + rows] = part * mask[None, r0:r0 + rows].to(part.dtype)
        del part
    projection = projection.reshape(num_channels, 2, *projection.shape[1:])
    a, b = projection[:, 0], projection[:, 1]
    out = torch.empty_like(act)
    for r0 in range(0, n, rows):
        if equation == OUTGOING:
            upd = torch.einsum(_CHANNEL_FIRST[equation], a[:, r0:r0 + rows], b)
        else:
            upd = torch.einsum(_CHANNEL_FIRST[equation], a, b[:, :, r0:r0 + rows])
        upd = linear(_ln(p, "center_norm", upd.permute(1, 2, 0)), p.get("output_projection", "weights"))
        gate_out = linear(act[r0:r0 + rows], p.get("gating_linear", "weights"))
        out[r0:r0 + rows] = upd * torch.sigmoid(gate_out)
    return out


@torch.no_grad()
def plain_pairformer_iteration(p: ParamScope, act, pair_mask, single_act, seq_mask, chunks: ChunkRows):
    """``trunk.pairformer_iteration`` with the single track (``src/models/af3/trunk.py:218-234``), each pair update
    computed by the chunked operations above. The single track runs whole: its logits are ``[16, N, N]``."""
    act = act + plain_triangle_multiplication(p.child("triangle_multiplication_outgoing"), act, pair_mask,
                                              equation=OUTGOING, rows=chunks.trimul)
    act += plain_triangle_multiplication(p.child("triangle_multiplication_incoming"), act, pair_mask,
                                         equation=INCOMING, rows=chunks.trimul)
    act += plain_triangle_attention(p.child("pair_attention1"), act, pair_mask, transpose=False,
                                    rows=chunks.attention)
    act += plain_triangle_attention(p.child("pair_attention2"), act, pair_mask, transpose=True,
                                    rows=chunks.attention)
    act += plain_transition(p.child("pair_transition"), act, chunks.transition)
    pair_logits = linear(_ln(p, "single_pair_logits_norm", act), p.get("single_pair_logits_projection", "weights"))
    pair_logits = pair_logits.permute(2, 0, 1)
    num_head = pair_logits.shape[0]
    single_act = single_act + self_attention(p, single_act, seq_mask, pair_logits, num_head=num_head,
                                             name="single_attention_")
    single_act += transition_block(p.child("single_transition"), single_act)
    return act, single_act


def _fused_operation(name, p: ParamScope, act, pair_mask, policy: FastPolicy):
    """``act`` plus the fused operation's update, written into ``act``."""
    if name.startswith("triangle_multiplication"):
        return _triangle_multiplication(p.child(name), act, pair_mask, outgoing=name.endswith("outgoing"),
                                        policy=policy)
    if name.startswith("pair_attention"):
        return _grid_self_attention(p.child(name), act, pair_mask, transpose=name == "pair_attention2", policy=policy)
    return _transition(p.child(name), act, policy)


def _plain_operation(name, p: ParamScope, act, pair_mask, chunks: ChunkRows):
    """``act`` plus the chunked plain operation's update, in a new tensor. ``upd + act`` has the bits of the
    port's ``act + upd``."""
    if name.startswith("triangle_multiplication"):
        upd = plain_triangle_multiplication(p.child(name), act, pair_mask,
                                            equation=OUTGOING if name.endswith("outgoing") else INCOMING,
                                            rows=chunks.trimul)
    elif name.startswith("pair_attention"):
        upd = plain_triangle_attention(p.child(name), act, pair_mask, transpose=name == "pair_attention2",
                                       rows=chunks.attention)
    else:
        upd = plain_transition(p.child(name), act, chunks.transition)
    return upd.add_(act)


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _reset_peak(device):
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _peaks(device):
    if torch.device(device).type != "cuda":
        return "", ""
    return (f"{torch.cuda.max_memory_allocated(device) / GIB:.3f}",
            f"{torch.cuda.max_memory_reserved(device) / GIB:.3f}")


def _measure(run, wants, valids, rows, device):
    """Run one form and judge each of its outputs against its reference. Returns the per-output errors, the
    seconds, the peaks and the status."""
    _reset_peak(device)
    try:
        _sync(device)
        start = time.perf_counter()
        outputs = run()
        _sync(device)
        seconds = time.perf_counter() - start
        errors = []
        for got, want, valid in zip(outputs, wants, valids, strict=True):
            rel = per_vector_errors(got, want, valid, rows)
            errors.append((float(rel.median()), float(rel.max())))
        del outputs
        return errors, seconds, *_peaks(device), "ok"
    except torch.OutOfMemoryError:
        return [(math.nan, math.nan)] * len(wants), math.nan, *_peaks(device), "oom"


def run_length(params: OfficialParams, n, device, *, policy16: FastPolicy, chunk_mib=CHUNK_MIB, emit=print):
    """Every case at ``n`` tokens on ``device``: 28 rows, handed to ``emit`` one at a time as dicts of the case's
    own columns. ``params`` holds the trunk pairformer in its stored dtype."""
    p16 = ParamScope(params.to(device=device), TRUNK_PAIRFORMER_SCOPE, layer=LAYER)
    p32 = ParamScope(params.to(device=device, dtype=torch.float32), TRUNK_PAIRFORMER_SCOPE, layer=LAYER)
    policies = {"bfloat16": policy16, "float32": dataclasses.replace(policy16, dtype=torch.float32)}
    weights = {"bfloat16": p16, "float32": p32}
    chunks = chunk_plan(p32, n, int(chunk_mib * MIB))
    pair, single, pair_mask, seq_mask = pair_inputs(n, "cpu", SEED)
    pair_mask, seq_mask = pair_mask.to(device), seq_mask.to(device)
    valid = seq_mask.bool()
    pair_valid = valid[:, None] & valid[None, :]
    case = dict(n=n, masked_tokens=int((~valid).sum()), chunk_mib=chunk_mib, layer=LAYER, seed=SEED)

    def form_columns(form, precision):
        policy = policies[precision]
        if form == "plain":
            return dict(form=form, precision=precision, backend="port", band_rows="", trimul_band_rows="",
                        trimul_contraction="")
        return dict(form=form, precision=precision, backend=policy.backend, band_rows=policy.band_rows,
                    trimul_band_rows=policy.trimul_band_rows or "whole", trimul_contraction=policy.trimul_contraction)

    def emit_rows(operation, outputs, form, precision, measured):
        errors, seconds, allocated, reserved, status = measured
        for output, (median, worst) in zip(outputs, errors, strict=True):
            emit({**case, **form_columns(form, precision), "operation": operation, "output": output,
                  "median_per_vector": median, "worst_per_vector": worst, "cold_seconds": seconds,
                  "peak_allocated_gib": allocated, "peak_reserved_gib": reserved, "status": status})

    def operation(name):
        # One function per operation, so that its input and reference leave memory when it returns.
        x16 = pair.to(device=device, dtype=torch.bfloat16)
        try:
            want = _plain_operation(name, p32, x16.float(), pair_mask, chunks)
        except torch.OutOfMemoryError:
            want = None
        for form, precision in FORMS:
            if want is None:
                emit_rows(name, ("pair",), form, precision,
                          ([(math.nan, math.nan)], math.nan, *_peaks(device), "reference_oom"))
                continue
            p, dtype, policy = weights[precision], PRECISIONS[precision], policies[precision]
            if form == "fused":
                def run(p=p, dtype=dtype, policy=policy):
                    return (_fused_operation(name, p, x16.to(dtype, copy=True), pair_mask, policy),)
            else:
                def run(p=p, dtype=dtype):
                    return (_plain_operation(name, p, x16.to(dtype), pair_mask, chunks),)
            emit_rows(name, ("pair",), form, precision, _measure(run, (want,), (pair_valid,), chunks.error, device))

    def iteration():
        try:
            wants = plain_pairformer_iteration(p32, pair.to(device), pair_mask, single.to(device), seq_mask, chunks)
        except torch.OutOfMemoryError:
            wants = None
        for form, precision in FORMS:
            if wants is None:
                emit_rows(ITERATION, ("pair", "single"), form, precision,
                          ([(math.nan, math.nan)] * 2, math.nan, *_peaks(device), "reference_oom"))
                continue
            p, dtype, policy = weights[precision], PRECISIONS[precision], policies[precision]
            if form == "fused":
                def run(p=p, policy=policy):
                    # A fresh float32 input, as in the BF16 tests. In place, the float32 policy writes into it.
                    return fast_pairformer_iteration(p, pair.to(device, copy=True), pair_mask, single.to(device),
                                                     seq_mask, policy=policy, inplace=True)
            else:
                def run(p=p, dtype=dtype):
                    return plain_pairformer_iteration(p, pair.to(device=device, dtype=dtype), pair_mask,
                                                      single.to(device=device, dtype=dtype), seq_mask, chunks)
            emit_rows(ITERATION, ("pair", "single"), form, precision,
                      _measure(run, wants, (pair_valid, valid), chunks.error, device))

    for name in OPERATIONS:
        operation(name)
    iteration()


def _trunk_pairformer(params: OfficialParams) -> OfficialParams:
    """The trunk pairformer's scopes only, so the rest of the model takes no GPU memory."""
    tree = {scope: leaves for scope, leaves in params.tree.items() if scope.startswith(TRUNK_PAIRFORMER_SCOPE + "/")}
    return OfficialParams(tree, params.identifier)


def _version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return ""


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--weights", default=os.environ.get("STREAMFOLD_AF3_WEIGHTS"),
                        help="the official af3.bin.zst (default: $STREAMFOLD_AF3_WEIGHTS)")
    parser.add_argument("--lengths", type=int, nargs="+", help="token counts (default 96 1024 2048, --dry 20)")
    parser.add_argument("--out", required=True, help="the CSV; rows are appended, with a header when it is new")
    parser.add_argument("--chunk-mib", type=float, help=f"the budget of a chunk tensor in MiB (default {CHUNK_MIB})")
    parser.add_argument("--dry", action="store_true", help="CPU, random weights, the fused form on PyTorch")
    args = parser.parse_args(argv)
    if args.lengths is None:
        args.lengths = [DRY_LENGTH] if args.dry else [TEST_LENGTH, 1024, 2048]
    if any(n < 4 for n in args.lengths):
        parser.error("each length needs 4 tokens or more, as the last 3 are masked")
    if args.chunk_mib is None:
        args.chunk_mib = DRY_CHUNK_MIB if args.dry else CHUNK_MIB
    if args.chunk_mib <= 0:
        parser.error("--chunk-mib must be positive")
    if not args.dry and not args.weights:
        parser.error("give --weights or set STREAMFOLD_AF3_WEIGHTS")
    return args


def main(argv=None):
    args = parse_args(argv)
    torch.set_float32_matmul_precision("highest")
    if args.dry:
        device = "cpu"
        params = random_official_params(seed=DRY_WEIGHTS_SEED, scale=DRY_WEIGHTS_SCALE)
        weights = f"random seed {DRY_WEIGHTS_SEED}"
    else:
        if not torch.cuda.is_available():
            print("FAIL: no CUDA device; this writer measures on a GPU (or run --dry)", file=sys.stderr)
            return 1
        device = "cuda"
        params = load_official_params(args.weights)
        weights = Path(args.weights).name
    params = _trunk_pairformer(params)
    run_columns = dict(gpu=torch.cuda.get_device_name() if device == "cuda" else "cpu",
                       matmul_precision=torch.get_float32_matmul_precision(), allocator=allocator_in_effect(),
                       weights=weights, torch=torch.__version__, triton=_version("triton"), commit=commit(),
                       job=os.environ.get("SLURM_JOB_ID", ""),
                       restart=os.environ.get("SLURM_RESTART_COUNT", "0"))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists() or out.stat().st_size == 0
    controls_off = []
    with out.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        if new:
            writer.writeheader()

        def emit(row):
            row = {**run_columns, **row}
            writer.writerow(row)
            handle.flush()
            print(f"{row['n']} {row['operation']} {row['output']} {row['form']} {row['precision']}: median "
                  f"{row['median_per_vector']:.3g} worst {row['worst_per_vector']:.3g} {row['status']}", flush=True)
            if (row["form"], row["precision"], row["status"]) == ("plain", "float32", "ok") and (
                    row["median_per_vector"] != 0.0 or row["worst_per_vector"] != 0.0):
                controls_off.append(f"{row['n']} {row['operation']} {row['output']}")

        for n in args.lengths:
            if args.dry:
                policy16 = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=DRY_BAND_ROWS,
                                      trimul_band_rows=DRY_TRIMUL_BAND_ROWS)
            elif n == TEST_LENGTH:
                policy16 = operation_test_policy()
            else:
                policy16 = FastPolicy(backend="triton", dtype=torch.bfloat16)
            with torch.no_grad():
                run_length(params, n, device, policy16=policy16, chunk_mib=args.chunk_mib, emit=emit)
    if controls_off:
        print(f"FAIL: plain float32 differs from its own reference: {', '.join(controls_off)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
