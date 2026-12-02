"""Guard test for the 32-bit offset of the pair-logits store, on a GPU.

AF3's single attention takes 16 heads of pair logits ``[16, N, N]`` (``project_pair_logits``,
``src/ops/attention.py:36-45``). The Triton kernel stores head ``h`` at ``o_off + h * son`` with ``son = N * N``
(``src/kernels/_linear_triton.py:89``). Without the int64 cast there, ``h * son`` is an int32 product, so head ``h``
wraps when ``h * N**2 >= 2**31``: head 15 from 11,966 tokens, heads 13-15 at 12,928 and heads 11-15 at 14,336. A
wrapped head lands ``2**32`` elements (8 GiB of bf16) below its place, at most 4 GiB below the logits, and its own
slots stay unwritten.

Each length runs one row band and one column band as ``PairLogits._add`` does (``src/runtime/pair_stream.py:609-617``).
The logits are the tail of one NaN-filled buffer after a 5 GiB guard, so every wrapped store lands in the guard. After
each band the test asks whether every head of the band was written, whether the guard holds a written element, and
whether the written heads match the torch backend. On the kernel without the cast it fails from 12,032 tokens with
"head h unwritten: int32 offset wrap" and passes at 11,904. With the cast it passes at every length. The peak is about
13 GiB at 14,336 tokens.

compute-sanitizer's memcheck cannot see these stores, as they stay inside the buffer. memcheck of the 14,336 column
band without a guard, under ``PYTORCH_NO_CUDA_MEMORY_CACHING=1``, is a separate manual run.
"""

import importlib.util
import traceback

import pytest
import torch

from src.ops.attention import project_pair_logits
from src.ops.weights import PairLogitsWeights

_TRITON = importlib.util.find_spec("triton") is not None
HEADS, CHANNELS, BAND = 16, 128, 128
GUARD = 5 * 2**30 // 2  # elements, 5 GiB of bf16: a wrapped offset h * N**2 - 2**32 is never below -2**31 (4 GiB)
# bf16 keeps 8 significant bits, so one rounding moves a logit of size 1 by up to 2**-8. The backends round the
# normalized input and the result on their own and sum in other orders, so they differ by a few such steps: 2e-2 is
# about five of them. The defect does not rest on this tolerance: an unwritten slot stays NaN, which no tolerance takes.
ATOL = RTOL = 2e-2


def _written(guard):
    """The elements of the guard that are not NaN, counted in chunks, so no mask of the whole guard exists."""
    step = 2**28
    return sum(int((~guard[i:i + step].isnan()).sum()) for i in range(0, guard.numel(), step))


def _band_problems(length, device="cuda"):
    """Write a row band and a column band of the logits on the Triton backend, and give each problem as a line.

    Every CUDA tensor lives in this frame, so the memory of a length goes when the function returns."""
    g = torch.Generator(device=device).manual_seed(length)
    w = PairLogitsWeights(norm_scale=1 + 0.1 * torch.randn(CHANNELS, generator=g, device=device),
                          norm_offset=0.1 * torch.randn(CHANNELS, generator=g, device=device),
                          projection=torch.randn(CHANNELS, HEADS, generator=g, device=device) / CHANNELS**0.5)
    bands = {"rows": torch.randn(BAND, length, CHANNELS, generator=g, device=device, dtype=torch.bfloat16),
             "columns": torch.randn(length, BAND, CHANNELS, generator=g, device=device, dtype=torch.bfloat16)}
    # The torch backend's logits of each band only, [16, 128, N] and [16, N, 128], before the large buffer exists
    want = {axis: project_pair_logits(act, w, backend="torch", fast_variance=True) for axis, act in bands.items()}
    buf = torch.full((GUARD + HEADS * length * length,), float("nan"), dtype=torch.bfloat16, device=device)
    logits = buf[GUARD:].view(HEADS, length, length)
    problems = []
    for axis, act in bands.items():  # check each band before the next one: they share the corner [:, :128, :128]
        out = logits[:, :BAND] if axis == "rows" else logits[:, :, :BAND]
        project_pair_logits(act, w, backend="triton", fast_variance=True, out=out)
        unwritten = [h for h in range(HEADS) if bool(out[h].isnan().all())]
        problems += [f"{axis} band: head {h} unwritten: int32 offset wrap" for h in unwritten]
        written = _written(buf[:GUARD])
        if written:
            problems.append(f"{axis} band: guard written: {written} elements, wrapped stores")
        heads = [h for h in range(HEADS) if h not in unwritten]
        try:
            torch.testing.assert_close(out[heads], want[axis][heads], atol=ATOL, rtol=RTOL)
        except AssertionError as e:
            problems.append(f"{axis} band: written heads differ from the torch backend: {e}")
    return problems


@pytest.mark.cuda
@pytest.mark.skipif(not (_TRITON and torch.cuda.is_available()),
                    reason="needs a GPU: the store wraps in the compiled kernel, and the buffer takes up to 11 GiB")
@pytest.mark.parametrize("length", [11904, 12032, 14336])
def test_pair_logits_bands_write_every_head_and_nothing_below(length):
    try:
        problems = _band_problems(length)
    except Exception:  # the failure as text, so no traceback holds this length's buffers into the next length
        problems = [traceback.format_exc()]
    torch.cuda.empty_cache()
    import triton

    print(f"N={length} triton {triton.__version__}: " + ("; ".join(problems) or "every head written, guard clean"))
    assert not problems, f"N={length}: " + "; ".join(problems)
