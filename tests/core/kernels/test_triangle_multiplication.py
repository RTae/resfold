import importlib.util
import os

import pytest
import torch

from src.kernels.constants import RTX_4090_SHARED_MEMORY
from src.kernels.primitives import layer_norm, linear
from src.kernels.triangle_multiplication import (
    TriangleMultiplicationStages,
    TriangleMultiplicationWeights,
    reference_triangle_multiplication,
    triangle_multiplication,
)
from tests.helpers.exact_trimul import exact_inputs, exact_stages  # noqa: F401  (fixture)

_TRITON = importlib.util.find_spec("triton") is not None
_DEVICE = "cuda" if torch.cuda.is_available() else ("cpu" if os.environ.get("TRITON_INTERPRET") == "1" else None)
needs_triton = pytest.mark.skipif(not (_TRITON and _DEVICE), reason="needs CUDA, or TRITON_INTERPRET=1 with Triton")

# The channels of AF3's trunk and template triangle multiplications. The test builds its own random
# weights, so the shared kernels need no model package.
_TRUNK, _TEMPLATE = 128, 64
# The epilogue case: an offset at which float32 keeps the two-pass LayerNorms within _EPILOGUE_ATOL of
# float64, and the fast variance does not.
_CENTER_OFFSET, _EPILOGUE_ATOL = 100.0, 1e-3


def _weights(c, direction, device, seed):
    """Random weights in the stored layouts, rounded to BF16 as a checkpoint stores them. The LayerNorms
    have unit scales and zero offsets."""
    g = torch.Generator().manual_seed(2 * seed + (direction == "incoming"))

    def matrix(rows, cols):
        return (torch.randn(rows, cols, generator=g) * 0.2).to(torch.bfloat16).to(device, torch.float32)

    ones, zeros = torch.ones(c, device=device), torch.zeros(c, device=device)
    return TriangleMultiplicationWeights(ones, zeros, matrix(c, 2 * c), matrix(c, 2 * c), ones, zeros,
                                         matrix(c, c), matrix(c, c))


def _case(c, direction, n, device, dtype, seed):
    w = _weights(c, direction, device, seed)
    g = torch.Generator().manual_seed(seed)
    act = torch.randn(n, n, c, generator=g).to(device, dtype)
    mask = torch.ones(n, n)
    mask[-3:, :] = 0
    mask[:, -3:] = 0
    return act, mask.to(device), w


@needs_triton
@pytest.mark.parametrize(("direction", "c"), [
    pytest.param("outgoing", _TRUNK, id="outgoing-128"),
    pytest.param("incoming", _TEMPLATE, id="incoming-64"),
])
def test_triton_float32_matches_reference(c, direction):
    act, mask, w = _case(c, direction, 24, _DEVICE, torch.float32, 3)
    outgoing = direction == "outgoing"
    got = triangle_multiplication(act, mask, w, outgoing=outgoing, fast_variance=True, backend="triton")
    want = reference_triangle_multiplication(act, mask, w, outgoing=outgoing, fast_variance=True)
    torch.testing.assert_close(got, want, atol=2e-4, rtol=2e-4)


@pytest.mark.cuda
@pytest.mark.skipif(not (_TRITON and torch.cuda.is_available()),
                    reason="needs a GPU: the Triton interpreter computes tl.dot on bfloat16 inputs wrongly")
@pytest.mark.parametrize("direction", ["outgoing", "incoming"])
def test_triton_bfloat16_tracks_the_float32_reference(direction):
    act, mask, w = _case(_TRUNK, direction, 96, "cuda", torch.bfloat16, 5)
    outgoing = direction == "outgoing"
    got = triangle_multiplication(act, mask, w, outgoing=outgoing, fast_variance=True, backend="triton")
    want = reference_triangle_multiplication(act.float(), mask, w, outgoing=outgoing, fast_variance=True)
    # The path rounds to BF16 six times. Its worst element error follows the pre-gate projection, up to 0.085
    # in 160 seeded draws of a CPU emulation, so atol 5e-2 failed one element in about 1 draw of 30. The mean
    # error stays below 0.6% of the mean output in every draw.
    err = (got.float() - want).abs()
    torch.testing.assert_close(got.float(), want, atol=7.5e-2, rtol=5e-2)
    assert err.mean() <= 1e-2 * want.abs().mean()


@needs_triton
@pytest.mark.parametrize(("contraction", "band_rows", "direction"), [
    pytest.param("cublas", 5, "outgoing", id="cublas-5-outgoing"),
    pytest.param("triton", 16, "outgoing", id="triton-16-outgoing"),
    pytest.param("triton", 16, "incoming", id="triton-16-incoming"),
])
def test_triton_residual_updates_act_in_place(direction, contraction, band_rows):
    # 19 rows in bands of 5 or 16 leave a tail band. The mask covers the last three rows and columns.
    act, mask, w = _case(_TRUNK, direction, 19, _DEVICE, torch.float32, 6)
    outgoing = direction == "outgoing"
    want = act + reference_triangle_multiplication(act, mask, w, outgoing=outgoing, fast_variance=True)
    got = triangle_multiplication(act, mask, w, outgoing=outgoing, fast_variance=True, backend="triton",
                                  residual=True, band_rows=band_rows, contraction=contraction)
    assert got is act
    torch.testing.assert_close(act, want, atol=2e-4, rtol=2e-4)


def _bands_give_the_bits_of_one_band(device, dtype, n):
    # n and every band are multiples of 16, as the bit-identity needs. The tail bands are shorter.
    for direction in ("outgoing", "incoming"):
        act, mask, w = _case(_TRUNK, direction, n, device, dtype, 10)
        outgoing = direction == "outgoing"
        one = triangle_multiplication(act, mask, w, outgoing=outgoing, fast_variance=True, backend="triton",
                                      contraction="triton")
        for band_rows in (16, 32, 64, 112):
            got = triangle_multiplication(act, mask, w, outgoing=outgoing, fast_variance=True, backend="triton",
                                          band_rows=band_rows, contraction="triton")
            assert torch.equal(got, one), (direction, band_rows)


@needs_triton
def test_triton_contraction_bands_are_bit_identical_float32():
    _bands_give_the_bits_of_one_band(_DEVICE, torch.float32, 48)


@pytest.mark.cuda
@pytest.mark.skipif(not (_TRITON and torch.cuda.is_available()),
                    reason="needs a GPU: the Triton interpreter computes tl.dot on bfloat16 inputs wrongly")
def test_triton_contraction_bands_are_bit_identical_bfloat16():
    # 208 rows leave a tail band in every band size but 16, and span two 128-row tiles of the kernel.
    _bands_give_the_bits_of_one_band("cuda", torch.bfloat16, 208)


def test_triton_contraction_needs_bands_of_16():
    # Triton compiles another variant when a row count is not a multiple of 16, and its LayerNorm sums
    # can add in another order (a band of 7 rows at N = 200 differs from one band on an RTX 4090).
    act, mask, w = _case(_TRUNK, "outgoing", 6, "cpu", torch.float32, 0)
    with pytest.raises(ValueError, match="multiple of 16"):
        triangle_multiplication(act, mask, w, outgoing=True, fast_variance=True, backend="triton", band_rows=7,
                                contraction="triton")


# ------------------------------------------------------------------ OpenFold3's two-pass LayerNorms


def _openfold3_update(act, mask, w, *, outgoing):
    """OpenFold3's triangle multiplication (``triangular_multiplicative_update.py:651-737`` at v0.5.0) in float64:
    both LayerNorms two-pass, by ``torch.nn.functional.layer_norm``, on the interleaved weights of
    ``TriangleMultiplicationWeights`` (channel ``2c`` feeds ``a``, ``2c + 1`` feeds ``b``)."""
    x = torch.nn.functional.layer_norm(act.double(), act.shape[-1:], w.ln_scale.double(), w.ln_offset.double(),
                                       eps=1e-5)
    keep = mask.double()[..., None]
    a = keep * torch.sigmoid(x @ w.w_gate[:, 0::2].double()) * (x @ w.w_projection[:, 0::2].double())
    b = keep * torch.sigmoid(x @ w.w_gate[:, 1::2].double()) * (x @ w.w_projection[:, 1::2].double())
    out = torch.einsum("ikc,jkc->ijc" if outgoing else "kjc,kic->ijc", a, b)
    out = torch.nn.functional.layer_norm(out, out.shape[-1:], w.center_scale.double(), w.center_offset.double(),
                                         eps=1e-5)
    return (out @ w.w_output.double()) * torch.sigmoid(x @ w.w_gating.double())


def _offset_case(direction, n, device, seed):
    """A case whose pair entries sit far from zero, as a trunk's pair does after many updates: the fast variance
    then loses the variance to rounding in float32, and the two-pass variance keeps it."""
    act, mask, w = _case(_TRUNK, direction, n, device, torch.float32, seed)
    return act + 300.0, mask, w


@pytest.mark.parametrize("direction", ["outgoing"])
def test_the_reference_takes_openfold3s_two_pass_layer_norms(direction):
    act, mask, w = _offset_case(direction, 12, "cpu", 11)
    outgoing = direction == "outgoing"
    want = _openfold3_update(act, mask, w, outgoing=outgoing)
    two_pass = reference_triangle_multiplication(act, mask, w, outgoing=outgoing, fast_variance=False)
    fast = reference_triangle_multiplication(act, mask, w, outgoing=outgoing, fast_variance=True)
    torch.testing.assert_close(two_pass.double(), want, atol=1e-3, rtol=1e-3)
    # The keyword reaches the LayerNorms: the fast variance misses the transcription by far more.
    assert (fast.double() - want).abs().max() > 100 * (two_pass.double() - want).abs().max()


@pytest.mark.parametrize("fast_variance", [False])
def test_the_reference_passes_the_variance_to_both_layer_norms(monkeypatch, fast_variance):
    # The offset case moves only the input LayerNorm: the contraction then has a mean near zero, and the two
    # variances of the center LayerNorm agree. So the test records what each LayerNorm gets.
    from src.kernels import triangle_multiplication as trimul

    seen = []

    def spy(*args, fast_variance, **kwargs):
        seen.append(fast_variance)
        return layer_norm(*args, fast_variance=fast_variance, **kwargs)

    monkeypatch.setattr(trimul, "layer_norm", spy)
    act, mask, w = _case(_TRUNK, "outgoing", 6, "cpu", torch.float32, 0)
    reference_triangle_multiplication(act, mask, w, outgoing=True, fast_variance=fast_variance)
    assert seen == [fast_variance, fast_variance]  # the input LayerNorm, then the center LayerNorm


def _epilogue_case(device, seed, offset=_CENTER_OFFSET):
    """A contraction output ``cij`` [C, A * B] and pair rows ``x`` [A, B, C], both far from zero. Unlike
    ``_offset_case``, the contraction output itself sits far from zero, so the variance of the center
    LayerNorm decides the result too."""
    _, _, w = _case(_TRUNK, "outgoing", 4, device, torch.float32, seed)
    g = torch.Generator().manual_seed(seed)
    cij = torch.randn(_TRUNK, 24 * 24, generator=g) + offset
    x = torch.randn(24, 24, _TRUNK, generator=g) + offset
    return cij.to(device), x.to(device), w


def _epilogue_reference(cij, x, w, *, fast_center, fast_input):
    """What ``_trimul_triton.epilogue`` writes without the residual, with ``primitives`` in the dtype of
    ``cij``: the center LayerNorm of ``cij``, its output projection, and the gate from the input LayerNorm of
    ``x``. The two LayerNorms take their variances apart."""
    dt, c = cij.dtype, cij.shape[0]
    center = layer_norm(cij.t(), w.center_scale.to(dt), w.center_offset.to(dt), fast_variance=fast_center)
    xn = layer_norm(x.reshape(-1, c).to(dt), w.ln_scale.to(dt), w.ln_offset.to(dt), fast_variance=fast_input)
    return (linear(center, w.w_output.to(dt)) * torch.sigmoid(linear(xn, w.w_gating.to(dt)))).reshape(x.shape)


@needs_triton
@pytest.mark.parametrize("direction", ["outgoing", "incoming"])
@pytest.mark.parametrize("band_rows", [16])
def test_triton_two_pass_matches_the_reference(direction, band_rows):
    # 24 rows in bands of 16 leave a tail band of 8. The offset makes the two variances differ.
    # Float32 at an offset of 300 keeps about 3e-4 of the float64 result, so both compare with float64.
    act, mask, w = _offset_case(direction, 24, _DEVICE, 13)
    outgoing = direction == "outgoing"
    want = _openfold3_update(act, mask, w, outgoing=outgoing)
    got = triangle_multiplication(act, mask, w, outgoing=outgoing, fast_variance=False, backend="triton",
                                  band_rows=band_rows, contraction="triton")
    torch.testing.assert_close(got.double(), want, atol=1e-3, rtol=1e-3)
    fast = reference_triangle_multiplication(act, mask, w, outgoing=outgoing, fast_variance=True)
    assert not torch.allclose(fast.double(), want, atol=1e-3, rtol=1e-3)


@needs_triton
def test_triton_epilogue_takes_the_two_pass_center_layer_norm():
    # Within _EPILOGUE_ATOL of float64 only if both LayerNorms of the kernel take the two-pass variance.
    from src.kernels import _trimul_triton as tt

    cij, x, w = _epilogue_case(_DEVICE, 14)
    want = _epilogue_reference(cij.double(), x.double(), w, fast_center=False, fast_input=False)
    out = torch.empty_like(x)
    tt.epilogue(cij, x, w.ln_scale, w.ln_offset, w.center_scale, w.center_offset, w.w_output.contiguous(),
                w.w_gating.contiguous(), out, False, fast_variance=False)
    torch.testing.assert_close(out.double(), want, atol=_EPILOGUE_ATOL, rtol=0)


# ------------------------------------------------------------------ S-D1: OpenDDE's 384 channels in chunks

# OpenDDE's trunk triangle multiplication, three chunks of TRIMUL_CHANNEL_CHUNK channels.
_OPENDDE = 384


@needs_triton
def test_s_d1_chunked_bands_are_bit_identical_float32():
    # In place, every band of a multiple of 16 rows keeps the bits of one band, as at 128 channels.
    for direction in ("outgoing", "incoming"):
        act, mask, w = _case(_OPENDDE, direction, 48, _DEVICE, torch.float32, 35)
        outgoing = direction == "outgoing"
        one = act.clone()
        triangle_multiplication(one, mask, w, outgoing=outgoing, fast_variance=False, backend="triton",
                                residual=True, contraction="triton")
        for band_rows in (16, 32):
            got = act.clone()
            triangle_multiplication(got, mask, w, outgoing=outgoing, fast_variance=False, backend="triton",
                                    residual=True, band_rows=band_rows, contraction="triton")
            assert torch.equal(got, one), (direction, band_rows)


@pytest.mark.cuda
@pytest.mark.skipif(not (_TRITON and torch.cuda.is_available()), reason="needs CUDA to compile the kernels")
@pytest.mark.parametrize("c", [_TRUNK, _OPENDDE])
def test_s_d1_float32_launches_fit_the_rtx_4090_shared_memory(monkeypatch, c):
    from src.kernels import _trimul_triton

    shared = []

    def recording(kernel, grid, device, *args, **kwargs):
        shared.append((kernel.fn.__name__, kernel[grid](*args, **kwargs).metadata.shared))

    monkeypatch.setattr(_trimul_triton, "launch_kernel", recording)
    act, mask, w = _case(c, "outgoing", 32, "cuda", torch.float32, 37)
    triangle_multiplication(act, mask, w, outgoing=True, fast_variance=False, backend="triton", residual=True)
    names = {name for name, _ in shared}
    assert {"_project_kernel", "_epilogue_kernel"} <= names, names
    assert all(size <= RTX_4090_SHARED_MEMORY for _, size in shared), shared


@needs_triton
@pytest.mark.parametrize("band_rows", [16])
@pytest.mark.parametrize("direction", ["outgoing", "incoming"])
def test_s_d1_the_in_place_epilogue_takes_several_passes_and_a_tail(monkeypatch, direction, band_rows):
    # At 120 rows a pass, 24 rows in bands of 16 take several passes of the scratch tensor in every band, and the
    # last pass of each is short: outgoing 5 rows of 24 columns a pass, incoming 7 rows of 16, or 15 rows of the
    # 8-column tail band. Every OpenDDE fold above a few hundred tokens takes this path.
    from src.kernels import _trimul_triton, constants

    act, mask, w = _case(_OPENDDE, direction, 24, _DEVICE, torch.float32, 39)
    outgoing = direction == "outgoing"
    want = reference_triangle_multiplication(act, mask, w, outgoing=outgoing, fast_variance=False)

    def in_place():
        got = act.clone()
        triangle_multiplication(got, mask, w, outgoing=outgoing, fast_variance=False, backend="triton",
                                residual=True, band_rows=band_rows)
        return got

    one_pass = in_place()
    epilogues = []
    launch = _trimul_triton.launch_kernel

    def counting(kernel, *args, **kwargs):
        epilogues.append(kernel is _trimul_triton._epilogue_kernel)
        return launch(kernel, *args, **kwargs)

    monkeypatch.setattr(_trimul_triton, "launch_kernel", counting)
    monkeypatch.setattr(constants, "TRIMUL_CHUNKED_EPILOGUE_ROWS", 120)
    passes = in_place()
    bands = 1 if band_rows is None else 2
    assert sum(epilogues) > 2 * bands, sum(epilogues)
    torch.testing.assert_close(passes, act + want, atol=5e-4, rtol=5e-4)
    assert torch.equal(passes, one_pass)


# ---- the tile entry of the stages, on the exact stand-in of the kernels ---------------------------------------


@pytest.mark.parametrize("outgoing", [True, False], ids=["outgoing", "incoming"])
def test_a_tile_updates_its_pairs_as_the_band_does_on_exact_stand_ins(exact_stages, outgoing):  # noqa: F811
    """The tile of rows 16 to 48 by columns 16 to 32 (outgoing), or its transpose (incoming), from the ``a`` of its half
    and the ``b`` of its slab, equals those pairs of the whole grid's update as one band."""
    n, c, (h0, h1), (s0, s1) = 48, 16, (16, 48), (16, 32)
    act, mask, w = exact_inputs(n, c)
    stages = TriangleMultiplicationStages(w, act, fast_variance=True)
    b = stages.operand(act, mask).view(c, n, n)
    want = stages.update(act.clone(), mask, b, outgoing=outgoing)
    if outgoing:
        a = stages.operand_a(act[h0:h1], mask[h0:h1]).view(c, h1 - h0, n)
        slab, tile, pairs = b[:, s0:s1].contiguous(), act[h0:h1, s0:s1].contiguous(), want[h0:h1, s0:s1]
    else:
        a = stages.operand_a(act[:, h0:h1].contiguous(), mask[:, h0:h1]).view(c, n, h1 - h0)
        slab, tile, pairs = b[:, :, s0:s1].contiguous(), act[s0:s1, h0:h1].contiguous(), want[s0:s1, h0:h1]
    assert torch.equal(stages.tile(tile, a, slab, outgoing=outgoing), pairs)
    with pytest.raises(ValueError, match="needs a"):
        stages.tile(tile, a, slab.transpose(1, 2), outgoing=outgoing)
    cublas = TriangleMultiplicationStages(w, act, contraction="cublas", fast_variance=True)
    with pytest.raises(ValueError, match="Triton contraction only"):
        cublas.tile(tile, a, slab, outgoing=outgoing)
