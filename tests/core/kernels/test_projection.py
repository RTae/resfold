"""The fixed-tile projection and the pair bias built one band of query rows at a time.

The denoiser's token transformer projects its pair bias from the normalized pair conditioning, on the
fixed-tile Triton kernel (``kernels/projection.py``) by default in every mode. With the whole-run offload,
each block projects only one band of query rows at a time and runs the flash kernel on that band
(``src/models/af3/diffusion.py``). The bands keep the bits of the whole product only on the
fixed-tile kernel, because cuBLAS picks its kernel from the shape.

The CUDA tests compare with ``torch.equal`` at N=208 and N=1024, in float32 with TF32 on and off. The
projection runs bands of 128 and 48 rows, so both lengths have a tail band (208 = 128 + 80,
1024 = 21 * 48 + 16). Store mode's banded cache build projects bands of 128 rows into contiguous tensors and
copies them into the cache's layout. The flash kernel runs bands of 128 and 192 rows, multiples of its 64-row query
block, with tail bands at both lengths (208 = 192 + 16, 1024 = 5 * 192 + 64). It also runs bands of 48
rows with TF32 products only: with IEEE float32 products they changed the last bits on an H100 and an
RTX 4090. The CPU tests check the reference, the argument checks and the shared-memory budget of the
tile. The Triton interpreter (``TRITON_INTERPRET=1``) runs the float32 kernel on the CPU against the
reference.

The BF16 diffusion cache (``--diffusion-cache bf16``, the ``cache_dtype`` of the diffusion head) feeds the
projection a BF16 pair, which the kernel converts to float32 as it loads it, and the flash kernel a BF16 bias. The
CUDA tests run the band tests with both input dtypes, and check that both kernels fit the RTX 4090's shared memory
with BF16 inputs. With IEEE float32 products they also check that a BF16 input gives the bits of its float32 copy,
and that a BF16 output is the float32 output rounded by PyTorch. With TF32 products, which real runs use unless
``--no-tf32`` (``benchmarks/run/official_model.py:455``), the two inputs gave different last bits on an RTX 4090:
the largest difference was 1.7e-6 on outputs up to about 2. That size fits another order of the sum of the 128
products, not another rounding of the inputs. The CPU tests check the same rules on the torch backend, and that
the flash path passes the BF16 bias to the flash kernel with no float32 copy. The test of a BF16 input prints each
of its two comparisons, and a mismatch names the elements that differ and the largest difference.
"""

import contextlib
import importlib.util
import os

import pytest
import torch

from src.kernels.flash_attention import QUERY_BLOCK_ROWS
from src.kernels.projection import TILE, fixed_tile_projection, reference_projection
from src.ops import attention as attention_ops

_TRITON = importlib.util.find_spec("triton") is not None
_DEVICE = "cuda" if torch.cuda.is_available() else ("cpu" if os.environ.get("TRITON_INTERPRET") == "1" else None)
needs_triton = pytest.mark.skipif(not (_TRITON and _DEVICE), reason="needs CUDA, or TRITON_INTERPRET=1 with Triton")
needs_cuda = pytest.mark.skipif(not (_TRITON and torch.cuda.is_available()), reason="needs CUDA and Triton")

RTX_4090_SMEM = 101376  # shared_memory_per_block_optin of the RTX 4090 (.omp/AGENTS.md, "Validation")


@contextlib.contextmanager
def float32_matmul_precision(value):
    saved = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(value)
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(saved)


def _pair(n, channels=128, *, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, n, channels, generator=g).to(device)


def _super_block_weights(channels=128, blocks=4, heads=16, *, device, seed=1):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(channels, blocks, heads, generator=g) * channels ** -0.5).to(device)


def _bit_difference(got, want):
    """None when ``torch.equal(got, want)``, else the lines that name how the two tensors differ.

    The differences are float64, which holds every float32 and BF16 value and their differences exactly. The largest
    differences skip non-finite values, which the lines count apart, so one NaN of an unwritten output hides nothing.
    The first differing index comes from ``argmax``, as ``nonzero`` of a dense mismatch at N=1024 is large."""
    if torch.equal(got, want):
        return None
    lines = [f"{name}: {t.dtype}, shape {tuple(t.shape)}, strides {t.stride()}"
             for name, t in (("got", got), ("want", want))]
    if got.shape != want.shape:
        return [*lines, "the shapes differ"]
    a, b = got.double(), want.double()
    differ = (a != b).reshape(-1)
    count = int(differ.sum())
    lines.append(f"{count} of {differ.numel()} elements differ; non-finite elements: "
                 f"got {int((~a.isfinite()).sum())}, want {int((~b.isfinite()).sum())}")
    finite = a.isfinite() & b.isfinite() & (a != b)
    if bool(finite.any()):
        diff = (a - b).abs()[finite]
        nonzero = b[finite] != 0
        rel = (diff[nonzero] / b[finite][nonzero].abs()).max().item() if bool(nonzero.any()) else float("nan")
        lines.append(f"largest absolute difference {diff.max().item():.6e}, largest relative difference {rel:.6e} "
                     "(finite elements, relative to |want| where want is not 0)")
    if count:
        flat, index = int(differ.to(torch.uint8).argmax()), []
        for size in reversed(got.shape):
            flat, i = divmod(flat, size)
            index.insert(0, i)
        g, w = a[tuple(index)].item(), b[tuple(index)].item()
        lines.append(f"first differing index {tuple(index)}: got {g!r} ({g.hex()}), want {w!r} ({w.hex()})")
    return lines


def _assert_same_bits(n, precision, *pairs):
    """``torch.equal`` for each ``(label, got, want)``. Prints one line for each pair, then raises one AssertionError
    that names N, the precision and the difference of every pair that differs."""
    failures = []
    for label, got, want in pairs:
        lines = _bit_difference(got, want)
        print(f"N={n} {precision}: {label}: " + ("bit-identical" if lines is None else lines[2]))
        if lines is not None:
            failures.append("\n    ".join([f"{label}:", *lines]))
    if failures:
        raise AssertionError("\n  ".join([f"N={n} precision={precision}: the bits differ", *failures]))


def test_the_tile_fits_the_rtx_4090_and_is_one_block_of_heads():
    t = TILE
    operand_bytes = (t["block_m"] * t["block_k"] + t["block_k"] * t["block_n"]) * 4
    assert t["num_stages"] * operand_bytes <= RTX_4090_SMEM
    # One block of the token transformer has 16 heads, so a block's bias is one column block of the tile.
    assert t["block_n"] == 16 and all(v % 16 == 0 for k, v in t.items() if k.startswith("block_"))


@needs_triton
def test_triton_float32_matches_the_reference():
    n = 48
    x = _pair(n, device=_DEVICE)
    w = _super_block_weights(device=_DEVICE).reshape(128, 64)
    got = fixed_tile_projection(x, w, backend="triton")
    with float32_matmul_precision("highest"):
        want = reference_projection(x, w)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)
    # a strided output, the bias layout [heads, rows, N], and a band with two leading axes
    out = torch.empty(64, 16, n, device=_DEVICE)
    fixed_tile_projection(x[8:24], w, out=out.permute(1, 2, 0), backend="triton")
    torch.testing.assert_close(out, want[8:24].permute(2, 0, 1), atol=1e-5, rtol=1e-5)


# ------------------------------------------------------------------ bit identity on a GPU


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize("n", [208, 1024])
def test_a_bf16_input_gives_the_bits_of_its_float32_copy_with_ieee_products(n):
    """With IEEE float32 products, the kernel converts a BF16 load to float32 with the same tile, and a BF16 input
    gives the bits of its float32 copy. A BF16 output is the float32 output rounded to the nearest even BF16 value,
    as PyTorch rounds it. With TF32 products the last bits can differ (the module docstring)."""
    x = _pair(n, device="cuda").to(torch.bfloat16)
    w = _super_block_weights(device="cuda").reshape(128, 64)
    with float32_matmul_precision("highest"):
        want = attention_ops.project_pair_bias(x.float(), w, backend="triton")
        into_float32 = torch.empty(n, n, 64, device="cuda")
        attention_ops.project_pair_bias(x, w, backend="triton", out=into_float32)
        got = attention_ops.project_pair_bias(x, w, backend="triton")
    _assert_same_bits(n, "highest", ("float32 output of the BF16 input", into_float32.permute(2, 0, 1), want),
                      ("BF16 output of the BF16 input", got, want.to(torch.bfloat16)))
    assert got.dtype == torch.bfloat16, got.dtype


@pytest.mark.cuda
@needs_cuda
def test_bf16_inputs_fit_the_rtx_4090_shared_memory(monkeypatch):
    from src.kernels import _flash_triton, _projection_triton

    shared = []

    def recording(kernel, grid, device, *args, **kwargs):
        shared.append((kernel.fn.__name__, kernel[grid](*args, **kwargs).metadata.shared))

    monkeypatch.setattr(_projection_triton, "launch_kernel", recording)
    monkeypatch.setattr(_flash_triton, "launch_kernel", recording)
    n = 208
    x = _pair(n, device="cuda").to(torch.bfloat16)
    w = _super_block_weights(device="cuda")[:, 1]
    g = torch.Generator().manual_seed(4)
    q, k, v = (torch.randn(1, n, 16, 48, generator=g).cuda() for _ in range(3))
    for precision in ("highest", "high"):
        with float32_matmul_precision(precision):
            bias = attention_ops.project_pair_bias(x, w, backend="triton")
            attention_ops.flash_self_attention(q, k, v, torch.ones(n, device="cuda"), bias, "triton",
                                               mask_mode="additive")
    assert {name for name, _ in shared} == {"_projection_kernel", "_flash_fwd"}, shared
    assert all(size <= RTX_4090_SMEM for _, size in shared), shared


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("n", "precision", "dtype"), [
    pytest.param(208, "highest", torch.float32, id="208-highest-dtype0"),
    pytest.param(1024, "high", torch.bfloat16, id="1024-high-dtype1"),
])
def test_every_band_and_block_keeps_the_bits_of_the_whole_super_block(n, precision, dtype):
    """A block's bias for one band of query rows equals those rows of the super-block's whole product."""
    x = _pair(n, device="cuda").to(dtype)
    w = _super_block_weights(device="cuda")
    with float32_matmul_precision(precision):
        whole = torch.empty(n, n, 4, 16, device="cuda", dtype=dtype)
        attention_ops.project_pair_bias(x, w.reshape(128, 64), backend="triton", out=whole.view(n, n, 64))
        for band_rows in (128, 48):
            for block in range(4):
                for r0 in range(0, n, band_rows):
                    rows = slice(r0, min(r0 + band_rows, n))
                    band = attention_ops.project_pair_bias(x[rows], w[:, block], backend="triton")
                    assert band.shape == (16, rows.stop - r0, n)
                    assert torch.equal(band, whole[rows, :, block].permute(2, 0, 1)), (band_rows, block, r0)
        # The same block's bias for all rows at once, as the fixed-tile path without query bands copies it.
        assert torch.equal(attention_ops.project_pair_bias(x, w[:, 2], backend="triton"),
                           whole[:, :, 2].permute(2, 0, 1))
        cublas = reference_projection(x.float(), w.reshape(128, 64)).view(n, n, 4, 16)
    diff = (whole.float() - cublas).abs().max().item()
    print(f"N={n} {precision} {dtype}: fixed tile against cuBLAS, max abs difference {diff:.3e}")
    if dtype == torch.bfloat16:  # the BF16 store rounds each output to 8 significant bits
        torch.testing.assert_close(whole.float(), cublas, atol=2e-2, rtol=1e-2)
    else:
        torch.testing.assert_close(whole, cublas, atol=1e-2 if precision == "high" else 1e-5, rtol=1e-3)


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("n", "precision", "dtype"), [
    pytest.param(208, "high", torch.bfloat16, id="208-high-dtype1"),
    pytest.param(1024, "highest", torch.float32, id="1024-highest-dtype0"),
])
def test_bands_copied_into_the_cache_keep_the_bits_of_the_whole_super_block(n, precision, dtype):
    """Store mode's banded cache build: each band of 128 rows projects into a contiguous ``[rows, N, 64]`` tensor,
    the layout of the whole product, and a copy puts it into the cache's ``[blocks, heads, N, N]`` layout."""
    x = _pair(n, device="cuda").to(dtype)
    w = _super_block_weights(device="cuda").reshape(128, 64)
    with float32_matmul_precision(precision):
        whole = torch.empty(n, n, 4, 16, device="cuda", dtype=dtype)
        attention_ops.project_pair_bias(x, w, backend="triton", out=whole.view(n, n, 64))
        want = whole.permute(2, 3, 0, 1).contiguous()  # the super-block as the cache holds it
        cache = torch.empty_like(want)
        for r0 in range(0, n, 128):
            rows = slice(r0, min(r0 + 128, n))
            band = torch.empty(rows.stop - r0, n, 4, 16, device="cuda", dtype=dtype)
            attention_ops.project_pair_bias(x[rows].clone(), w, backend="triton", out=band.view(-1, n, 64))
            cache[:, :, rows] = band.permute(2, 3, 0, 1)
    assert torch.equal(cache, want)


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("n", "batch", "precision", "bias_dtype"), [
    pytest.param(208, 1, "highest", torch.float32, id="208-1-highest-bias_dtype0"),
    pytest.param(1024, 2, "high", torch.bfloat16, id="1024-2-high-bias_dtype1"),
])
def test_query_bands_of_the_flash_self_attention_keep_the_bits(n, batch, precision, bias_dtype):
    """Flash attention in bands of query rows, each band with its own bias rows, against one whole call.

    Bands of a multiple of the kernel's 64-row query block keep the bits in both precisions. Bands of 48
    rows kept them with TF32 products only. With IEEE float32 products they changed the last bits on an
    H100 and an RTX 4090 (2026-09-29), so ``sample_diffusion`` refuses them.
    """
    assert QUERY_BLOCK_ROWS == 64 and all(b % QUERY_BLOCK_ROWS == 0 for b in (128, 192))
    bands = (128, 192) if precision == "highest" else (128, 192, 48)
    g = torch.Generator().manual_seed(4)
    heads, dim = 16, 48
    q, k, v = (torch.randn(batch, n, heads, dim, generator=g).cuda() for _ in range(3))
    mask = torch.ones(n, device="cuda")
    mask[-5:] = 0
    x = _pair(n, device="cuda", seed=5).to(bias_dtype)  # a BF16 pair gives a BF16 bias
    w = _super_block_weights(device="cuda", seed=6)[:, 1]
    with float32_matmul_precision(precision):
        bias = attention_ops.project_pair_bias(x, w, backend="triton")
        whole = attention_ops.flash_self_attention(q, k, v, mask, bias, "triton", mask_mode="additive")
        for band_rows in bands:
            calls = []

            def bias_rows(rows):
                calls.append(rows)
                return attention_ops.project_pair_bias(x[rows], w, backend="triton")

            banded = attention_ops.flash_self_attention(q, k, v, mask, None, "triton", mask_mode="additive",
                                                        bias_rows=bias_rows, query_band_rows=band_rows)
            assert [r.start for r in calls] == list(range(0, n, band_rows)) and calls[-1].stop == n
            assert torch.equal(banded, whole), band_rows


