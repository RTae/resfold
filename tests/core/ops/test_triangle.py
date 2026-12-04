"""The shared triangle operations: the conventions of AF3 and OpenFold3, and a refusal of any other.

The refusals run before any tensor is read, so their inputs are placeholders. OpenFold3's triangle attention is
checked against a transcription of its module and of the block that calls it.
"""

import math

import pytest
import torch

import src.kernels.flash_attention as flash_kernel
from src.kernels.constants import (
    ADDITIVE_MASK_VALUE,
    FLASH_NUM_STAGES,
    FLASH_NUM_WARPS,
    QUERY_BLOCK_ROWS,
    TRIANGLE_ATTENTION_BATCH_GROUP,
    TRIANGLE_ATTENTION_TILE,
    TRIANGLE_ATTENTION_TILES,
)
from src.ops import attention as attention_ops
from src.ops import triangle as triangle_ops
from src.ops.weights import PairBiasAttentionWeights, TriangleAttentionWeights
from src.runtime import pair_stream as stream_ops


@pytest.mark.parametrize("key_mask_swapped, bias_from_untransposed, mask_mode", [(None, True, "where"), (True, True, "max_additive")])
def test_triangle_attention_refuses_unknown_conventions(key_mask_swapped, bias_from_untransposed, mask_mode):
    # A value that is not a bool is refused too: only the exact conventions of AF3, OpenFold3 and Boltz-2 pass.
    with pytest.raises(NotImplementedError):
        triangle_ops.triangle_attention(torch.zeros(4, 4, 8), torch.ones(4, 4), None, transpose=False, band_rows=4,
                                        backend="torch", fast_variance=True, key_mask_swapped=key_mask_swapped,
                                        bias_from_untransposed=bias_from_untransposed, mask_mode=mask_mode)


@pytest.mark.parametrize("fast_variance", [None])
def test_triangle_multiplication_takes_only_a_bool_fast_variance(fast_variance):
    # Both variances are implemented: AF3's fast one and OpenFold3's two-pass one. Only a bool names one.
    with pytest.raises(TypeError, match="fast_variance must be True or False"):
        triangle_ops.triangle_multiplication(torch.zeros(4, 4, 8), torch.ones(4, 4), None, outgoing=True,
                                             band_rows=None, contraction="triton", backend="torch",
                                             fast_variance=fast_variance)
    with pytest.raises(TypeError, match="fast_variance must be True or False"):
        stream_ops.triangle_multiplication(None, torch.ones(4, 4), None, outgoing=True, band_rows=None,
                                           contraction="triton", backend="torch", fast_variance=fast_variance)


# ------------------------------------------------------------------ OpenFold3's triangle attention

_C, _HEADS, _DIM = 16, 2, 4


def _attention_weights(seed):
    g = torch.Generator().manual_seed(seed)

    def matrix(rows, cols):
        return torch.randn(rows, cols, generator=g) * 0.3

    hd = _HEADS * _DIM
    return TriangleAttentionWeights(1.0 + 0.1 * torch.randn(_C, generator=g), 0.1 * torch.randn(_C, generator=g),
                                    matrix(_C, _HEADS), q=matrix(_C, hd), k=matrix(_C, hd), v=matrix(_C, hd),
                                    gate=matrix(_C, hd), output=matrix(hd, _C), num_heads=_HEADS)


def _asymmetric_case(n=11, pad=2, seed=0):
    """A pair grid and a pair mask that is not symmetric: random zeros between real tokens, and ``pad`` padded
    tokens whose rows and columns are masked. The diagonal of the real tokens stays unmasked."""
    g = torch.Generator().manual_seed(seed)
    act = torch.randn(n, n, _C, generator=g) + 0.5
    mask = (torch.rand(n, n, generator=g) > 0.3).float()
    mask.fill_diagonal_(1.0)
    mask[n - pad:], mask[:, n - pad:] = 0.0, 0.0
    assert not torch.equal(mask, mask.t())
    return act, mask, n - pad


def _openfold3_triangle_attention(z, pair_mask, w, *, starting, transpose_bias=True):
    """``z + TriangleAttention(z)`` of OpenFold3 v0.5.0 in float64.

    The block transposes the grid and the mask for the ending node and sets ``transpose_bias``
    (``base_blocks.py:369-409``). The module then normalizes with the two-pass LayerNorm, masks key ``j`` of
    row ``i`` by its mask's ``[i, j]`` with ``1e9 * (mask - 1)``, adds the bias, and gates
    (``triangular_attention.py:149-180``, ``primitives/attention.py``).

    ``transpose_bias=False`` is Boltz-2 v2.2.1's module: the same steps, with the ending node's bias projected
    from the transposed grid and not transposed back (``triangular_attention/attention.py:140-152``)."""
    x, mask = (z, pair_mask) if starting else (z.transpose(0, 1), pair_mask.t())
    x = torch.nn.functional.layer_norm(x.double(), (_C,), w.norm_scale.double(), w.norm_offset.double(), eps=1e-5)
    rows, cols = x.shape[:2]
    mask_bias = (ADDITIVE_MASK_VALUE * (mask.double() - 1))[:, None, None, :]  # [I, 1, 1, J]
    linear_z = x @ w.pair_bias.double()  # [I, J, H]
    from_transposed = starting or not transpose_bias
    triangle_bias = linear_z.permute(2, 0, 1) if from_transposed else linear_z.permute(2, 1, 0)  # [H, I, J]

    def heads(t):
        return (x @ t.double()).view(rows, cols, _HEADS, _DIM)

    q, k, v = heads(w.q), heads(w.k), heads(w.v)
    logits = torch.einsum("iqhd,ikhd->ihqk", q / math.sqrt(_DIM), k) + mask_bias + triangle_bias[None]
    o = torch.einsum("ihqk,ikhd->iqhd", torch.softmax(logits, dim=-1), v).reshape(rows, cols, -1)
    out = (o * torch.sigmoid(x @ w.gate.double())) @ w.output.double()
    return z.double() + (out if starting else out.transpose(0, 1))


def _ours(act, mask, w, *, starting, band_rows, key_mask_swapped=False, mask_mode="additive",
          bias_from_untransposed=True):
    out = act.clone()
    triangle_ops.triangle_attention(out, mask, w, transpose=not starting, band_rows=band_rows, backend="torch",
                                    fast_variance=False, key_mask_swapped=key_mask_swapped,
                                    bias_from_untransposed=bias_from_untransposed, mask_mode=mask_mode)
    return out


# ------------------------------------------------------------------ S-B1: Boltz-2's ending-node bias


@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize("band_rows", [4])
def test_s_b1_boltz2_triangle_attention_matches_its_transcription(starting, band_rows):
    # Boltz-2 takes the ending node's bias from the transposed grid (bias_from_untransposed=False). Bands of 4
    # leave a tail band of 3. Only the pairs of real tokens are compared, as for OpenFold3.
    act, mask, real = _asymmetric_case(seed=11)
    w = _attention_weights(12)
    got = _ours(act, mask, w, starting=starting, band_rows=band_rows, bias_from_untransposed=False)
    want = _openfold3_triangle_attention(act, mask, w, starting=starting, transpose_bias=False)
    torch.testing.assert_close(got[:real, :real].double(), want[:real, :real], atol=1e-5, rtol=1e-5)


# ------------------------------------------------------------------ the switch of the launch order and the key mask


@pytest.mark.parametrize(("starting", "key_mask_swapped", "mask_mode"), [
    pytest.param(True, True, "where", id="AF3's mask"),
    pytest.param(False, False, "additive", id="the ending node's column copy"),
])
def test_the_default_reaches_the_flash_step_with_the_group_and_a_row_major_key_mask(monkeypatch, key_mask_swapped,
                                                                                    mask_mode, starting):
    seen = []
    flash = triangle_ops.flash_attention

    def recording(*args, key_mask, batch_group, **kwargs):
        seen.append((batch_group, key_mask.dtype, key_mask.stride(), key_mask.clone()))
        return flash(*args, key_mask=key_mask, batch_group=batch_group, **kwargs)

    monkeypatch.setattr(triangle_ops, "flash_attention", recording)
    act, mask, _ = _asymmetric_case(seed=21)
    w = _attention_weights(22)
    n = act.shape[0]
    options = dict(starting=starting, band_rows=4, key_mask_swapped=key_mask_swapped, mask_mode=mask_mode)
    _ours(act, mask, w, **options)   # the default: no keyword, and the switch as the module sets it
    monkeypatch.setattr(triangle_ops, "attention_batch_group", None)
    _ours(act, mask, w, **options)   # the control reaches neither the group nor the row-major mask
    grouped, today = seen[:3], seen[3:]
    assert len(today) == 3   # bands of 4, 4 and a tail of 3
    # today's mask: a bool view; it is column-major exactly where AF3 swaps it or OpenFold3's ending node reads it
    column_major = key_mask_swapped or not starting
    assert all(g is None and dtype == torch.bool and stride == ((1, n) if column_major else (n, 1))
               for g, dtype, stride, _ in today)
    assert all(g == TRIANGLE_ATTENTION_BATCH_GROUP and dtype == torch.uint8 and stride == (n, 1)
               for g, dtype, stride, _ in grouped)
    for (*_, old), (*_, new) in zip(today, grouped):
        assert torch.equal(new.bool(), old)


@pytest.mark.parametrize(("band_rows", "starting", "key_mask_swapped", "mask_mode"), [
    pytest.param(4, True, True, "where", id="4-True-True-where"),
    pytest.param(4, False, False, "additive", id="4-False-False-additive"),
])
def test_the_switch_keeps_the_bits_on_the_torch_backend(monkeypatch, key_mask_swapped, mask_mode, starting, band_rows):
    act, mask, _ = _asymmetric_case(seed=23)   # masked keys between real tokens and 2 padded tokens
    w = _attention_weights(24)
    grids = []
    for group in (TRIANGLE_ATTENTION_BATCH_GROUP, None):
        monkeypatch.setattr(triangle_ops, "attention_batch_group", group)
        grids.append(_ours(act, mask, w, starting=starting, band_rows=band_rows, key_mask_swapped=key_mask_swapped,
                           mask_mode=mask_mode))
    assert torch.equal(*grids)


# ------------------------------------------------------------------ the switch of the flash tile

TILE = "64x64s3w4"   # gate 33's tile, which runs today's kernel with 3 stages
ROWS_TILE = "128x64s2w8r2"   # gate 39's modelled variant, which runs the rows kernel
TILE_KEYWORDS = ("block_q", "num_stages", "num_warps", "rows")   # the flash step's keywords that a tile may set


def test_the_default_tile_passes_the_flash_step_no_tile_and_another_tile_passes_its_own(monkeypatch):
    seen = []
    flash = triangle_ops.flash_attention

    def recording(*args, **kwargs):
        seen.append({key: kwargs[key] for key in TILE_KEYWORDS if key in kwargs})
        return flash(*args, **kwargs)

    monkeypatch.setattr(triangle_ops, "flash_attention", recording)
    act, mask, _ = _asymmetric_case(seed=25)
    w = _attention_weights(26)
    for tile in TRIANGLE_ATTENTION_TILES:
        monkeypatch.setattr(triangle_ops, "attention_tile", tile)
        _ours(act.to(torch.bfloat16), mask, w, starting=False, band_rows=4)
    # bands of 4, 4 and a tail of 3: the default's call keeps today's keywords, so the kernel takes its own tile
    assert list(TRIANGLE_ATTENTION_TILES)[0] == TRIANGLE_ATTENTION_TILE and len(TRIANGLE_ATTENTION_TILES) > 2
    assert seen == [{}] * 3 + [TRIANGLE_ATTENTION_TILES[tile] for tile in list(TRIANGLE_ATTENTION_TILES)[1:]
                               for _ in range(3)]


def _on_torch(real):
    """``real`` on the PyTorch backend, whatever backend the caller names."""
    def call(*args, backend, **kwargs):
        return real(*args, backend="torch", **kwargs)

    return call


class _Launches:
    """A stand-in for the Triton launcher of the flash kernel: it keeps the tile of each launch, its query block, stages,
    warps and rows, and the dtype of its inputs, and writes nothing."""

    def __init__(self):
        self.tiles, self.dtypes = [], []

    def launch(self, q, k, v, bias, key_mask, scale, additive, mask_value, block_q, block_k, out=None, *, num_warps,
               num_stages, rows=None, **kwargs):
        self.tiles.append((block_q, num_stages, num_warps, rows))
        self.dtypes.append(q.dtype)
        return out


def _on_triton_flash(monkeypatch, launches):
    """The flash calls launch on the Triton backend with the stand-in ``launches``, and every other kernel of the
    operations runs on the PyTorch backend, so a test runs on the CPU."""
    monkeypatch.setattr(flash_kernel, "triton_launcher", lambda name, q: launches)
    for module in (triangle_ops, attention_ops):
        for name in ("layer_norm_linear", "gated_projection"):
            monkeypatch.setattr(module, name, _on_torch(getattr(module, name)))


@pytest.mark.parametrize("tile", [TRIANGLE_ATTENTION_TILE, TILE, ROWS_TILE])
def test_the_tile_reaches_the_launch_of_triangle_attention_only(monkeypatch, tile):
    """The flash calls launch on the Triton backend with a stand-in launcher, and every other kernel of the operations
    runs on the PyTorch backend, so the test runs on the CPU. The single attention and the diffusion attention keep the
    default tile, whatever the switch holds."""
    launches = _Launches()
    _on_triton_flash(monkeypatch, launches)
    monkeypatch.setattr(triangle_ops, "attention_tile", tile)
    act, mask, _ = _asymmetric_case(seed=27)
    triangle_ops.triangle_attention(act.to(torch.bfloat16), mask, _attention_weights(28), transpose=True, band_rows=4,
                                    backend="triton", fast_variance=True, key_mask_swapped=True,
                                    bias_from_untransposed=True, mask_mode="where")
    triangle, launches.tiles = launches.tiles, []
    g = torch.Generator().manual_seed(29)
    n, hd = act.shape[0], _HEADS * _DIM
    def random(*shape):
        return torch.randn(*shape, generator=g)

    single, logits = random(n, _C), random(_HEADS, n, n)
    w = PairBiasAttentionWeights(torch.ones(_C), torch.zeros(_C), random(_C, hd), torch.zeros(hd), random(_C, hd),
                                 random(_C, hd), random(_C, hd), random(hd, _C), num_heads=_HEADS)
    attention_ops.pair_bias_attention(single, torch.ones(n), logits, w, backend="triton", fast_variance=True,
                                      mask_mode="additive")
    qkv = [random(n, _HEADS, _DIM) for _ in range(3)]
    attention_ops.flash_self_attention(*qkv, torch.ones(n), logits, "triton", mask_mode="additive")
    others = launches.tiles
    default = (QUERY_BLOCK_ROWS, FLASH_NUM_STAGES, FLASH_NUM_WARPS, None)
    keywords = {"block_q": QUERY_BLOCK_ROWS, "rows": None, **TRIANGLE_ATTENTION_TILES[tile]}
    chosen = tuple(keywords[key] for key in ("block_q", "num_stages", "num_warps", "rows"))
    assert (tile == TRIANGLE_ATTENTION_TILE) == (chosen == default)   # the other tile is no empty check
    assert triangle == [chosen] * 3 and others == [default] * 2


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_a_float32_operation_refuses_every_other_tile_before_any_launch(monkeypatch, dtype):
    """On float32 the operation refuses every other tile before the flash step, with no fallback to today's tile. So no
    launch, and no refusal of the rows kernel's launch, comes of it. The same tiles on BF16 launch."""
    launches = _Launches()
    _on_triton_flash(monkeypatch, launches)
    act, mask, _ = _asymmetric_case(seed=32)
    w = _attention_weights(33)
    others = [tile for tile in TRIANGLE_ATTENTION_TILES if tile != TRIANGLE_ATTENTION_TILE]
    assert ROWS_TILE in others and TILE in others
    for tile in others:
        monkeypatch.setattr(triangle_ops, "attention_tile", tile)
        if dtype == torch.float32:
            with pytest.raises(NotImplementedError, match="flash tile"):
                triangle_ops.triangle_attention(act.to(dtype), mask, w, transpose=False, band_rows=4, backend="triton",
                                                fast_variance=True, key_mask_swapped=True,
                                                bias_from_untransposed=True, mask_mode="where")
        else:
            triangle_ops.triangle_attention(act.to(dtype), mask, w, transpose=False, band_rows=4, backend="triton",
                                            fast_variance=True, key_mask_swapped=True, bias_from_untransposed=True,
                                            mask_mode="where")
    # 11 rows in bands of 4: three launches for each tile on BF16, none on float32
    assert launches.dtypes == ([] if dtype == torch.float32 else [torch.bfloat16] * 3 * len(others))


@pytest.mark.parametrize("tile, dtype", [
    pytest.param("64x64s9w4", torch.bfloat16, id="unknown"),
    pytest.param(None, torch.bfloat16, id="none"),
    pytest.param(TILE, torch.float32, id="float32"),
])
def test_an_unknown_tile_and_another_tile_on_float32_are_refused(monkeypatch, tile, dtype):
    monkeypatch.setattr(triangle_ops, "attention_tile", tile)
    act, mask, _ = _asymmetric_case(seed=30)
    with pytest.raises(NotImplementedError, match="tile"):
        _ours(act.to(dtype), mask, _attention_weights(31), starting=True, band_rows=4)


# ------------------------------------------------------------------ opt-in SM90 CuTe FP16 switch


def _weights_dim32(seed):
    g = torch.Generator().manual_seed(seed)
    c, heads, dim = 32, 2, 32
    hd = heads * dim

    def m(r, k):
        return torch.randn(r, k, generator=g) * 0.2

    return TriangleAttentionWeights(
        1.0 + 0.1 * torch.randn(c, generator=g), 0.1 * torch.randn(c, generator=g),
        m(c, heads), q=m(c, hd), k=m(c, hd), v=m(c, hd), gate=m(c, hd), output=m(hd, c), num_heads=heads,
    )


def test_cute_fp16_switch_validation_and_template_head_passthrough(monkeypatch):
    from src.kernels import triattn_cute

    # Unknown preset fails clearly.
    monkeypatch.setattr(triangle_ops, "attention_cute_fp16", "nonexistent-preset")
    act, mask, _ = _asymmetric_case(seed=40)
    with pytest.raises(ValueError, match="attention_cute_fp16"):
        _ours(act.bfloat16(), mask, _attention_weights(41), starting=True, band_rows=4)

    # dim != 32 (e.g. AF3 template pair stack with dim=16) stays on flash_attention cleanly.
    monkeypatch.setattr(triangle_ops, "attention_cute_fp16", triattn_cute.CHAMPION_PRESET)
    out_cute = _ours(act.bfloat16(), mask, _attention_weights(41), starting=True, band_rows=4)
    monkeypatch.setattr(triangle_ops, "attention_cute_fp16", None)
    out_ref = _ours(act.bfloat16(), mask, _attention_weights(41), starting=True, band_rows=4)
    assert torch.equal(out_cute, out_ref)

    # dim == 32 refuses unsupported backend, float32, or non-AF3 mask_mode cleanly.
    monkeypatch.setattr(triangle_ops, "attention_cute_fp16", triattn_cute.CHAMPION_PRESET)
    w32 = _weights_dim32(42)
    act32 = torch.randn(8, 8, 32, dtype=torch.bfloat16)
    mask32 = torch.ones(8, 8)
    with pytest.raises(NotImplementedError, match="requires backend"):
        triangle_ops.triangle_attention(act32, mask32, w32, transpose=False, band_rows=4, backend="torch",
                                        fast_variance=True, key_mask_swapped=True, bias_from_untransposed=True,
                                        mask_mode="where")
    with pytest.raises(NotImplementedError, match="bfloat16 or float16"):
        triangle_ops.triangle_attention(act32.float(), mask32, w32, transpose=False, band_rows=4, backend="triton",
                                        fast_variance=True, key_mask_swapped=True, bias_from_untransposed=True,
                                        mask_mode="where")
    with pytest.raises(NotImplementedError, match="AF3 conventions"):
        triangle_ops.triangle_attention(act32, mask32, w32, transpose=False, band_rows=4, backend="triton",
                                        fast_variance=True, key_mask_swapped=True, bias_from_untransposed=True,
                                        mask_mode="additive")
    with pytest.raises(NotImplementedError, match="AF3 conventions"):
        triangle_ops.triangle_attention(act32, mask32, w32, transpose=True, band_rows=4, backend="triton",
                                        fast_variance=True, key_mask_swapped=False, bias_from_untransposed=True,
                                        mask_mode="where")


def test_cute_fp16_switch_dispatches_once_per_call_and_checks_status(monkeypatch):
    from src.kernels import triattn_cute

    staged_calls, band_calls = [], []

    def fake_stage(bias, scale, key_mask, *, backend):
        staged_calls.append((tuple(bias.shape), backend))
        return {"staged": bias, "bias_mode": "fp16", "key_chunk": 32}

    def fake_band(q, k, v, staged, bits, out, *, scale, **kwargs):
        band_calls.append((tuple(q.shape), q.dtype, out.dtype, kwargs["key_chunk"], kwargs["split_q"], kwargs["late_b_tw"]))
        out.zero_()
        return {"status": torch.zeros(1, dtype=torch.int32)}

    monkeypatch.setattr(triangle_ops, "attention_cute_fp16", triattn_cute.CHAMPION_PRESET)
    monkeypatch.setattr(triattn_cute, "stage_call_fp16", fake_stage)
    monkeypatch.setattr(triattn_cute, "band_attention_fp16", fake_band)
    for name in ("layer_norm_linear", "gated_projection"):
        monkeypatch.setattr(triangle_ops, name, _on_torch(getattr(triangle_ops, name)))

    act = torch.randn(11, 11, 32, dtype=torch.bfloat16)
    mask = torch.ones(11, 11)
    triangle_ops.triangle_attention(act, mask, _weights_dim32(43), transpose=True, band_rows=4, backend="triton",
                                    fast_variance=True, key_mask_swapped=True, bias_from_untransposed=True,
                                    mask_mode="where")
    assert staged_calls == [((2, 11, 11), "triton")]
    assert band_calls == [
        ((4, 2, 11, 32), torch.float16, torch.float16, 64, True, True),
        ((4, 2, 11, 32), torch.float16, torch.float16, 64, True, True),
        ((3, 2, 11, 32), torch.float16, torch.float16, 64, True, True),
    ]

    # Non-zero status fails clearly in finish().
    def failing_band(q, k, v, staged, bits, out, *, scale, **kwargs):
        out.zero_()
        return {"status": torch.ones(1, dtype=torch.int32)}

    monkeypatch.setattr(triattn_cute, "band_attention_fp16", failing_band)
    with pytest.raises(RuntimeError, match="band wait failure"):
        triangle_ops.triangle_attention(act, mask, _weights_dim32(43), transpose=False, band_rows=4, backend="triton",
                                        fast_variance=True, key_mask_swapped=True, bias_from_untransposed=True,
                                        mask_mode="where")
