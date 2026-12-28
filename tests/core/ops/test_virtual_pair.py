"""Unit tests for Layer 2 Pure-CS virtual pair operators (``src/ops/virtual_pair.py``)."""

from __future__ import annotations

import pytest
import torch

from src.kernels.triangle_multiplication import (
    TriangleMultiplicationWeights,
    reference_triangle_multiplication,
)
from src.ops import attention as attention_ops
from src.ops import msa as msa_ops
from src.ops import triangle as triangle_ops
from src.ops.virtual_pair import (
    exact_per_copy_opm,
    lse_single_attention,
    ring_window_start_index,
    ring_window_trimul,
    row0_triattn,
    spatial_msa_attention,
)
from src.ops.weights import (
    MSAAttentionWeights,
    OuterProductMeanWeights,
    PairBiasAttentionWeights,
    PairLogitsWeights,
    TriangleAttentionWeights,
)


def _ban_torch_fft(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hard-ban every ``torch.fft.*`` entry point to prove pure-spatial execution."""
    def _forbidden(*_args, **_kwargs):
        raise AssertionError("torch.fft is strictly forbidden in Pure-CS VirtualFold operators")

    for name in ("fft", "ifft", "rfft", "irfft", "fftn", "ifftn", "rfftn", "irfftn", "hfft", "ihfft"):
        if hasattr(torch.fft, name):
            monkeypatch.setattr(torch.fft, name, _forbidden)


def _rel_rmse(got: torch.Tensor, ref: torch.Tensor) -> float:
    diff = got.float() - ref.float()
    return float(torch.linalg.vector_norm(diff).item()) / max(1e-12, float(torch.linalg.vector_norm(ref.float()).item()))


def _expand_cyclic(z_table: torch.Tensor) -> torch.Tensor:
    m, unit_len, _, c = z_table.shape
    idx = (torch.arange(m)[None, :] - torch.arange(m)[:, None]) % m
    return z_table[idx].permute(0, 2, 1, 3, 4).reshape(m * unit_len, m * unit_len, c).contiguous()


def _project_cyclic(dense: torch.Tensor, m: int, unit_len: int) -> torch.Tensor:
    c = dense.shape[-1]
    blocks = dense.view(m, unit_len, m, unit_len, c)
    out = torch.zeros((m, unit_len, unit_len, c), dtype=torch.float32)
    for h in range(m):
        for u in range(m):
            out[h].add_(blocks[u, :, (u + h) % m, :, :].float())
        out[h].div_(float(m))
    return out.to(dtype=dense.dtype)


def _make_trimul_weights(c: int, seed: int) -> TriangleMultiplicationWeights:
    g = torch.Generator().manual_seed(seed)
    r = lambda *s, sc=0.25: torch.randn(*s, generator=g, dtype=torch.float32) * sc  # noqa: E731
    return TriangleMultiplicationWeights(
        ln_scale=1.0 + r(c, sc=0.1),
        ln_offset=r(c, sc=0.1),
        w_projection=r(c, 2 * c),
        w_gate=r(c, 2 * c),
        center_scale=1.0 + r(c, sc=0.1),
        center_offset=r(c, sc=0.1),
        w_output=r(c, c),
        w_gating=r(c, c),
    )


def _make_triattn_weights(c: int, heads: int, dim: int, seed: int) -> TriangleAttentionWeights:
    g = torch.Generator().manual_seed(seed)
    r = lambda *s, sc=0.25: torch.randn(*s, generator=g, dtype=torch.float32) * sc  # noqa: E731
    hd = heads * dim
    return TriangleAttentionWeights(
        norm_scale=1.0 + r(c, sc=0.1),
        norm_offset=r(c, sc=0.1),
        pair_bias=r(c, heads),
        q=r(c, hd),
        k=r(c, hd),
        v=r(c, hd),
        gate=r(c, hd),
        output=r(hd, c),
        num_heads=heads,
    )


def _make_msa_attn_weights(cm: int, cz: int, heads: int, c_head: int, seed: int) -> MSAAttentionWeights:
    g = torch.Generator().manual_seed(seed)
    r = lambda *s, sc=0.25: torch.randn(*s, generator=g, dtype=torch.float32) * sc  # noqa: E731
    return MSAAttentionWeights(
        norm_scale=1.0 + r(cm, sc=0.1),
        norm_offset=r(cm, sc=0.1),
        pair_logits=PairLogitsWeights(
            norm_scale=1.0 + r(cz, sc=0.1),
            norm_offset=r(cz, sc=0.1),
            projection=r(cz, heads),
        ),
        v=r(cm, heads, c_head),
        gate=r(cm, heads * c_head),
        output=r(heads * c_head, cm),
    )


def _make_opm_weights(cm: int, cz: int, c_opm: int, seed: int) -> OuterProductMeanWeights:
    g = torch.Generator().manual_seed(seed)
    r = lambda *s, sc=0.25: torch.randn(*s, generator=g, dtype=torch.float32) * sc  # noqa: E731
    return OuterProductMeanWeights(
        norm_scale=1.0 + r(cm, sc=0.1),
        norm_offset=r(cm, sc=0.1),
        left=r(cm, c_opm),
        right=r(cm, c_opm),
        output=r(c_opm, c_opm, cz),
        output_bias=r(cz, sc=0.1),
    )


def _make_single_weights(cz: int, cs: int, heads: int, dim: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s, sc=0.25: torch.randn(*s, generator=g, dtype=torch.float32) * sc  # noqa: E731
    hd = heads * dim
    w_logits = PairLogitsWeights(norm_scale=1.0 + r(cz, sc=0.1), norm_offset=r(cz, sc=0.1), projection=r(cz, heads))
    w_attn = PairBiasAttentionWeights(
        norm_scale=1.0 + r(cs, sc=0.1),
        norm_offset=r(cs, sc=0.1),
        q=r(cs, hd),
        q_bias=r(hd, sc=0.1),
        k=r(cs, hd),
        v=r(cs, hd),
        gate=r(cs, hd),
        output=r(hd, cs),
        num_heads=heads,
    )
    return w_logits, w_attn


@pytest.mark.parametrize("m", [1, 2, 3, 4])
@pytest.mark.parametrize("outgoing", [True, False])
@pytest.mark.parametrize("fast_variance", [True, False])
def test_ring_window_trimul_fp32_and_bf16_parity_no_fft(
    monkeypatch: pytest.MonkeyPatch,
    m: int,
    outgoing: bool,
    fast_variance: bool,
):
    _ban_torch_fft(monkeypatch)
    unit_len, c = 7, 12
    g = torch.Generator().manual_seed(200 + 17 * m + int(outgoing) + 2 * int(fast_variance))
    z_table = torch.randn((m, unit_len, unit_len, c), generator=g, dtype=torch.float32) * 0.4
    w = _make_trimul_weights(c, seed=50 + m)

    dense_in = _expand_cyclic(z_table)
    mask = torch.ones((m * unit_len, m * unit_len), dtype=torch.float32)
    ref_dense = dense_in + reference_triangle_multiplication(
        dense_in, mask, w, outgoing=outgoing, fast_variance=fast_variance,
    )
    ref_table = _project_cyclic(ref_dense, m, unit_len)

    # FP32 with non-divisible channel_chunk=5 (tests tail chunk).
    got_fp32 = z_table.clone()
    ring_window_trimul(
        w, got_fp32, outgoing=outgoing, fast_variance=fast_variance,
        backend="torch", bmm_dtype=torch.float32, channel_chunk=5,
    )
    assert _rel_rmse(got_fp32, ref_table) <= 1e-5

    # BF16 parity (both table & bmm in bf16).
    got_bf16 = z_table.to(torch.bfloat16).clone()
    ring_window_trimul(
        w, got_bf16, outgoing=outgoing, fast_variance=fast_variance,
        backend="torch", bmm_dtype=torch.bfloat16, channel_chunk=5,
    )
    assert _rel_rmse(got_bf16, ref_table) <= 2e-2


def test_ring_window_start_index_cyclic_identity():
    for m in (1, 2, 3, 4, 6):
        for r in range(m):
            start = ring_window_start_index(m, r)
            assert 0 <= start < m
            for t in range(m):
                assert (start + t) % m == (t - r) % m


@pytest.mark.parametrize("m", [1, 2, 3, 4])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("bias_from_untransposed,mask_mode", [(True, "where"), (False, "additive")])
def test_row0_triattn_exact_parity_no_fft(
    monkeypatch: pytest.MonkeyPatch,
    m: int,
    transpose: bool,
    bias_from_untransposed: bool,
    mask_mode: str,
):
    _ban_torch_fft(monkeypatch)
    unit_len, c, heads, dim = 7, 16, 2, 8
    g = torch.Generator().manual_seed(300 + 19 * m + int(transpose))
    z_table = torch.randn((m, unit_len, unit_len, c), generator=g, dtype=torch.float32) * 0.4
    w = _make_triattn_weights(c, heads, dim, seed=80 + m)

    dense = _expand_cyclic(z_table)
    mask = torch.ones((m * unit_len, m * unit_len), dtype=torch.float32)
    triangle_ops.triangle_attention(
        dense, mask, w, transpose=transpose, band_rows=3, backend="torch",
        fast_variance=bias_from_untransposed, key_mask_swapped=bias_from_untransposed,
        bias_from_untransposed=bias_from_untransposed, mask_mode=mask_mode,
    )
    ref_table = _project_cyclic(dense, m, unit_len)

    got = z_table.clone()
    row0_triattn(
        w, got, transpose=transpose, band_rows=3, backend="torch",
        fast_variance=bias_from_untransposed, key_mask_swapped=bias_from_untransposed,
        bias_from_untransposed=bias_from_untransposed, mask_mode=mask_mode,
    )
    assert _rel_rmse(got, ref_table) <= 1e-5


@pytest.mark.parametrize("m", [1, 2, 3, 4])
@pytest.mark.parametrize("mask_mode,asymmetric_mask", [
    ("max_additive", False),
    ("max_additive", True),
    ("pair_additive", False),
    ("pair_additive", True),
])
def test_spatial_msa_attention_exact_parity_no_fft(
    monkeypatch: pytest.MonkeyPatch,
    m: int,
    mask_mode: str,
    asymmetric_mask: bool,
):
    _ban_torch_fft(monkeypatch)
    s, unit_len, cm, cz, heads, c_head = 5, 6, 8, 16, 2, 4
    n_val = m * unit_len
    n_pad = n_val + 3  # include trailing padded tokens
    g = torch.Generator().manual_seed(400 + 23 * m + int(asymmetric_mask))

    # Non-trivial permuted unit_idx inside [0, n_pad) to verify general index gathering.
    perm = torch.randperm(n_val, generator=g)
    unit_idx = perm.view(m, unit_len)

    z_table = torch.randn((m, unit_len, unit_len, cz), generator=g, dtype=torch.float32) * 0.4
    msa_act = torch.randn((s, n_pad, cm), generator=g, dtype=torch.float32) * 0.4
    msa_mask = torch.ones((s, n_pad), dtype=torch.float32)
    msa_mask[:, n_val:] = 0.0
    if asymmetric_mask and mask_mode == "max_additive":
        msa_mask[:, int(unit_idx[0, -1].item())] = 0.0
        msa_mask[:, int(unit_idx[min(1, m - 1), 0].item())] = 0.0
    elif mask_mode == "max_additive":
        # Copy-invariant masked position across all copies.
        msa_mask[:, unit_idx[:, -1]] = 0.0

    # Build dense pair matching z_table on unit_idx (and zero on padded slots).
    dense_pair = torch.zeros((n_pad, n_pad, cz), dtype=torch.float32)
    for u in range(m):
        for v in range(m):
            dense_pair[unit_idx[u][:, None], unit_idx[v][None, :]] = z_table[(v - u) % m]

    pair_mask = None
    ref_pair_mask = None
    if mask_mode == "pair_additive":
        ref_pair_mask = torch.zeros((n_pad, n_pad), dtype=torch.float32)
        ref_pair_mask[:n_val, :n_val] = 1.0
        if asymmetric_mask:
            c1 = min(1, m - 1)
            ref_pair_mask[int(unit_idx[0, 0].item()), int(unit_idx[c1, 2].item())] = 0.0
            ref_pair_mask[int(unit_idx[c1, 1].item()), int(unit_idx[0, 3].item())] = 0.0
            pair_mask = ref_pair_mask
        else:
            pair_mask = None  # tests all-ones fast path when pair_mask is omitted

    w = _make_msa_attn_weights(cm, cz, heads, c_head, seed=110 + m)

    # Dense reference restricted to valid tokens (padded keys are masked out).
    ref_full = msa_ops.msa_attention(
        msa_act, msa_mask, dense_pair, w, backend="torch",
        fast_variance=(mask_mode == "max_additive"), mask_mode=mask_mode, pair_mask=ref_pair_mask,
    )

    got_out = spatial_msa_attention(
        w, msa_act, msa_mask, z_table, unit_idx, backend="torch",
        fast_variance=(mask_mode == "max_additive"), mask_mode=mask_mode,
        band_rows=4, pair_mask=pair_mask, seq_chunk=2, inplace=False,
    )
    valid_flat = unit_idx.reshape(-1)
    assert _rel_rmse(got_out[:, valid_flat], ref_full[:, valid_flat]) <= 1e-5
    assert bool((got_out[:, n_val:] == 0).all())

    # Inplace path matches out-of-place addition on valid tokens and leaves padded tokens unchanged.
    msa_in = msa_act.clone()
    spatial_msa_attention(
        w, msa_in, msa_mask, z_table, unit_idx, backend="torch",
        fast_variance=(mask_mode == "max_additive"), mask_mode=mask_mode,
        band_rows=4, pair_mask=pair_mask, seq_chunk=2, inplace=True,
    )
    torch.testing.assert_close(msa_in[:, valid_flat], msa_act[:, valid_flat] + got_out[:, valid_flat], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(msa_in[:, n_val:], msa_act[:, n_val:])


@pytest.mark.parametrize("m", [1, 2, 3, 4])
@pytest.mark.parametrize("normalization", ["bias_then_divide", "divide_then_bias"])
@pytest.mark.parametrize("seq_chunk", [None, 2])
def test_exact_per_copy_opm_parity_no_fft(
    monkeypatch: pytest.MonkeyPatch,
    m: int,
    normalization: str,
    seq_chunk: int | None,
):
    _ban_torch_fft(monkeypatch)
    s, unit_len, cm, cz, c_opm = 5, 6, 8, 16, 4
    n_val = m * unit_len
    g = torch.Generator().manual_seed(500 + 29 * m + (1 if seq_chunk else 0))

    # Asymmetric MSA across copies: exact_per_copy_opm must equal orbit average of dense OPM.
    msa_act = torch.randn((s, n_val, cm), generator=g, dtype=torch.float32) * 0.4
    msa_mask = (torch.rand((s, n_val), generator=g) > 0.2).to(torch.float32)
    msa_mask[0, :] = 1.0
    unit_idx = torch.arange(n_val, dtype=torch.long).view(m, unit_len)
    w = _make_opm_weights(cm, cz, c_opm, seed=140 + m)
    fv = normalization == "bias_then_divide"

    dense_zero = torch.zeros((n_val, n_val, cz), dtype=torch.float32)
    msa_ops.outer_product_mean(
        msa_act, msa_mask, dense_zero, w, band_rows=4, fast_variance=fv, normalization=normalization,
    )
    ref_table = _project_cyclic(dense_zero, m, unit_len)

    got_table = torch.zeros((m, unit_len, unit_len, cz), dtype=torch.float32)
    exact_per_copy_opm(
        w, msa_act, msa_mask, got_table, unit_idx, band_rows=4,
        fast_variance=fv, normalization=normalization, seq_chunk=seq_chunk,
    )
    assert _rel_rmse(got_table, ref_table) <= 1e-5


@pytest.mark.parametrize("m", [1, 3])
def test_lse_single_attention_exact_parity_no_fft(monkeypatch: pytest.MonkeyPatch, m: int):
    _ban_torch_fft(monkeypatch)
    unit_len, cz, cs, heads, dim = 7, 16, 24, 2, 8
    g = torch.Generator().manual_seed(600 + m)
    z_table = torch.randn((m, unit_len, unit_len, cz), generator=g, dtype=torch.float32) * 0.4
    s_unit = torch.randn((unit_len, cs), generator=g, dtype=torch.float32) * 0.4
    seq_mask_unit = torch.ones((unit_len,), dtype=torch.float32)
    seq_mask_unit[-1] = 0.0
    w_logits, w_attn = _make_single_weights(cz, cs, heads, dim, seed=170)

    dense_pair = _expand_cyclic(z_table)
    dense_single = s_unit.repeat(m, 1).clone()
    dense_mask = seq_mask_unit.repeat(m)
    pair_logits = attention_ops.project_pair_logits(dense_pair, w_logits, backend="torch", fast_variance=True)
    attention_ops.pair_bias_attention(
        dense_single, dense_mask, pair_logits, w_attn, backend="torch",
        fast_variance=False, mask_mode="additive",
    )

    got_unit = s_unit.clone()
    lse_single_attention(
        w_logits, w_attn, z_table, got_unit, backend="torch",
        logits_fast_variance=True, attention_fast_variance=False,
        mask_mode="additive", seq_mask=seq_mask_unit,
    )
    assert _rel_rmse(got_unit, dense_single[:unit_len]) <= 1e-5


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("mask_mode", ["where", "additive"])
def test_row0_triattn_pad_align_16_matches_unpadded(
    monkeypatch: pytest.MonkeyPatch,
    transpose: bool,
    mask_mode: str,
):
    _ban_torch_fft(monkeypatch)
    m, unit_len, c, heads, dim = 3, 7, 16, 2, 8  # m * unit_len = 21 -> pads to 32
    g = torch.Generator().manual_seed(350 + int(transpose))
    z_table = torch.randn((m, unit_len, unit_len, c), generator=g, dtype=torch.float32) * 0.4
    w = _make_triattn_weights(c, heads, dim, seed=89)

    got_unpadded = z_table.clone()
    row0_triattn(
        w, got_unpadded, transpose=transpose, band_rows=3, backend="torch",
        fast_variance=True, key_mask_swapped=True, bias_from_untransposed=True,
        mask_mode=mask_mode, pad_align=1,
    )
    got_padded = z_table.clone()
    row0_triattn(
        w, got_padded, transpose=transpose, band_rows=3, backend="torch",
        fast_variance=True, key_mask_swapped=True, bias_from_untransposed=True,
        mask_mode=mask_mode, pad_align=16,
    )
    assert _rel_rmse(got_padded, got_unpadded) <= 1e-6


def test_virtual_pair_rejects_bad_conventions_noncontiguous_and_unavailable_gpu_backends():
    z = torch.randn((2, 4, 4, 8), dtype=torch.float32)
    w_tm = _make_trimul_weights(8, seed=1)
    w_ta = _make_triattn_weights(8, 2, 4, seed=2)
    w_msa = _make_msa_attn_weights(8, 8, 2, 4, seed=3)
    w_opm = _make_opm_weights(8, 8, 4, seed=4)
    msa = torch.randn((2, 8, 8), dtype=torch.float32)
    mask = torch.ones((2, 8), dtype=torch.float32)
    uid = torch.arange(8).view(2, 4)

    # Non-contiguous z_table must raise ValueError cleanly (no silent no-op).
    with pytest.raises(ValueError, match="contiguous"):
        ring_window_trimul(w_tm, z.transpose(1, 2), outgoing=True, fast_variance=True, backend="torch")
    with pytest.raises(RuntimeError, match="CUDA"):
        ring_window_trimul(w_tm, z.clone(), outgoing=True, fast_variance=True, backend="cute")
    with pytest.raises(NotImplementedError, match="mask_mode"):
        row0_triattn(
            w_ta, z.clone(), transpose=False, band_rows=4, backend="torch",
            fast_variance=True, key_mask_swapped=True, bias_from_untransposed=True, mask_mode="bogus",
        )
    with pytest.raises(NotImplementedError, match="mask_mode"):
        spatial_msa_attention(
            w_msa, msa, mask, z, uid, backend="torch", fast_variance=True, mask_mode="bogus", band_rows=4,
        )
    with pytest.raises(ValueError, match="pair_mask=None"):
        spatial_msa_attention(
            w_msa, msa, mask, z, uid, backend="torch", fast_variance=True,
            mask_mode="max_additive", band_rows=4, pair_mask=torch.ones((8, 8)),
        )
    with pytest.raises(NotImplementedError, match="normalization"):
        exact_per_copy_opm(
            w_opm, msa, mask, z.clone(), uid, band_rows=4, fast_variance=True, normalization="bogus",
        )
