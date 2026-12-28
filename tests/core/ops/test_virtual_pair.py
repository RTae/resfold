"""Unit tests for Layer 2 Pure-CS virtual pair operators (``src/ops/virtual_pair.py``)."""

from __future__ import annotations

import pytest
import torch

from src.kernels import triattn_cute
from src.kernels.triangle_multiplication import (
    TriangleMultiplicationWeights,
    reference_triangle_multiplication,
)
from src.ops import attention as attention_ops
from src.ops import msa as msa_ops
from src.ops import triangle as triangle_ops
from src.ops import virtual_pair
from src.ops.virtual_pair import (
    contract_ring_window_chunk,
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
from src.runtime.virtualfold import ring_window_trimul_ooc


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
    with pytest.raises(ValueError, match="channel_chunk"):
        ring_window_trimul(w_tm, z.clone(), outgoing=True, fast_variance=True, backend="torch", channel_chunk=0)


# ------------------------------------------------------------------ Patch 1: OPM & Spatial MSA


@pytest.mark.parametrize("normalization", ["bias_then_divide", "divide_then_bias"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode", ["fast", "seq_chunk", "cache_cap"])
def test_exact_per_copy_opm_fast_and_host_fallback_parity_and_o1_layernorm(
    monkeypatch: pytest.MonkeyPatch,
    normalization: str,
    dtype: torch.dtype,
    mode: str,
):
    _ban_torch_fft(monkeypatch)
    assert virtual_pair._OPM_CACHE_MAX_BYTES == 8 * 1024**3

    m, s, unit_len, cm, cz, c_opm = 3, 5, 9, 8, 12, 4
    n_val = m * unit_len
    n_pad = n_val + 2
    g = torch.Generator().manual_seed(700 + len(normalization) + len(mode))

    perm = torch.randperm(n_val, generator=g)
    unit_idx = perm.view(m, unit_len)
    msa_act = (torch.randn((s, n_pad, cm), generator=g, dtype=torch.float32) * 0.4).to(dtype=dtype)
    msa_mask = (torch.rand((s, n_pad), generator=g) > 0.2).to(torch.float32)
    msa_mask[0, :n_val] = 1.0
    msa_mask[:, n_val:] = 0.0
    w = _make_opm_weights(cm, cz, c_opm, seed=210)
    fv = normalization == "bias_then_divide"

    # Dense reference restricted to permuted valid tokens.
    msa_valid = msa_act.index_select(1, perm)
    mask_valid = msa_mask.index_select(1, perm)
    dense_ref = torch.zeros((n_val, n_val, cz), dtype=dtype)
    msa_ops.outer_product_mean(
        msa_valid, mask_valid, dense_ref, w, band_rows=2, fast_variance=fv, normalization=normalization,
    )
    ref_table = _project_cyclic(dense_ref, m, unit_len)

    ln_calls = 0
    orig_ln = virtual_pair.layer_norm

    def _counting_ln(*args, **kwargs):
        nonlocal ln_calls
        ln_calls += 1
        return orig_ln(*args, **kwargs)

    monkeypatch.setattr(virtual_pair, "layer_norm", _counting_ln)
    if mode == "cache_cap":
        monkeypatch.setattr(virtual_pair, "_OPM_CACHE_MAX_BYTES", 1)

    seq_chunk_arg = 2 if mode == "seq_chunk" else None
    got_table = torch.zeros((m, unit_len, unit_len, cz), dtype=dtype)
    exact_per_copy_opm(
        w, msa_act, msa_mask, got_table, unit_idx,
        band_rows=2, fast_variance=fv, normalization=normalization, seq_chunk=seq_chunk_arg,
    )

    # Projection must run once over S (ceil(S / s_chunk)), never O(M^2 * ceil(L / band_rows)).
    expected_s_chunk = msa_ops.resolve_seq_chunk(s, n_val, seq_chunk_arg)
    expected_ln_calls = (s + expected_s_chunk - 1) // expected_s_chunk
    assert ln_calls == expected_ln_calls

    tol = 1e-5 if dtype == torch.float32 else 2.5e-2
    assert _rel_rmse(got_table, ref_table) <= tol


@pytest.mark.parametrize("normalization", ["bias_then_divide", "divide_then_bias"])
@pytest.mark.parametrize("permuted_idx", [False, True])
def test_exact_per_copy_opm_bf16_cached_vs_fallback_exact_ulp_parity(
    monkeypatch: pytest.MonkeyPatch,
    normalization: str,
    permuted_idx: bool,
):
    """Blocker 2: M=8 BF16 with z0 ~ 10.0 matches cached FP32 accumulation to exact BF16 ULP."""
    _ban_torch_fft(monkeypatch)
    m, s, unit_len, cm, cz, c_opm = 8, 5, 6, 8, 12, 4
    n_val = m * unit_len
    n_pad = n_val + (3 if permuted_idx else 0)
    g = torch.Generator().manual_seed(750 + len(normalization) + int(permuted_idx))

    if permuted_idx:
        unit_idx = torch.randperm(n_val, generator=g).view(m, unit_len)
    else:
        unit_idx = torch.arange(n_val, dtype=torch.long).view(m, unit_len)

    msa_act = (torch.randn((s, n_pad, cm), generator=g, dtype=torch.float32) * 0.4).to(torch.bfloat16)
    msa_mask = (torch.rand((s, n_pad), generator=g) > 0.2).to(torch.float32)
    msa_mask[0, :n_val] = 1.0
    msa_mask[:, n_val:] = 0.0
    w = _make_opm_weights(cm, cz, c_opm, seed=215)
    fv = normalization == "bias_then_divide"
    z0 = (10.0 + 0.5 * torch.randn((m, unit_len, unit_len, cz), generator=g, dtype=torch.float32)).to(torch.bfloat16)

    got_cached = z0.clone()
    exact_per_copy_opm(
        w, msa_act, msa_mask, got_cached, unit_idx,
        band_rows=2, fast_variance=fv, normalization=normalization, seq_chunk=None,
    )

    # Fallback via explicit seq_chunk=2.
    got_seq_chunk = z0.clone()
    exact_per_copy_opm(
        w, msa_act, msa_mask, got_seq_chunk, unit_idx,
        band_rows=2, fast_variance=fv, normalization=normalization, seq_chunk=2,
    )
    assert float((got_seq_chunk.float() - got_cached.float()).abs().max().item()) == 0.0

    # Fallback via cache-size cap (_OPM_CACHE_MAX_BYTES=1).
    monkeypatch.setattr(virtual_pair, "_OPM_CACHE_MAX_BYTES", 1)
    got_cap = z0.clone()
    exact_per_copy_opm(
        w, msa_act, msa_mask, got_cap, unit_idx,
        band_rows=2, fast_variance=fv, normalization=normalization, seq_chunk=None,
    )
    assert float((got_cap.float() - got_cached.float()).abs().max().item()) == 0.0


@pytest.mark.parametrize("mask_mode,asymmetric_mask", [
    ("max_additive", False),
    ("max_additive", True),
    ("pair_additive", False),
    ("pair_additive", True),
])
def test_spatial_msa_attention_q_band_lifting_and_memory_cap_parity(
    monkeypatch: pytest.MonkeyPatch,
    mask_mode: str,
    asymmetric_mask: bool,
):
    _ban_torch_fft(monkeypatch)
    m, s, unit_len, cm, cz, heads, c_head = 2, 4, 7, 8, 12, 2, 4
    n_val = m * unit_len
    g = torch.Generator().manual_seed(810 + int(asymmetric_mask) + len(mask_mode))
    unit_idx = torch.arange(n_val, dtype=torch.long).view(m, unit_len)
    z_table = torch.randn((m, unit_len, unit_len, cz), generator=g, dtype=torch.float32) * 0.35
    msa_act = torch.randn((s, n_val, cm), generator=g, dtype=torch.float32) * 0.35
    msa_mask = torch.ones((s, n_val), dtype=torch.float32)
    if asymmetric_mask and mask_mode == "max_additive":
        msa_mask[:, 0] = 0.0
        msa_mask[:, unit_len + 2] = 0.0

    dense_pair = _expand_cyclic(z_table)
    pair_mask = None
    ref_pair_mask = None
    if mask_mode == "pair_additive":
        ref_pair_mask = torch.ones((n_val, n_val), dtype=torch.float32)
        if asymmetric_mask:
            ref_pair_mask[0, unit_len + 1] = 0.0
            pair_mask = ref_pair_mask

    w = _make_msa_attn_weights(cm, cz, heads, c_head, seed=220)
    ref_full = msa_ops.msa_attention(
        msa_act, msa_mask, dense_pair, w, backend="torch",
        fast_variance=(mask_mode == "max_additive"), mask_mode=mask_mode, pair_mask=ref_pair_mask,
    )

    bmm_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    orig_bmm = torch.bmm

    def _spy_bmm(a: torch.Tensor, b: torch.Tensor, *args, **kwargs):
        bmm_shapes.append((tuple(a.shape), tuple(b.shape)))
        return orig_bmm(a, b, *args, **kwargs)

    monkeypatch.setattr(torch, "bmm", _spy_bmm)

    # 1. Under default 256 MiB cap, eff_q_band lifts to unit_len (7) even when band_rows=2.
    got_lifted = spatial_msa_attention(
        w, msa_act, msa_mask, z_table, unit_idx, backend="torch",
        fast_variance=(mask_mode == "max_additive"), mask_mode=mask_mode,
        band_rows=2, pair_mask=pair_mask, seq_chunk=4,
    )
    assert _rel_rmse(got_lifted, ref_full) <= 1e-5
    assert len(bmm_shapes) == m  # one GEMM per copy across full unit_len
    assert all(a_shape == (heads, unit_len, n_val) for a_shape, _ in bmm_shapes)

    # 2. Under tight memory cap (allows 2 query rows: heads * 2 * n_val * 4 = 224 B), chunks cleanly.
    bmm_shapes.clear()
    monkeypatch.setattr(virtual_pair, "_MSA_Q_BAND_MAX_BYTES", heads * 2 * n_val * 4)
    got_capped = spatial_msa_attention(
        w, msa_act, msa_mask, z_table, unit_idx, backend="torch",
        fast_variance=(mask_mode == "max_additive"), mask_mode=mask_mode,
        band_rows=7, pair_mask=pair_mask, seq_chunk=4,
    )
    assert _rel_rmse(got_capped, ref_full) <= 1e-5
    assert len(bmm_shapes) == m * ((unit_len + 1) // 2)
    assert all(a_shape[1] <= 2 for a_shape, _ in bmm_shapes)


# ------------------------------------------------------------------ Patch 4: row0_triattn SM90 CuTe FP16


def _on_torch(real):
    def _call(*args, backend, **kwargs):
        return real(*args, backend="torch", **kwargs)

    return _call


@pytest.mark.parametrize("transpose", [False, True])
def test_row0_triattn_cute_fp16_dispatch_parity_and_status(
    monkeypatch: pytest.MonkeyPatch,
    transpose: bool,
):
    _ban_torch_fft(monkeypatch)
    m, unit_len, c, heads, dim = 2, 7, 32, 2, 32  # n_tot = 14 -> n_pad = 16
    g = torch.Generator().manual_seed(900 + int(transpose))
    z_table = (torch.randn((m, unit_len, unit_len, c), generator=g, dtype=torch.float32) * 0.25).to(torch.bfloat16)
    w = _make_triattn_weights(c, heads, dim, seed=240)

    # Reference via dense triangle_attention in bfloat16.
    dense_ref = _expand_cyclic(z_table)
    mask_ref = torch.ones((m * unit_len, m * unit_len), dtype=torch.float32)
    triangle_ops.triangle_attention(
        dense_ref, mask_ref, w, transpose=transpose, band_rows=3, backend="torch",
        fast_variance=True, key_mask_swapped=True, bias_from_untransposed=True, mask_mode="where",
    )
    ref_table = _project_cyclic(dense_ref, m, unit_len)

    staged_calls: list[tuple[tuple[int, ...], str, tuple[int, ...]]] = []
    band_calls: list[tuple[tuple[int, ...], torch.dtype, torch.dtype, int, bool, bool]] = []
    km_captured: list[torch.Tensor] = []
    orig_stage = triattn_cute.stage_call_fp16

    def _fake_stage(bias, scale, key_mask, *, backend):
        staged_calls.append((tuple(bias.shape), backend, tuple(key_mask.shape)))
        km_captured.append(key_mask.clone())
        # Use pure-torch stage_bias_fp16 to validate exact staging and unstaging.
        return orig_stage(bias, scale, key_mask, backend="torch")

    def _fake_band(q, k, v, staged, bits, out, *, scale, **kwargs):
        assert bits.data_ptr() % 16 == 0
        band_calls.append((
            tuple(q.shape), q.dtype, out.dtype,
            int(kwargs["key_chunk"]), bool(kwargs["split_q"]), bool(kwargs["late_b_tw"]),
        ))
        n_pad = int(q.shape[2])
        b16 = triattn_cute.unstage_bias_fp16(staged, n_pad)
        band = int(q.shape[0])
        km_band = km_captured[-1][:band]
        out.copy_(triattn_cute.reference_fp16_attention(q, k, v, b16, km_band, scale=scale))
        return {"status": torch.zeros(1, dtype=torch.int32)}

    monkeypatch.setattr(virtual_pair, "_validate_backend", lambda b, _d: b)
    monkeypatch.setattr(virtual_pair, "layer_norm_linear", _on_torch(virtual_pair.layer_norm_linear))
    monkeypatch.setattr(virtual_pair, "gated_projection", _on_torch(virtual_pair.gated_projection))
    monkeypatch.setattr(triattn_cute, "stage_call_fp16", _fake_stage)
    monkeypatch.setattr(triattn_cute, "band_attention_fp16", _fake_band)

    got = z_table.clone()
    row0_triattn(
        w, got, transpose=transpose, band_rows=3, backend="cute",
        fast_variance=True, key_mask_swapped=True, bias_from_untransposed=True,
        mask_mode="where", cute_fp16=triattn_cute.CHAMPION_PRESET,
    )

    assert staged_calls == [((heads, 16, 16), "cute", (unit_len, 16))]
    assert bool(km_captured[0][:, :14].all()) and not bool(km_captured[0][:, 14:].any())
    assert band_calls == [
        ((3, heads, 16, 32), torch.float16, torch.float16, 64, True, True),
        ((3, heads, 16, 32), torch.float16, torch.float16, 64, True, True),
        ((1, heads, 16, 32), torch.float16, torch.float16, 64, True, True),
    ]
    assert _rel_rmse(got, ref_table) <= 2e-2

    # Non-zero status from SM90 CuTe raises cleanly.
    def _failing_band(q, k, v, staged, bits, out, *, scale, **kwargs):
        out.zero_()
        return {"status": torch.ones(1, dtype=torch.int32)}

    monkeypatch.setattr(triattn_cute, "band_attention_fp16", _failing_band)
    with pytest.raises(RuntimeError, match="band wait failure"):
        row0_triattn(
            w, z_table.clone(), transpose=transpose, band_rows=3, backend="cute",
            fast_variance=True, key_mask_swapped=True, bias_from_untransposed=True,
            mask_mode="where", cute_fp16=triattn_cute.CHAMPION_PRESET,
        )


def test_row0_triattn_cute_fp16_validation_and_template_dim_passthrough(monkeypatch: pytest.MonkeyPatch):
    cute_called = False

    def _boom(*_args, **_kwargs):
        nonlocal cute_called
        cute_called = True
        raise AssertionError("triattn_cute should not be invoked when dim != 32 or validation fails")

    flash_calls: list[str] = []
    orig_flash = virtual_pair.flash_attention

    def _fake_flash(*args, backend, **kwargs):
        flash_calls.append(backend)
        return orig_flash(*args, backend="torch", **kwargs)

    monkeypatch.setattr(virtual_pair, "_validate_backend", lambda b, _d: b)
    monkeypatch.setattr(virtual_pair, "layer_norm_linear", _on_torch(virtual_pair.layer_norm_linear))
    monkeypatch.setattr(virtual_pair, "gated_projection", _on_torch(virtual_pair.gated_projection))
    monkeypatch.setattr(virtual_pair, "flash_attention", _fake_flash)
    monkeypatch.setattr(triattn_cute, "stage_call_fp16", _boom)
    monkeypatch.setattr(triattn_cute, "band_attention_fp16", _boom)

    z_bf16 = torch.randn((2, 4, 4, 32), dtype=torch.bfloat16) * 0.2
    w32 = _make_triattn_weights(32, 2, 32, seed=250)
    w16 = _make_triattn_weights(32, 2, 16, seed=251)

    # 1. Unknown preset string or invalid type fails loudly (even on dim != 32 or backend='torch').
    for w_bad, bk_bad in ((w32, "cute"), (w16, "torch")):
        with pytest.raises(ValueError, match="attention_cute_fp16"):
            row0_triattn(
                w_bad, z_bf16.clone(), transpose=False, band_rows=4, backend=bk_bad,
                fast_variance=True, key_mask_swapped=True, bias_from_untransposed=True,
                mask_mode="where", cute_fp16="nonexistent-preset",
            )
    with pytest.raises(TypeError, match="attention_cute_fp16"):
        row0_triattn(
            w16, z_bf16.clone(), transpose=False, band_rows=4, backend="torch",
            fast_variance=True, key_mask_swapped=True, bias_from_untransposed=True,
            mask_mode="where", cute_fp16=123,  # type: ignore[arg-type]
        )

    # 2. dim != 32 (AF3 template pair stack) returns None from _resolve_cute_fp16 and stays on flash_attention.
    row0_triattn(
        w16, z_bf16.clone(), transpose=False, band_rows=4, backend="cute",
        fast_variance=True, key_mask_swapped=True, bias_from_untransposed=True,
        mask_mode="where", cute_fp16=triattn_cute.CHAMPION_PRESET,
    )
    assert not cute_called
    assert flash_calls == ["cute"]

    # 3. dim == 32 refuses unsupported backend, float32, or non-AF3 conventions loudly (matching ops/triangle.py).
    bad_cases = [
        ("requires backend", "torch", z_bf16.clone(), True, True, "where"),
        ("bfloat16 or float16", "cute", z_bf16.float().clone(), True, True, "where"),
        ("AF3 conventions", "cute", z_bf16.clone(), True, True, "additive"),
        ("AF3 conventions", "cute", z_bf16.clone(), False, True, "where"),
        ("AF3 conventions", "cute", z_bf16.clone(), True, False, "where"),
    ]
    for msg, bk, z_case, kms, bfu, mm in bad_cases:
        with pytest.raises(NotImplementedError, match=msg):
            row0_triattn(
                w32, z_case, transpose=False, band_rows=4, backend=bk,
                fast_variance=True, key_mask_swapped=kms, bias_from_untransposed=bfu,
                mask_mode=mm, cute_fp16=triattn_cute.CHAMPION_PRESET,
            )
    assert not cute_called


# ------------------------------------------------------------------ Patch 5: M=2 exact ring, L%8 pad, adaptive cc


@pytest.mark.parametrize("outgoing", [True, False])
@pytest.mark.parametrize("gemm_dtype,out_dtype,tol", [
    (torch.float32, torch.float32, 1e-6),
    (torch.bfloat16, torch.bfloat16, 2e-2),
    (torch.bfloat16, torch.float32, 2e-2),
])
def test_contract_ring_window_chunk_m2_ring_exact_parity_and_ooc_match(
    monkeypatch: pytest.MonkeyPatch,
    outgoing: bool,
    gemm_dtype: torch.dtype,
    out_dtype: torch.dtype,
    tol: float,
):
    """Blocker 1: M=2 uses the exact (2M - 1) ring contraction (no unstable sum-diff) and matches OOC."""
    _ban_torch_fft(monkeypatch)
    cc, m, unit_len = 6, 2, 9
    g = torch.Generator().manual_seed(950 + int(outgoing))
    # Stress opposing-magnitude blocks where sum-diff (A0+A1)/(A0-A1) suffers BF16 cancellation.
    ac = torch.randn((cc, m, unit_len, unit_len), generator=g, dtype=torch.float32) * 0.4
    bc = torch.randn((cc, m, unit_len, unit_len), generator=g, dtype=torch.float32) * 0.4
    ac[:, 0] += 5.0
    ac[:, 1] -= 5.0

    # Exact naive cyclic reference in float32.
    ref = torch.zeros((cc, m, unit_len, unit_len), dtype=torch.float32)
    for r in range(m):
        for t in range(m):
            s = (t - r) % m
            if outgoing:
                ref[:, r] += torch.bmm(ac[:, t], bc[:, s].transpose(1, 2))
            else:
                ref[:, r] += torch.bmm(bc[:, s].transpose(1, 2), ac[:, t])

    bmm_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    orig_bmm = torch.bmm

    def _spy_bmm(a: torch.Tensor, b: torch.Tensor, *args, **kwargs):
        assert not a.is_complex() and not b.is_complex()
        bmm_shapes.append((tuple(a.shape), tuple(b.shape)))
        return orig_bmm(a, b, *args, **kwargs)

    monkeypatch.setattr(torch, "bmm", _spy_bmm)

    got = contract_ring_window_chunk(
        ac.to(dtype=gemm_dtype), bc.to(dtype=gemm_dtype),
        outgoing=outgoing, gemm_dtype=gemm_dtype, out_dtype=out_dtype,
    )
    assert got.shape == (cc, 2, unit_len, unit_len) and got.dtype == out_dtype
    # Exact (2M - 1) ring contraction runs M=2 GEMMs over the M*L inner dimension.
    assert bmm_shapes == [
        ((cc, unit_len, m * unit_len), (cc, m * unit_len, unit_len)),
        ((cc, unit_len, m * unit_len), (cc, m * unit_len, unit_len)),
    ]
    assert _rel_rmse(got, ref) <= tol

    # Also confirm full ring_window_trimul (GPU_RES) matches ring_window_trimul_ooc (force_ooc) for M=2.
    monkeypatch.setattr(torch, "bmm", orig_bmm)
    c_tm = 12
    z_in = (torch.randn((m, unit_len, unit_len, c_tm), generator=g, dtype=torch.float32) * 0.3).to(dtype=gemm_dtype)
    w_tm = _make_trimul_weights(c_tm, seed=271 + int(outgoing))
    got_gpu = z_in.clone()
    ring_window_trimul(
        w_tm, got_gpu, outgoing=outgoing, fast_variance=True,
        backend="torch", bmm_dtype=gemm_dtype, channel_chunk=4,
    )
    got_ooc, _ = ring_window_trimul_ooc(
        w_tm, z_in.clone(), outgoing=outgoing, fast_variance=True,
        bmm_dtype=gemm_dtype, channel_chunk=4, row_band=3, backend="torch", pin=False,
    )
    assert _rel_rmse(got_gpu, got_ooc) <= (1e-6 if gemm_dtype == torch.float32 else 1e-2)


@pytest.mark.parametrize("m", [2, 3])
@pytest.mark.parametrize("outgoing", [True, False])
def test_contract_ring_window_chunk_l_mod8_padding_matches_unpadded(
    monkeypatch: pytest.MonkeyPatch,
    m: int,
    outgoing: bool,
):
    _ban_torch_fft(monkeypatch)
    cc, unit_len = 4, 7  # pads to 8 when CUDA 16-bit alignment is active
    g = torch.Generator().manual_seed(970 + 10 * m + int(outgoing))
    ac = torch.randn((cc, m, unit_len, unit_len), generator=g, dtype=torch.bfloat16) * 0.4
    bc = torch.randn((cc, m, unit_len, unit_len), generator=g, dtype=torch.bfloat16) * 0.4

    ref = contract_ring_window_chunk(
        ac, bc, outgoing=outgoing, gemm_dtype=torch.bfloat16, out_dtype=torch.bfloat16,
    )

    seen_dims: list[tuple[int, int, int]] = []
    orig_bmm = torch.bmm

    def _spy_bmm(a: torch.Tensor, b: torch.Tensor, *args, **kwargs):
        seen_dims.append((int(a.shape[1]), int(a.shape[2]), int(b.shape[2])))
        return orig_bmm(a, b, *args, **kwargs)

    monkeypatch.setattr(virtual_pair, "_ring_window_pad_len", lambda n, _d, _dt: ((n + 7) // 8) * 8 - n)
    monkeypatch.setattr(torch, "bmm", _spy_bmm)

    got = contract_ring_window_chunk(
        ac, bc, outgoing=outgoing, gemm_dtype=torch.bfloat16, out_dtype=torch.bfloat16,
    )
    assert got.shape == (cc, m, unit_len, unit_len)
    assert all(d % 8 == 0 for triple in seen_dims for d in triple)
    assert _rel_rmse(got, ref) <= 2e-2


def test_ring_window_trimul_adaptive_channel_chunk(monkeypatch: pytest.MonkeyPatch):
    m, unit_len, c = 2, 4, 64
    z = torch.randn((m, unit_len, unit_len, c), dtype=torch.float32) * 0.2
    w = _make_trimul_weights(c, seed=260)

    seen_cc: list[int] = []
    orig_contract = virtual_pair.contract_ring_window_chunk

    def _spy_contract(ac, bc, **kwargs):
        seen_cc.append(int(ac.shape[0]))
        return orig_contract(ac, bc, **kwargs)

    monkeypatch.setattr(virtual_pair, "contract_ring_window_chunk", _spy_contract)

    # 1. Default None picks min(c, 128) = 64 when 4 * m * L^2 * c * 2 <= 8 GiB.
    ring_window_trimul(w, z.clone(), outgoing=True, fast_variance=True, backend="torch")
    assert seen_cc == [64]

    # 2. Explicit channel_chunk=16 is always honored.
    seen_cc.clear()
    ring_window_trimul(w, z.clone(), outgoing=True, fast_variance=True, backend="torch", channel_chunk=16)
    assert seen_cc == [16, 16, 16, 16]

    # 3. When working set exceeds _ADAPTIVE_RING_MAX_BYTES, falls back to DEFAULT_RING_CHANNEL_CHUNK (32).
    seen_cc.clear()
    monkeypatch.setattr(virtual_pair, "_ADAPTIVE_RING_MAX_BYTES", 1)
    ring_window_trimul(w, z.clone(), outgoing=True, fast_variance=True, backend="torch")
    assert seen_cc == [32, 32]


@pytest.mark.parametrize("m", [1, 2, 3, 4])
@pytest.mark.parametrize("unit_len", [7, 13, 16])
@pytest.mark.parametrize("outgoing", [True, False])
@pytest.mark.parametrize("fast_variance", [True, False])
@pytest.mark.parametrize("channel_chunk", [8, 16])
def test_ring_window_trimul_low_memory_matches_standard_fp32_and_bf16(
    monkeypatch: pytest.MonkeyPatch,
    m: int,
    unit_len: int,
    outgoing: bool,
    fast_variance: bool,
    channel_chunk: int,
):
    _ban_torch_fft(monkeypatch)
    c = 32
    g = torch.Generator().manual_seed(1400 + 31 * m + 7 * unit_len + int(outgoing) + 2 * int(fast_variance))
    z_in = torch.randn((m, unit_len, unit_len, c), generator=g, dtype=torch.float32) * 0.3
    w = _make_trimul_weights(c, seed=310 + m + unit_len)

    # FP32 exact parity (< 1e-5) with band-wise LayerNorm forced across multiple bands.
    monkeypatch.setattr(virtual_pair, "_LOW_MEMORY_BAND_MAX_BYTES", m * 4 * unit_len * c * 4)
    ref_fp32 = z_in.clone()
    ring_window_trimul(
        w, ref_fp32, outgoing=outgoing, fast_variance=fast_variance,
        backend="torch", bmm_dtype=torch.float32, channel_chunk=channel_chunk, low_memory=False,
    )
    got_fp32 = z_in.clone()
    ring_window_trimul(
        w, got_fp32, outgoing=outgoing, fast_variance=fast_variance,
        backend="torch", bmm_dtype=torch.float32, channel_chunk=channel_chunk, low_memory=True,
    )
    assert _rel_rmse(got_fp32, ref_fp32) <= 1e-5

    # BF16 parity (< 1e-2) vs low_memory=False.
    z_bf16 = z_in.to(torch.bfloat16)
    ref_bf16 = z_bf16.clone()
    ring_window_trimul(
        w, ref_bf16, outgoing=outgoing, fast_variance=fast_variance,
        backend="torch", bmm_dtype=torch.bfloat16, channel_chunk=channel_chunk, low_memory=False,
    )
    got_bf16 = z_bf16.clone()
    ring_window_trimul(
        w, got_bf16, outgoing=outgoing, fast_variance=fast_variance,
        backend="torch", bmm_dtype=torch.bfloat16, channel_chunk=channel_chunk, low_memory=True,
    )
    assert _rel_rmse(got_bf16, ref_bf16) <= 1e-2


def test_ring_window_trimul_low_memory_fused_stage_projection_and_validation(
    monkeypatch: pytest.MonkeyPatch,
):
    from src.kernels.primitives import layer_norm, linear

    m, unit_len, c = 2, 7, 32
    g = torch.Generator().manual_seed(1501)
    z_bf16 = (torch.randn((m, unit_len, unit_len, c), generator=g, dtype=torch.float32) * 0.3).to(torch.bfloat16)
    w = _make_trimul_weights(c, seed=351)

    # Validation check for non-bool low_memory.
    with pytest.raises(TypeError, match="low_memory"):
        ring_window_trimul(w, z_bf16.clone(), outgoing=True, fast_variance=True, low_memory=1)  # type: ignore[arg-type]

    # Exercise fused triton/cute low_memory branch without requiring CUDA by mocking TriangleMultiplicationStages.
    ref = z_bf16.clone()
    ring_window_trimul(w, ref, outgoing=True, fast_variance=True, backend="torch", low_memory=True, channel_chunk=16)

    seen_calls: list[tuple[str, int, int | None]] = []

    class _FakeTT:
        def __init__(self, backend_name: str):
            self.backend_name = backend_name

        def project(self, x, ln_scale, ln_offset, glu, mask, *, fast_variance, block_n=None):
            n_out = int(glu.shape[2])
            if self.backend_name == "triton":
                bn = 32 if block_n is None else int(block_n)
                assert n_out % bn == 0, f"triton requires n_out ({n_out}) % block_n ({bn}) == 0"
            seen_calls.append((self.backend_name, n_out, block_n))
            xn = layer_norm(x, ln_scale, ln_offset, fast_variance=fast_variance)
            gate = torch.sigmoid(linear(xn, glu[:, 0, :]).float())
            proj = linear(xn, glu[:, 1, :]).float()
            val = (gate * proj * mask[..., None].float()).to(x.dtype)
            return val.permute(2, 0, 1).reshape(n_out, -1).contiguous()

    class _FakeStages:
        def __init__(self, w_in, like, *, contraction, fast_variance, backend):
            self.w = w_in
            self.fast_variance = fast_variance
            self.glu_a = torch.stack([w_in.w_gate[:, 0::2], w_in.w_projection[:, 0::2]], dim=1).to(like.dtype).contiguous()
            self.glu_b = torch.stack([w_in.w_gate[:, 1::2], w_in.w_projection[:, 1::2]], dim=1).to(like.dtype).contiguous()
            self.tt = _FakeTT(backend)

        def operand_a(self, *_a, **_kw):
            raise AssertionError("low_memory=True must never materialize full operand_a")

        def operand(self, *_a, **_kw):
            raise AssertionError("low_memory=True must never materialize full operand b")

        def _epilogue(self, cij, rows, dest, residual):
            o = cij.permute(1, 2, 0).float()
            normed = layer_norm(o, self.w.center_scale.float(), self.w.center_offset.float(),
                                fast_variance=self.fast_variance).to(rows.dtype)
            xn = layer_norm(rows, self.w.ln_scale, self.w.ln_offset, fast_variance=self.fast_variance)
            upd = linear(normed, self.w.w_output.to(rows.dtype)) * torch.sigmoid(linear(xn, self.w.w_gating.to(rows.dtype)))
            if residual:
                dest.add_(upd)
            else:
                dest.copy_(upd)
            return dest

    monkeypatch.setattr(virtual_pair, "_validate_backend", lambda b, _d: b)
    monkeypatch.setattr(virtual_pair, "TriangleMultiplicationStages", _FakeStages)

    for backend_name, ch, expect_nouts in [
        ("cute", 16, [32, 32]),
        ("triton", 16, [32, 32]),
        ("triton", 8, [16, 16, 16, 16]),
        ("triton", 5, [16, 16, 16, 16, 16, 16, 16]),  # padded tail/odd chunks on triton
    ]:
        seen_calls.clear()
        got = z_bf16.clone()
        ring_window_trimul(
            w, got, outgoing=True, fast_variance=True,
            backend=backend_name, channel_chunk=ch, low_memory=True,
        )
        assert [n for _, n, _ in seen_calls] == expect_nouts
        assert _rel_rmse(got, ref) <= 1e-2
