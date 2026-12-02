"""CPU guards for Hopper SM90 mixed-precision (INT8 QK + log2 bias + BF16 PV) triangle attention."""

import pytest
import torch

from src.kernels import triattn_sm90 as sm90
from src.kernels import triattn_sm90_fp8 as sm90_f8
from src.kernels import triattn_sm90_int8 as sm90_i8
from src.kernels import triattn_sm90_mp as sm90_mp
from src.kernels.flash_attention import reference_attention


@pytest.mark.parametrize("key_chunk", (32, 64))
@pytest.mark.parametrize("bias_dtype", ("fp32", "bf16"))
@pytest.mark.parametrize("n", (33, 65, 128, 193))
def test_stage_bias_log2_round_trips_and_applies_masks(n, bias_dtype, key_chunk):
    g = torch.Generator().manual_seed(n + key_chunk)
    bias = torch.randn((4, n, n), generator=g, dtype=torch.bfloat16)
    key_valid = torch.arange(n) < max(1, n - 7)
    key_valid[min(5, n - 1)] = False

    staged = sm90_i8.stage_bias_log2(bias, key_valid, bias_dtype=bias_dtype, key_chunk=key_chunk, backend="torch")
    got = sm90_i8.unstage_bias_log2(staged, n, key_chunk=key_chunk)

    want = bias.float() * sm90_i8.LOG2E
    want = want.masked_fill(~key_valid[None, None, :], sm90_i8.MASKED)
    want = want.to(torch.bfloat16 if bias_dtype == "bf16" else torch.float32)
    assert torch.equal(got, want)

    # Verify padded keys hold -inf on valid queries and padded queries hold 0.
    n_qt = -(-n // 128)
    n_kc = -(-n // 128) * (128 // key_chunk)
    nj = key_chunk // 8
    full = torch.empty((4, n_qt * 128, n_kc * key_chunk), dtype=staged.dtype)
    for qt in range(n_qt):
        full[:, qt * 128:(qt + 1) * 128].view(4, 2, 4, 2, 8, n_kc, nj, 4, 2).copy_(
            sm90_i8._tile_view_chunk(staged, qt, key_chunk)
        )
    if full.shape[2] > n:
        assert torch.isneginf(full[:, :n, n:]).all()
    if full.shape[1] > n:
        assert (full[:, n:, :] == 0).all()


@pytest.mark.parametrize("q_group", (1, 64))
@pytest.mark.parametrize("k_group", (32, 64))
@pytest.mark.parametrize("balance", (False, True))
@pytest.mark.parametrize("k_mean", (False, True))
def test_pack_qk_int8_bounds_and_poisoned_padding_isolation(q_group, k_group, balance, k_mean):
    g = torch.Generator().manual_seed(77)
    band, heads, n = 5, 4, 97
    valid_n = 73
    q = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16)
    k = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16)
    seq_valid = torch.arange(n) < valid_n

    clean_q, clean_k = q.clone(), k.clone()
    clean_q[:, :, valid_n:] = 0.0
    clean_k[:, :, valid_n:] = 0.0

    poisoned_q, poisoned_k = q.clone(), k.clone()
    poisoned_q[:, :, valid_n:] = float("nan")
    poisoned_k[:, :, valid_n:] = 65536.0

    scale = 32 ** -0.5
    ref = sm90_i8.pack_qk_int8(
        clean_q, clean_k, seq_valid, scale=scale, q_group=q_group, k_group=k_group,
        balance=balance, k_mean=k_mean, backend="torch",
    )
    got = sm90_i8.pack_qk_int8(
        poisoned_q, poisoned_k, seq_valid, scale=scale, q_group=q_group, k_group=k_group,
        balance=balance, k_mean=k_mean, backend="torch",
    )
    for key in ("q_i8", "k_i8", "q_scales_log2", "k_scales"):
        assert torch.equal(got[key], ref[key])
    assert (got["q_i8"] >= -127).all() and (got["q_i8"] <= 127).all()
    assert (got["k_i8"] >= -127).all() and (got["k_i8"] <= 127).all()
    assert (got["q_i8"][:, :, valid_n:] == 0).all()
    assert (got["k_i8"][:, :, valid_n:] == 0).all()
    assert torch.isfinite(got["q_scales_log2"]).all() and (got["q_scales_log2"] > 0).all()
    assert torch.isfinite(got["k_scales"]).all() and (got["k_scales"] > 0).all()


@pytest.mark.parametrize("key_chunk", (32, 64))
@pytest.mark.parametrize("bias_dtype", ("fp32", "bf16"))
def test_reference_int8_attention_tracks_fp32_reference_with_channel_skew(key_chunk, bias_dtype):
    g = torch.Generator().manual_seed(123 + key_chunk)
    band, heads, n = 4, 4, 97
    valid_n = 81
    # Use realistic unit-variance logit scale with 12x channel skew across Q/K (balanced back to unit scale)
    ch_q = torch.ones(32)
    ch_k = torch.ones(32)
    ch_q[:8] = 12.0
    ch_k[:8] = 1.0 / 12.0
    ch_q[8:16] = 1.0 / 12.0
    ch_k[8:16] = 12.0
    q = (torch.randn((band, heads, n, 32), generator=g) * ch_q).bfloat16()
    k = (torch.randn((band, heads, n, 32), generator=g) * ch_k).bfloat16()
    v = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16)
    bias = torch.randn((heads, n, n), generator=g, dtype=torch.bfloat16)
    seq_valid = torch.arange(n) < valid_n
    key_mask = seq_valid[None].expand(band, n).clone()
    key_mask[1, 13] = False  # interior masked key

    scale = 32 ** -0.5
    packed = sm90_i8.pack_qk_int8(
        q, k, seq_valid, scale=scale, q_group=1, k_group=key_chunk, balance=True, k_mean=True, backend="torch"
    )
    unbalanced = sm90_i8.pack_qk_int8(
        q, k, seq_valid, scale=scale, q_group=1, k_group=key_chunk, balance=False, k_mean=False, backend="torch"
    )
    staged = sm90_i8.stage_bias_log2(bias, None, bias_dtype=bias_dtype, key_chunk=key_chunk, backend="torch")
    bias_log2 = sm90_i8.unstage_bias_log2(staged, n, key_chunk=key_chunk)

    got = sm90_i8.reference_int8_attention(
        packed["q_i8"], packed["k_i8"], v, packed["q_scales_log2"], packed["k_scales"],
        bias_log2, key_mask, q_group=1, k_group=key_chunk, key_chunk=key_chunk,
    )
    got_unbal = sm90_i8.reference_int8_attention(
        unbalanced["q_i8"], unbalanced["k_i8"], v, unbalanced["q_scales_log2"], unbalanced["k_scales"],
        bias_log2, key_mask, q_group=1, k_group=key_chunk, key_chunk=key_chunk,
    )
    want = reference_attention(
        q.float(), k.float(), v.float(), bias=bias[None].float(), key_mask=key_mask, mask_mode="where"
    )
    diff = (got[:, :, :valid_n].float() - want[:, :, :valid_n]).abs()
    diff_unbal = (got_unbal[:, :, :valid_n].float() - want[:, :, :valid_n]).abs()
    assert torch.isfinite(got).all()
    assert float(diff.mean()) < 0.015
    assert float(diff.max()) < 0.12
    assert float(diff.mean()) < float(diff_unbal.mean()) * 0.5


def test_smem_budgets_fit_h100_and_cuda_guard_fails_cleanly():
    for kc in (32, 64):
        for bd in ("fp32", "bf16"):
            sz = sm90_i8.attention_int8_smem_bytes(key_chunk=kc, bias_dtype=bd)
            assert sz <= sm90.SM90_BLOCK_SMEM, (kc, bd, sz)
        sz_step = sm90_i8.attention_int8_smem_bytes(key_chunk=kc, bias_dtype="bf16", bias_per_step=True)
        assert sz_step <= sm90.SM90_BLOCK_SMEM, (kc, sz_step)
        assert sm90_f8.attention_fp8_smem_bytes(key_chunk=kc, bias_dtype="bf16", bias_per_step=True) == sz_step
    assert sm90_i8.attention_int8_smem_bytes(key_chunk=32, bias_dtype="bf16") < sm90.attention_smem_bytes(("f", "a", "b1", "n8", "pv"))

    if not torch.cuda.is_available():
        q = torch.zeros((3, 4, 64, 32), dtype=torch.int8)
        v = torch.zeros((3, 4, 64, 32), dtype=torch.bfloat16)
        qs = torch.ones((3, 4, 128), dtype=torch.float32)
        ks = torch.ones((3, 4, 4), dtype=torch.float32)
        st = torch.zeros((4, 1, 4, 8, 128, 4), dtype=torch.float32)
        bits = torch.ones((3, 1), dtype=torch.int32)
        with pytest.raises(RuntimeError, match="CUDA"):
            sm90_i8.band_attention_int8(q, q, v, qs, ks, st, bits, torch.empty_like(v))
        qf8 = torch.zeros((3, 4, 64, 32), dtype=torch.float8_e4m3fn)
        with pytest.raises(RuntimeError, match="CUDA"):
            sm90_f8.band_attention_fp8(qf8, qf8, v, st.bfloat16(), bits, torch.empty_like(v), scale=32 ** -0.5)


@pytest.mark.parametrize("key_chunk", (32, 64))
def test_fp8_stage_pack_and_reference_track_fp32(key_chunk):
    g = torch.Generator().manual_seed(2026 + key_chunk)
    band, heads, n = 4, 4, 97
    valid_n = 79
    q = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16)
    k = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16)
    v = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16)
    bias = torch.randn((heads, n, n), generator=g, dtype=torch.bfloat16)
    seq_valid = torch.arange(n) < valid_n
    key_mask = seq_valid[None].expand(band, n).clone()
    scale = 32 ** -0.5

    q_poison, k_poison = q.clone(), k.clone()
    q_poison[:, :, valid_n:] = float("nan")
    k_poison[:, :, valid_n:] = 1e5
    clean_q, clean_k = q.clone(), k.clone()
    clean_q[:, :, valid_n:] = 0.0
    clean_k[:, :, valid_n:] = 0.0

    p_clean = sm90_f8.pack_qk_fp8(clean_q, clean_k, seq_valid, backend="torch")
    p_poison = sm90_f8.pack_qk_fp8(q_poison, k_poison, seq_valid, backend="torch")
    assert torch.equal(p_clean["q_f8"].view(torch.uint8), p_poison["q_f8"].view(torch.uint8))
    assert torch.equal(p_clean["k_f8"].view(torch.uint8), p_poison["k_f8"].view(torch.uint8))

    staged = sm90_f8.stage_bias_fp8(bias, scale, seq_valid, bias_dtype="bf16", key_chunk=key_chunk, backend="torch")
    unstaged = sm90_i8.unstage_bias_log2(staged, n, key_chunk=key_chunk)
    got = sm90_f8.reference_fp8_attention(
        p_clean["q_f8"], p_clean["k_f8"], v, unstaged, key_mask, scale=scale, key_chunk=key_chunk,
    )
    want = reference_attention(q.float(), k.float(), v.float(), bias=bias[None].float(), key_mask=key_mask, mask_mode="where")
    diff = (got[:, :, :valid_n].float() - want[:, :, :valid_n]).abs()
    assert torch.isfinite(got).all()
    assert float(diff.mean()) < 0.03
    assert float(diff.max()) < 0.25


@pytest.mark.parametrize("key_chunk", (32, 64))
@pytest.mark.parametrize("bias_mode", ("bf16", "u8"))
def test_mp_smem_budgets_and_u8_bias_roundtrip_and_reference(key_chunk, bias_mode):
    sz = sm90_mp.attention_mp_smem_bytes(key_chunk=key_chunk, bias_mode=bias_mode)
    assert sz <= sm90.SM90_BLOCK_SMEM, (key_chunk, bias_mode, sz)
    if bias_mode == "bf16":
        sz_b3 = sm90_mp.attention_mp_smem_bytes(key_chunk=key_chunk, bias_mode="bf16", b_stages=3, q_stages=1, use_sum_mma=True)
        assert sz_b3 <= sm90.SM90_BLOCK_SMEM, (key_chunk, sz_b3)
        sz_rg2 = sm90_mp.attention_mp_smem_bytes(key_chunk=key_chunk, bias_mode="bf16", b_stages=3, row_group=2, use_sum_mma=True)
        assert sz_rg2 <= sm90.SM90_BLOCK_SMEM, (key_chunk, sz_rg2)
    if key_chunk == 64:
        for rg, qs in ((3, 1), (2, 2)):
            sz_f32 = sm90_mp.attention_mp_smem_bytes(key_chunk=64, bias_mode="fp32_c64", b_stages=3, q_stages=qs, row_group=rg, use_sum_mma=True)
            assert sz_f32 <= sm90.SM90_BLOCK_SMEM, (rg, qs, sz_f32)
    sz_i8 = sm90_mp.attention_mp_smem_bytes(key_chunk=key_chunk, bias_mode=bias_mode, pv_mode="i8")
    assert sz_i8 <= sm90.SM90_BLOCK_SMEM, (key_chunk, bias_mode, sz_i8)

    g = torch.Generator().manual_seed(3030 + key_chunk)
    band, heads, n = 4, 4, 97
    valid_n = 79
    q = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16)
    k = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16)
    v = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16)
    bias = torch.randn((heads, n, n), generator=g, dtype=torch.bfloat16)
    seq_valid = torch.arange(n) < valid_n
    seq_valid[11] = False  # interior masked key
    key_mask = seq_valid[None].expand(band, n).clone()
    full_mask = seq_valid[:, None] & seq_valid[None, :]
    scale = 32 ** -0.5

    call = sm90_mp.stage_call_mp(bias, scale, full_mask, bias_mode=bias_mode, key_chunk=key_chunk, backend="torch")
    if bias_mode == "u8":
        unstaged = sm90_mp.unstage_bias_u8_mp(call["staged"], n, seq_valid, key_chunk=key_chunk)
        ref_b = bias.float() * (1.0 / scale)
        valid_2d = seq_valid[None, None, :].expand_as(ref_b)
        max_err = float((unstaged[valid_2d] - ref_b[valid_2d]).abs().max())
        assert max_err < 0.15
        assert (unstaged[~valid_2d] == sm90_mp.MASKED).all()
        assert call["key_in_bits"].shape == call["key_val_bits"].shape == (-(-n // 128) * 4,)
    else:
        unstaged = sm90_i8.unstage_bias_log2(call["staged"], n, key_chunk=key_chunk)

    got = sm90_mp.reference_mp_attention(q, k, v, unstaged, key_mask, scale=scale, key_chunk=key_chunk)
    want = reference_attention(q.float(), k.float(), v.float(), bias=bias[None].float(), key_mask=key_mask, mask_mode="where")
    valid_q = seq_valid[None, None, :, None].expand_as(got)
    diff = (got[valid_q].float() - want[valid_q]).abs()
    assert torch.isfinite(got).all()
    assert float(diff.mean()) < 0.008
    assert float(diff.max()) < 0.06

    if not torch.cuda.is_available():
        bits = sm90.row_flags(key_mask)
        with pytest.raises(RuntimeError, match="CUDA"):
            sm90_mp.band_attention_mp(
                q, k, v, call["staged"], bits, call["key_in_bits"], call["key_val_bits"], torch.empty_like(v),
                scale=scale, key_chunk=key_chunk, bias_mode=bias_mode,
            )


@pytest.mark.parametrize("key_chunk", (32, 64))
def test_pack_v_int8_and_reference_i8pv_under_channel_skew(key_chunk):
    g = torch.Generator().manual_seed(4040 + key_chunk)
    band, heads, n = 4, 4, 97
    valid_n = 79
    ch_v = torch.ones(32)
    ch_v[:8] = 12.0
    ch_v[8:16] = 1.0 / 12.0
    q = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16)
    k = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16)
    v = (torch.randn((band, heads, n, 32), generator=g) * ch_v).bfloat16()
    bias = torch.randn((heads, n, n), generator=g, dtype=torch.bfloat16)
    seq_valid = torch.arange(n) < valid_n
    seq_valid[13] = False
    key_mask = seq_valid[None].expand(band, n).clone()
    full_mask = seq_valid[:, None] & seq_valid[None, :]
    scale = 32 ** -0.5

    v_clean, v_poison = v.clone(), v.clone()
    v_clean[:, :, ~seq_valid] = 0.0
    v_poison[:, :, ~seq_valid] = float("nan")
    p_clean = sm90_mp.pack_v_int8(v_clean, seq_valid, backend="torch")
    p_poison = sm90_mp.pack_v_int8(v_poison, seq_valid, backend="torch")
    assert torch.equal(p_clean["v_t_i8"], p_poison["v_t_i8"])
    assert torch.equal(p_clean["v_scale"], p_poison["v_scale"])
    assert p_clean["v_t_i8"].shape == (band, heads, 32, 128)
    assert (p_clean["v_t_i8"] >= -127).all() and (p_clean["v_t_i8"] <= 127).all()
    assert (p_clean["v_t_i8"][:, :, :, valid_n:] == 0).all()

    call = sm90_mp.stage_call_mp(bias, scale, full_mask, bias_mode="bf16", key_chunk=key_chunk, backend="torch")
    unstaged = sm90_i8.unstage_bias_log2(call["staged"], n, key_chunk=key_chunk)
    got = sm90_mp.reference_mp_i8pv_attention(
        q, k, p_clean["v_t_i8"], p_clean["v_scale"], unstaged, key_mask, scale=scale, key_chunk=key_chunk
    )
    want = reference_attention(q.float(), k.float(), v_clean.float(), bias=bias[None].float(), key_mask=key_mask, mask_mode="where")
    valid_q = seq_valid[None, None, :, None].expand_as(got)
    rel = (got[valid_q].float() - want[valid_q]).abs() / want[valid_q].abs().amax().clamp_min(1e-6)
    assert torch.isfinite(got).all()
    assert float(rel.mean()) < 0.005
    assert float(rel.max()) < 0.04

    if not torch.cuda.is_available():
        bits = sm90.row_flags(key_mask)
        with pytest.raises(RuntimeError, match="CUDA"):
            sm90_mp.band_attention_mp_i8pv(
                q, k, p_clean["v_t_i8"], p_clean["v_scale"], call["staged"], bits,
                call["key_in_bits"], call["key_val_bits"], torch.empty_like(v), scale=scale, key_chunk=key_chunk,
            )


def test_mp_fp32_c64_k32_staging_and_smem_budgets():
    g = torch.Generator().manual_seed(5150)
    n = 193
    bias = torch.randn((4, n, n), generator=g, dtype=torch.bfloat16)
    seq_valid = torch.arange(n) < 171
    full_mask = seq_valid[:, None] & seq_valid[None, :]
    scale = 32 ** -0.5

    call = sm90_mp.stage_call_mp(bias, scale, full_mask, bias_mode="fp32_c64", key_chunk=32, backend="torch")
    staged = call["staged"]
    assert staged.dtype == torch.float32
    # 2 x 32-key chunks pack contiguously into 8192-float (32 KiB) 64-key slots for load_bias_c64_ring.
    assert staged.numel() % (128 * 64) == 0
    view_c64 = staged.view(torch.int32).view(-1, 128 * 64)
    n_qt = -(-n // 128)
    n_kt = -(-n // 128)
    assert view_c64.shape == (4 * n_qt * n_kt * 2, 128 * 64)

    for kc, bm, bs, qs, smma in (
        (32, "bf16", 3, 1, True),
        (32, "bf16", 2, 2, True),
        (32, "bf16", 3, 1, False),
        (32, "fp32_c64", 3, 1, True),
        (32, "fp32_c64", 3, 1, False),
        (64, "bf16", 3, 1, False),
    ):
        smem = sm90_mp.attention_mp_smem_bytes(
            key_chunk=kc, bias_mode=bm, b_stages=bs, q_stages=qs, row_group=3, use_sum_mma=smma
        )
        assert smem <= sm90.SM90_BLOCK_SMEM, f"SMEM overflow {smem} > {sm90.SM90_BLOCK_SMEM}"


def test_mp_r017_presets_and_poly_div_validation():
    for name in (
        "bf16qk-b16step-k32-smma-q2b2-rawmax",
        "bf16qk-b16step-k32-smma-q2b2-poly8",
        "bf16qk-b16step-k32-smma-q2b2-poly4",
        "bf16qk-b16step-k32-smma-q2b2-rawpoly8",
        "bf16qk-b16step-k32-smma-q2b2-dblp",
    ):
        cfg = sm90_mp.SM90_MP_PRESETS[name]
        assert cfg["poly_div"] in (0, 4, 8)
        smem = sm90_mp.attention_mp_smem_bytes(
            key_chunk=cfg["key_chunk"],
            bias_mode=cfg["bias_mode"],
            b_stages=cfg["b_stages"],
            q_stages=cfg["q_stages"],
            row_group=cfg["row_group"],
            use_sum_mma=cfg["use_sum_mma"],
        )
        assert smem <= sm90.SM90_BLOCK_SMEM

    q = torch.zeros((1, 4, 32, 32), dtype=torch.bfloat16)
    bits = torch.ones((1, 1), dtype=torch.int32)
    with pytest.raises((RuntimeError, ValueError)):
        sm90_mp.band_attention_mp(
            q, q, q, torch.zeros((4, 8192), dtype=torch.int32), bits, bits, bits, torch.empty_like(q),
            scale=32 ** -0.5, key_chunk=32, poly_div=3,
        )


def test_mp_r019_presets_smem_and_spec_max_validation():
    for name in (
        "bf16qk-b16step-k32-smma-q2b2-fw",
        "bf16qk-b16step-k32-smma-q2b2-spec",
        "bf16qk-b16step-k32-smma-q2b2-ssq-spec-dblp",
        "bf16qk-f32c64-k32-smma-q1b3-spec",
        "bf16qk-f32c64-k32-smma-q2b2-ssq-spec-dblp",
    ):
        cfg = sm90_mp.SM90_MP_PRESETS[name]
        assert cfg["key_chunk"] == 32
        assert cfg["use_sum_mma"] is True
        assert cfg["fast_wait"] is True
        smem = sm90_mp.attention_mp_smem_bytes(
            key_chunk=cfg["key_chunk"],
            bias_mode=cfg["bias_mode"],
            b_stages=cfg["b_stages"],
            q_stages=cfg["q_stages"],
            row_group=cfg["row_group"],
            use_sum_mma=cfg["use_sum_mma"],
        )
        assert smem <= sm90.SM90_BLOCK_SMEM, (name, smem)

    q = torch.zeros((1, 4, 32, 32), dtype=torch.bfloat16)
    bits = torch.ones((1, 1), dtype=torch.int32)
    for bad in (
        {"key_chunk": 64, "use_sum_mma": True, "spec_max": True},
        {"key_chunk": 32, "use_sum_mma": False, "spec_max": True},
        {"key_chunk": 32, "use_sum_mma": True, "raw_max": True, "spec_max": True},
    ):
        with pytest.raises((RuntimeError, ValueError)):
            sm90_mp.band_attention_mp(
                q, q, q, torch.zeros((4, 8192), dtype=torch.int32), bits, bits, bits, torch.empty_like(q),
                scale=32 ** -0.5, **bad,
            )


def test_mp_r021_presets_smem_and_spec_pp_validation():
    for name in (
        "bf16qk-b16step-k32-smma-q2b2-spec-dblp",
        "bf16qk-b16step-k32-smma-q2b2-spec-pp",
        "bf16qk-b16step-k32-smma-q2b2-ssq-spec-pp",
        "bf16qk-b16step-k32-smma-q1b3-spec-pp",
        "bf16qk-f32c64-k32-smma-q1b3-spec-pp",
    ):
        cfg = sm90_mp.SM90_MP_PRESETS[name]
        assert cfg["key_chunk"] == 32
        assert cfg["use_sum_mma"] is True
        assert cfg["fast_wait"] is True
        assert cfg["spec_max"] is True
        smem = sm90_mp.attention_mp_smem_bytes(
            key_chunk=cfg["key_chunk"],
            bias_mode=cfg["bias_mode"],
            b_stages=cfg["b_stages"],
            q_stages=cfg["q_stages"],
            row_group=cfg["row_group"],
            use_sum_mma=cfg["use_sum_mma"],
        )
        assert smem <= sm90.SM90_BLOCK_SMEM, (name, smem)

    q = torch.zeros((1, 4, 32, 32), dtype=torch.bfloat16)
    bits = torch.ones((1, 1), dtype=torch.int32)
    for bad in (
        {"key_chunk": 32, "bias_mode": "bf16", "use_sum_mma": True, "spec_max": False, "spec_pp": True},
        {"key_chunk": 32, "bias_mode": "bf16", "use_sum_mma": True, "spec_max": True, "dbl_p": True, "spec_pp": True},
        {"key_chunk": 32, "bias_mode": "u8", "use_sum_mma": True, "spec_max": True, "spec_pp": True},
    ):
        with pytest.raises((RuntimeError, ValueError)):
            sm90_mp.band_attention_mp(
                q, q, q, torch.zeros((4, 8192), dtype=torch.int32), bits, bits, bits, torch.empty_like(q),
                scale=32 ** -0.5, **bad,
            )


def test_mp_r022_presets_smem_and_vbw_validation():
    for name in (
        "bf16qk-b16step-k32-smma-q2b2-spec-dblp-vbw",
        "bf16qk-b16step-k32-smma-q2b2-ssq-spec-dblp-vbw",
        "bf16qk-f32c64-k32-smma-q1b3-spec-dblp",
        "bf16qk-f32c64-k32-smma-q1b3-spec-dblp-vbw",
        "bf16qk-b16step-k32-smma-q1b3-spec-dblp",
    ):
        cfg = sm90_mp.SM90_MP_PRESETS[name]
        assert cfg["key_chunk"] == 32
        assert cfg["use_sum_mma"] is True
        assert cfg["fast_wait"] is True
        assert cfg["spec_max"] is True
        assert cfg["dbl_p"] is True
        assert cfg["spec_pp"] is False
        smem = sm90_mp.attention_mp_smem_bytes(
            key_chunk=cfg["key_chunk"],
            bias_mode=cfg["bias_mode"],
            b_stages=cfg["b_stages"],
            q_stages=cfg["q_stages"],
            row_group=cfg["row_group"],
            use_sum_mma=cfg["use_sum_mma"],
        )
        assert smem <= sm90.SM90_BLOCK_SMEM, (name, smem)

    q = torch.zeros((1, 4, 32, 32), dtype=torch.bfloat16)
    bits = torch.ones((1, 1), dtype=torch.int32)
    for bad in (
        {"key_chunk": 32, "bias_mode": "bf16", "use_sum_mma": True, "spec_max": False, "dbl_p": True, "vote_before_wait": True},
        {"key_chunk": 32, "bias_mode": "bf16", "use_sum_mma": True, "spec_max": True, "dbl_p": False, "vote_before_wait": True},
    ):
        with pytest.raises((RuntimeError, ValueError)):
            sm90_mp.band_attention_mp(
                q, q, q, torch.zeros((4, 8192), dtype=torch.int32), bits, bits, bits, torch.empty_like(q),
                scale=32 ** -0.5, **bad,
            )


def test_mp_r027_presets_smem_and_spec_df_validation():
    for name in (
        "bf16qk-b16step-k32-smma-q2b2-spec-dblp-ip",
        "bf16qk-b16step-k32-smma-q2b2-spec-df",
        "bf16qk-b16step-k32-smma-q2b2-ssq-spec-df",
        "bf16qk-b16step-k32-smma-q2b2-spec-df-noip",
    ):
        cfg = sm90_mp.SM90_MP_PRESETS[name]
        assert cfg["key_chunk"] == 32
        assert cfg["use_sum_mma"] is True
        assert cfg["fast_wait"] is True
        assert cfg["spec_max"] is True
        assert cfg["dbl_p"] is True
        assert cfg["spec_pp"] is False
        smem = sm90_mp.attention_mp_smem_bytes(
            key_chunk=cfg["key_chunk"],
            bias_mode=cfg["bias_mode"],
            b_stages=cfg["b_stages"],
            q_stages=cfg["q_stages"],
            row_group=cfg["row_group"],
            use_sum_mma=cfg["use_sum_mma"],
        )
        assert smem <= sm90.SM90_BLOCK_SMEM, (name, smem)

    q = torch.zeros((1, 4, 32, 32), dtype=torch.bfloat16)
    bits = torch.ones((1, 1), dtype=torch.int32)
    for bad in (
        {"key_chunk": 32, "bias_mode": "bf16", "use_sum_mma": True, "spec_max": True, "dbl_p": False, "spec_df": True},
        {"key_chunk": 32, "bias_mode": "bf16", "use_sum_mma": True, "spec_max": True, "dbl_p": True, "spec_pp": True, "spec_df": True},
        {"key_chunk": 32, "bias_mode": "fp32_c64", "use_sum_mma": True, "spec_max": True, "dbl_p": True, "spec_df": True},
        {"key_chunk": 32, "bias_mode": "bf16", "use_sum_mma": True, "spec_max": False, "inplace_acc": True},
    ):
        with pytest.raises((RuntimeError, ValueError)):
            sm90_mp.band_attention_mp(
                q, q, q, torch.zeros((4, 8192), dtype=torch.int32), bits, bits, bits, torch.empty_like(q),
                scale=32 ** -0.5, **bad,
            )

    # Emulate Option 3 in-place acc_s (y = s*scale_log2 + neg_m) + deferred alpha_run rescale vs FP32 online softmax:
    # covers growth triggers, chunk-0 all-masked valid rows (-64.0 clamp -> real chunk 1), and Gate 21 valid==0 rows.
    g = torch.Generator().manual_seed(2701)
    rows, chunks, kc, dim = 6, 4, 32, 8
    scale_log2 = (32.0 ** -0.5) * (1.0 / torch.log(torch.tensor(2.0)).item())
    scores = torch.randn((rows, chunks, kc), generator=g, dtype=torch.float32) * 3.0
    scores[1, 1, 7] += 18.0  # trigger slow-path delta > +8.0 log2 growth
    scores[2, 0, :] = sm90.MASKED  # valid row with all-masked chunk 0, real chunk 1..3
    scores[3, :, :] = sm90.MASKED  # valid==False Gate 21 fully masked row (equal weights)
    row_valid = torch.tensor([True, True, True, False, True, True])
    v = torch.randn((chunks, kc, dim), generator=g, dtype=torch.float32)

    m_ref = torch.full((rows,), float("-inf"))
    o_ref = torch.zeros((rows, dim))
    l_ref = torch.zeros((rows,))
    for c in range(chunks):
        mx = scores[:, c].amax(dim=-1) * scale_log2
        new_m = torch.maximum(m_ref, mx)
        grow = (new_m - m_ref) > 0.0
        alpha = torch.where(grow, torch.exp2(m_ref - new_m), torch.ones_like(m_ref))
        m_ref = torch.where(grow, new_m, m_ref)
        o_ref = o_ref * alpha[:, None]
        l_ref = l_ref * alpha
        p = torch.exp2(scores[:, c] * scale_log2 - m_ref[:, None])
        o_ref = o_ref + p @ v[c]
        l_ref = l_ref + p.sum(dim=-1)
    want = o_ref / l_ref[:, None]

    # Deferred + in-place emulation
    m_ip = torch.empty((rows,))
    neg_ip = torch.empty((rows,))
    o_ip = torch.zeros((rows, dim))
    l_ip = torch.zeros((rows,))
    alpha_run = torch.ones((rows,))
    for c in range(chunks):
        acc_s = scores[:, c].clone()
        if c == 0:
            mx_l2 = acc_s.amax(dim=-1) * scale_log2
            use_raw = (mx_l2 > float("-inf")) & ((~row_valid) | (mx_l2 > -1.0e5))
            m_safe = torch.where(use_raw, mx_l2, torch.full_like(mx_l2, -64.0))
            m_ip = m_safe
            neg_ip = -m_safe
            p = torch.exp2(acc_s * scale_log2 + neg_ip[:, None])
        else:
            acc_s = acc_s * scale_log2 + neg_ip[:, None]
            p = torch.exp2(acc_s)
            if (p > 256.0).any():
                delta = torch.clamp(acc_s.amax(dim=-1), min=0.0)
                grow = delta > 0.0
                alpha_run = torch.where(grow, torch.exp2(-delta), torch.ones_like(delta))
                m_ip = m_ip + delta
                neg_ip = -m_ip
                p = torch.exp2(acc_s - delta[:, None])
            else:
                alpha_run.fill_(1.0)
            o_ip = o_ip * alpha_run[:, None]
            l_ip = l_ip * alpha_run
        o_ip = o_ip + p @ v[c]
        l_ip = l_ip + p.sum(dim=-1)
    inv = torch.where(l_ip > 0.0, 1.0 / l_ip, torch.zeros_like(l_ip))
    got = o_ip * inv[:, None]

    assert torch.isfinite(got).all()
    assert float((got - want).abs().max()) < 1e-5


def test_mp_r028_spec_e2p_presets_and_validation():
    for expected_pre, name in (
        (0, "bf16qk-b16step-k32-smma-q2b2-spec-e2p0"),
        (8, "bf16qk-b16step-k32-smma-q2b2-spec-e2p8"),
        (16, "bf16qk-b16step-k32-smma-q2b2-spec-e2p16"),
        (24, "bf16qk-b16step-k32-smma-q2b2-spec-e2p24"),
        (32, "bf16qk-b16step-k32-smma-q2b2-spec-e2p32"),
    ):
        cfg = sm90_mp.SM90_MP_PRESETS[name]
        assert cfg["key_chunk"] == 32
        assert cfg["bias_mode"] == "bf16"
        assert cfg["q_in_registers"] is True
        assert cfg["b_stages"] == 2
        assert cfg["q_stages"] == 2
        assert cfg["row_group"] == 3
        assert cfg["use_sum_mma"] is True
        assert cfg["fast_wait"] is True
        assert cfg["spec_max"] is True
        assert cfg["dbl_p"] is False
        assert cfg["spec_pp"] is False
        assert cfg["spec_df"] is False
        assert cfg["inplace_acc"] is True
        assert cfg["pre_ex2"] == expected_pre
        smem = sm90_mp.attention_mp_smem_bytes(
            key_chunk=cfg["key_chunk"],
            bias_mode=cfg["bias_mode"],
            b_stages=cfg["b_stages"],
            q_stages=cfg["q_stages"],
            row_group=cfg["row_group"],
            use_sum_mma=cfg["use_sum_mma"],
        )
        assert smem == 215040 <= sm90.SM90_BLOCK_SMEM, (name, smem)

    q = torch.zeros((1, 4, 32, 32), dtype=torch.bfloat16)
    bits = torch.ones((1, 1), dtype=torch.int32)
    for bad in (
        {"key_chunk": 32, "bias_mode": "bf16", "use_sum_mma": True, "spec_max": True, "inplace_acc": True, "pre_ex2": 12},
        {"key_chunk": 32, "bias_mode": "bf16", "use_sum_mma": True, "spec_max": True, "inplace_acc": True, "dbl_p": True, "pre_ex2": 16},
        {"key_chunk": 32, "bias_mode": "bf16", "use_sum_mma": True, "spec_max": True, "inplace_acc": False, "pre_ex2": 16},
        {"key_chunk": 32, "bias_mode": "bf16", "use_sum_mma": True, "spec_max": False, "inplace_acc": False, "pre_ex2": 16},
        {"key_chunk": 32, "bias_mode": "fp32_c64", "use_sum_mma": True, "spec_max": True, "inplace_acc": True, "pre_ex2": 16},
    ):
        with pytest.raises((RuntimeError, ValueError)):
            sm90_mp.band_attention_mp(
                q, q, q, torch.zeros((4, 8192), dtype=torch.int32), bits, bits, bits, torch.empty_like(q),
                scale=32 ** -0.5, **bad,
            )

    # Algebraic equivalence of post-wait valid==0 clamp:
    # min(x * s + neg, MASKED * s + neg) == min(x, MASKED) * s + neg (including -inf & Gate 21 valid==0).
    s = (32.0 ** -0.5) * (1.0 / torch.log(torch.tensor(2.0)).item())
    masked_l2 = float(sm90.MASKED) * s
    x = torch.tensor([float(sm90.MASKED) - 10.0, float(sm90.MASKED), 0.0, 25.0, float("-inf")], dtype=torch.float32)
    for neg in (-12.5, -masked_l2, 64.0):
        post_clamp = torch.minimum(x * s + neg, torch.tensor(masked_l2 + neg, dtype=torch.float32))
        pre_clamp = torch.minimum(x, torch.tensor(float(sm90.MASKED), dtype=torch.float32)) * s + neg
        assert torch.allclose(post_clamp, pre_clamp, atol=1e-6, rtol=1e-6), (neg, post_clamp, pre_clamp)
        assert torch.isfinite(torch.exp2(post_clamp)).all()
        assert torch.allclose(torch.exp2(post_clamp), torch.exp2(pre_clamp), atol=1e-6, rtol=1e-6)
