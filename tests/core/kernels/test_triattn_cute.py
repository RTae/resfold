"""CPU and CUDA guards for Hopper SM90 CUTLASS CuTe FP16-accumulator triangle attention (`triattn_cute`)."""

import pytest
import torch

from src.kernels import fused_linear, triattn_cute
from src.kernels.flash_attention import reference_attention


def _fp16_from_bits(u16: int) -> float:
    return float(torch.tensor([u16], dtype=torch.uint16).view(torch.float16).item())


@pytest.mark.parametrize("n", (33, 65, 128, 193))
def test_stage_bias_fp16_roundtrips_and_masks(n):
    g = torch.Generator().manual_seed(700 + n)
    bias = torch.randn((4, n, n), generator=g, dtype=torch.bfloat16)
    bias[0, 0, min(2, n - 1)] = torch.tensor(1e5, dtype=torch.bfloat16)
    key_valid = torch.arange(n) < max(1, n - 7)
    key_valid[min(5, n - 1)] = False
    scale = 32 ** -0.5

    call = triattn_cute.stage_call_fp16(bias, scale, key_valid[None, :] & key_valid[:, None], backend="torch")
    staged = call["staged"]
    assert staged.shape == (4, -(-n // 128), -(-n // 128), 4, 2, 2, 128, 4)
    assert staged.dtype == torch.int32

    got = triattn_cute.unstage_bias_fp16(staged, n)
    scaled = bias.float() * (1.0 / scale)
    want = torch.where(torch.isfinite(scaled), scaled.clamp(-65504.0, 65504.0), scaled).to(torch.float16)
    want = torch.where(key_valid[None, None, :], want, torch.full_like(want, float("-inf")))
    assert torch.equal(got, want)

    n_qt = -(-n // 128)
    n_kt = -(-n // 128)
    full = torch.empty((4, n_qt * 128, n_kt * 128), dtype=torch.uint16)
    for qt in range(n_qt):
        full[:, qt * 128:(qt + 1) * 128].view(4, 2, 4, 2, 8, n_kt, 4, 2, 2, 4, 2).copy_(
            triattn_cute._tile_view_fp16(staged, qt)
        )
    full_f16 = full.view(torch.float16)
    if n_kt * 128 > n:
        assert torch.isneginf(full_f16[:, :n, n:]).all()
    if n_qt * 128 > n:
        assert (full_f16[:, n:, :] == 0).all()


def test_attention_fp16_smem_budgets_and_validation():
    sz_rg3 = triattn_cute.attention_fp16_smem_bytes(row_group=3, q_stages=2, b_stages=2)
    sz_kv3 = triattn_cute.attention_fp16_smem_bytes(row_group=3, q_stages=1, kv_stages=3, b_stages=2, q_in_registers=True)
    sz_kv3_b64 = triattn_cute.attention_fp16_smem_bytes(
        row_group=3, q_stages=1, kv_stages=3, b_stages=3, q_in_registers=True, bias_step_64=True,
    )
    sz_q2b3_b64 = triattn_cute.attention_fp16_smem_bytes(
        row_group=3, q_stages=2, kv_stages=2, b_stages=3, bias_step_64=True,
    )
    sz_rg4 = triattn_cute.attention_fp16_smem_bytes(row_group=4, q_stages=1, b_stages=2)
    assert sz_rg3 == 215_040
    assert sz_kv3 == 215_040
    assert sz_kv3_b64 == 223_232 <= triattn_cute.SM90_BLOCK_SMEM
    assert sz_q2b3_b64 == 198_656
    assert sz_rg4 == 231_424 <= triattn_cute.SM90_BLOCK_SMEM
    assert triattn_cute.attention_fp16_smem_bytes(row_group=3, q_stages=2, b_stages=2, use_sum_mma=False) == 214_016
    assert triattn_cute.attention_fp16_smem_bytes(row_group=4, q_stages=1, b_stages=2, use_sum_mma=False) == 230_400
    assert triattn_cute.attention_fp16_smem_bytes(row_group=4, q_stages=1, kv_stages=2, b_stages=2, q_in_registers=True) == 231_424
    assert triattn_cute.attention_fp16_smem_bytes(row_group=2, q_stages=2, kv_stages=3, b_stages=3, split_q=True) == 231_424
    assert triattn_cute.attention_fp16_smem_bytes(row_group=2, q_stages=2, kv_stages=4, b_stages=2, split_q=True) == 231_424
    assert triattn_cute.attention_fp16_smem_bytes(
        row_group=2, q_stages=2, kv_stages=3, b_stages=3, split_q=True, cluster_m=2,
    ) == 231_424
    assert triattn_cute.attention_fp16_smem_bytes(
        row_group=2, q_stages=2, kv_stages=4, b_stages=2, split_q=True, cluster_m=4,
    ) == 231_424
    assert triattn_cute.attention_fp16_smem_bytes(
        row_group=2, q_stages=1, kv_stages=4, b_stages=3, q_in_registers=True, split_q=True,
    ) == 231_424
    assert triattn_cute.attention_fp16_smem_bytes(row_group=3, q_stages=2, kv_stages=2, b_stages=2, split_q=True) == 215_040
    assert triattn_cute.attention_fp16_smem_bytes(
        row_group=3, q_stages=1, kv_stages=3, b_stages=2, q_in_registers=True, split_q=True,
    ) == 215_040
    assert triattn_cute.attention_fp16_smem_bytes(
        row_group=3, q_stages=1, kv_stages=3, b_stages=2, q_in_registers=True, bias_step_64=True, pv_smem_o=True,
    ) == 231_424
    assert triattn_cute.attention_fp16_smem_bytes(
        row_group=4, q_stages=1, kv_stages=2, b_stages=2, q_in_registers=True, bias_step_64=True, pv_smem_o=True,
    ) == 231_424
    assert triattn_cute.attention_fp16_smem_bytes(
        row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, bias_step_64=True, split_q=True,
        pv_smem_o=True,
    ) == 215_040
    assert triattn_cute.attention_fp16_smem_bytes(
        row_group=3, q_stages=2, kv_stages=2, b_stages=2, q_in_registers=True, bias_step_64=True, pv_smem_o=True,
    ) == 231_424

    with pytest.raises(ValueError, match="row_group"):
        triattn_cute.attention_fp16_smem_bytes(row_group=2)
    with pytest.raises(ValueError, match="split_q=True requires row_group"):
        triattn_cute.attention_fp16_smem_bytes(row_group=4, split_q=True)
    with pytest.raises(ValueError, match="unsupported stage"):
        triattn_cute.attention_fp16_smem_bytes(q_stages=3)
    with pytest.raises(ValueError, match="unsupported stage"):
        triattn_cute.attention_fp16_smem_bytes(kv_stages=5)
    with pytest.raises(ValueError, match="kv_stages=4 requires"):
        triattn_cute.attention_fp16_smem_bytes(kv_stages=4)
    with pytest.raises(ValueError, match="cluster_m must be"):
        triattn_cute.attention_fp16_smem_bytes(cluster_m=3)
    with pytest.raises(ValueError, match="kv_stages=3 requires"):
        triattn_cute.attention_fp16_smem_bytes(row_group=4, q_stages=1, kv_stages=3, q_in_registers=True)
    with pytest.raises(ValueError, match="kv_stages=3 requires"):
        triattn_cute.attention_fp16_smem_bytes(row_group=3, q_stages=2, kv_stages=3, q_in_registers=True)
    with pytest.raises(ValueError, match="kv_stages=3 requires"):
        triattn_cute.attention_fp16_smem_bytes(
            row_group=3, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, bias_step_64=True,
        )
    with pytest.raises(ValueError, match="kv_stages=3 requires"):
        triattn_cute.attention_fp16_smem_bytes(row_group=3, q_stages=1, kv_stages=3, q_in_registers=False)
    with pytest.raises(ValueError, match="exceeds SM90 limit"):
        triattn_cute.attention_fp16_smem_bytes(row_group=4, q_stages=2, b_stages=2)
    with pytest.raises(ValueError, match="exceeds SM90 limit"):
        triattn_cute.attention_fp16_smem_bytes(
            row_group=4, q_stages=1, kv_stages=2, b_stages=2, q_in_registers=True, bias_step_64=False, pv_smem_o=True,
        )


def test_reference_fp16_attention_matches_fp32_and_requires_cuda_on_cpu():
    g = torch.Generator().manual_seed(919)
    band, heads, n = 4, 4, 97
    valid_n = 79
    q = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16)
    k = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16)
    v = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16)
    bias = torch.randn((heads, n, n), generator=g, dtype=torch.bfloat16)
    seq_valid = torch.arange(n) < valid_n
    seq_valid[11] = False
    key_mask = seq_valid[None].expand(band, n).clone()
    key_mask[-1, :] = False  # completely masked band row must zero cleanly without NaN
    full_mask = seq_valid[:, None] & seq_valid[None, :]
    scale = 32 ** -0.5

    call = triattn_cute.stage_call_fp16(bias, scale, full_mask, backend="torch")
    unstaged = triattn_cute.unstage_bias_fp16(call["staged"], n)
    got = triattn_cute.reference_fp16_attention(q, k, v, unstaged, key_mask, scale=scale)
    got_k64 = triattn_cute.reference_fp16_attention(q, k, v, unstaged, key_mask, scale=scale, key_chunk=64)
    got_k128 = triattn_cute.reference_fp16_attention(q, k, v, unstaged, key_mask, scale=scale, key_chunk=128)
    assert torch.equal(got, got_k64)
    assert torch.equal(got, got_k128)
    with pytest.raises(ValueError, match="key_chunk"):
        triattn_cute.reference_fp16_attention(q, k, v, unstaged, key_mask, scale=scale, key_chunk=16)
    want = reference_attention(q.float(), k.float(), v.float(), bias=bias[None].float(), key_mask=key_mask, mask_mode="where")

    assert got.dtype == torch.float16
    assert torch.isfinite(got).all()
    assert (got[-1] == 0).all()

    # Reference oracle zeroes all-masked rows even when their Q/K/V contain NaN or Inf.
    q_nan, k_nan, v_nan = q.clone(), k.clone(), v.clone()
    q_nan[-1, :, :, :] = float("nan")
    k_nan[-1, :, 0, 0] = float("inf")
    v_nan[-1, :, :, :] = float("-inf")
    out_nan = triattn_cute.reference_fp16_attention(q_nan, k_nan, v_nan, unstaged, key_mask, scale=scale, key_chunk=64)
    assert torch.isfinite(out_nan).all()
    assert (out_nan[-1] == 0).all()

    valid_q = seq_valid[None, None, :, None].expand_as(got)[:-1]
    diff = (got[:-1].float() - want[:-1])[valid_q.reshape_as(got[:-1])].abs()
    assert float(diff.mean()) < 0.005
    assert float(diff.max()) < 0.04

    if not torch.cuda.is_available():
        bits = triattn_cute.row_flags(key_mask)
        with pytest.raises(RuntimeError, match="CUDA"):
            triattn_cute.band_attention_fp16(
                q.to(torch.float16), k.to(torch.float16), v.to(torch.float16),
                call["staged"], bits, torch.empty_like(v, dtype=torch.float16), scale=scale,
            )


def test_mixed_dtype_fused_linear_torch_backend_and_minimax_constants():
    g = torch.Generator().manual_seed(42)
    x = torch.randn((3, 5, 16), generator=g, dtype=torch.bfloat16)
    sc = torch.ones((16,), dtype=torch.float32)
    off = torch.zeros((16,), dtype=torch.float32)
    w_in = torch.randn((16, 32), generator=g, dtype=torch.float32)
    out16 = torch.empty((3, 5, 32), dtype=torch.float16)
    y = fused_linear.layer_norm_linear(x, sc, off, w_in, out=out16, fast_variance=True, backend="torch")
    assert y.dtype == torch.float16 and y.data_ptr() == out16.data_ptr()

    o16 = y[..., :8].clone()
    gate16 = y[..., 8:16].clone()
    w_out = torch.randn((8, 16), generator=g, dtype=torch.float16)
    res = x.clone()
    out_bf16 = fused_linear.gated_projection(o16, gate16, w_out, residual=res, out=res, backend="torch")
    assert out_bf16.dtype == torch.bfloat16 and torch.isfinite(out_bf16).all()

    c1 = _fp16_from_bits(0x39A0)
    c2 = _fp16_from_bits(0x33AE)
    p15 = _fp16_from_bits(0x4B80)
    thresh = _fp16_from_bits(0x7800)
    thresh_rsum = _fp16_from_bits(0x6C00)
    thresh_fp16pv = _fp16_from_bits(0x5C00)
    assert c1 == pytest.approx(0.703125, abs=1e-6)
    assert c2 == pytest.approx(0.239990234375, abs=1e-6)
    assert p15 == 15.0
    assert thresh == 32768.0
    assert thresh_rsum == 4096.0
    assert thresh_fp16pv == 256.0


def test_exp2_quad_9op_and_pre_vmax_exact_on_all_fp16():
    """Exhaustive 65,536-pattern IEEE FP16 verification for 9-op exp2_quad + pre-exp2 max(z, 15.0) guard."""
    import numpy as np

    u16 = np.arange(65536, dtype=np.uint16)
    vals = u16.view(np.float16)
    non_nan = ~np.isnan(vals)
    z = vals[non_nan]
    z_le15 = z <= np.float16(15.0)
    assert int(np.sum(np.maximum(z, np.float16(15.0)).view(np.uint16)[z_le15] != 0x4B80)) == 0
    assert int(np.sum(np.maximum(z, np.float16(15.0)).view(np.uint16)[~z_le15] == 0x4B80)) == 0

    def _f16(x):
        return np.asarray(x, dtype=np.float16)

    c_m15 = _f16(-15.0)
    c_p16 = _f16(16.0)
    c_1039 = _f16(1039.0)
    c_m1039 = _f16(-1039.0)
    c_c2 = np.uint16(0x33AE).view(np.float16)
    c_c1 = np.uint16(0x39A0).view(np.float16)
    c_one = _f16(1.0)

    def _eval(clamp_hi: bool):
        zc = np.maximum(z, c_m15)
        if clamp_hi:
            zc = np.minimum(zc, c_p16)
        t = _f16(zc + c_1039)
        fl = _f16(t + c_m1039)
        f = _f16(zc - fl)
        p = _f16(c_c2 * f + c_c1)
        p = _f16(p * f + c_one)
        scale_u16 = ((t.view(np.uint16).astype(np.int32) << 10) & 0x7C00).astype(np.uint16)
        return _f16(p * scale_u16.view(np.float16)).view(np.uint16)

    out10 = _eval(True)
    out9 = _eval(False)
    assert int(np.sum(out9[z_le15] != out10[z_le15])) == 0
    assert int(np.sum(out9[z <= _f16(-15.0)] != 0)) == 0
    assert int(out9[z == _f16(15.0)][0]) == 0x7800


def test_hopper_setmaxnreg_cta_pool_invariant():
    for rg, prod, cons in ((3, 32, 160), (4, 32, 112)):
        assert prod % 8 == 0 and cons % 8 == 0
        threads = (1 + rg) * 128
        cta_pool = threads * ((65_536 // threads) // 8 * 8)
        assert 128 * prod + rg * 128 * cons <= cta_pool


def test_quad_masks_balance_and_diag_keys_option():
    import ast
    from pathlib import Path

    cute_path = Path(__file__).resolve().parents[3] / "src/kernels/_triattn_sm90_fp16_cute.py"
    try:
        from src.kernels._triattn_sm90_fp16_cute import QUAD_MASKS
    except ImportError:
        tree = ast.parse(cute_path.read_text())
        quad_masks = None
        for node in tree.body:
            if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "QUAD_MASKS":
                quad_masks = ast.literal_eval(node.value)
                break
        assert quad_masks is not None
        QUAD_MASKS = quad_masks

    assert set(QUAD_MASKS) == {0, 1, 2, 3, 4, 8}
    for qp, mask in QUAD_MASKS.items():
        assert len(mask) == 8
        assert sum(mask) == qp
        even_i0 = sum(mask[0::2])
        odd_i1 = sum(mask[1::2])
        assert abs(even_i0 - odd_i1) <= 1

    if not torch.cuda.is_available():
        shape = (1, 4, 32, 32)
        empty16 = torch.empty(shape, dtype=torch.float16)
        staged = torch.empty((4, 1, 1, 4, 2, 2, 128, 4), dtype=torch.int32)
        bits = torch.zeros((1, 1), dtype=torch.int32)
        for qp in (2, 3, 4):
            with pytest.raises(RuntimeError, match="CUDA"):
                triattn_cute.band_attention_fp16(
                    empty16, empty16, empty16, staged, bits, empty16,
                    scale=32 ** -0.5, quad_pairs=qp, diag_keys=True,
                )
        with pytest.raises(RuntimeError, match="CUDA"):
            triattn_cute.band_attention_fp16(
                empty16, empty16, empty16, staged, bits, empty16,
                scale=32 ** -0.5, key_chunk=64, quad_pairs=4, preload_bias=True,
            )
        with pytest.raises(ValueError, match="key_chunk"):
            triattn_cute.band_attention_fp16(
                empty16, empty16, empty16, staged, bits, empty16,
                scale=32 ** -0.5, key_chunk=16,
            )
        with pytest.raises(ValueError, match="dbl_s"):
            triattn_cute.band_attention_fp16(
                empty16, empty16, empty16, staged, bits, empty16,
                scale=32 ** -0.5, key_chunk=64, no_dep0=False, dbl_s=True,
            )
        with pytest.raises(ValueError, match="split_pv"):
            triattn_cute.band_attention_fp16(
                empty16, empty16, empty16, staged, bits, empty16,
                scale=32 ** -0.5, key_chunk=32, split_pv=True,
            )
        for bad_kw, pat in (
            ({"key_chunk": 32, "half_pp": 3}, "half_pp"),
            ({"key_chunk": 64, "half_pp": 4}, "half_pp=4 requires key_chunk=32"),
            ({"key_chunk": 64, "half_pp": 2, "split_pv": True}, "half_pp requires"),
            ({"key_chunk": 32, "half_pp": 2, "no_dep0": True}, "half_pp requires"),
            ({"key_chunk": 32, "half_pp": 2, "dbl_s": True}, "half_pp requires"),
            ({"key_chunk": 32, "half_pp": 2, "use_sum_mma": False}, "half_pp requires"),
            ({"key_chunk": 32, "inplace_sp": True, "split_pv": True}, "split_pv"),
            ({"key_chunk": 64, "inplace_sp": True, "split_pv": True}, "inplace_sp requires"),
            ({"key_chunk": 32, "inplace_sp": True, "no_dep0": True}, "inplace_sp requires"),
            ({"key_chunk": 32, "inplace_sp": True, "dbl_s": True}, "inplace_sp requires"),
            ({"key_chunk": 32, "inplace_sp": True, "preload_bias": True}, "inplace_sp requires"),
            ({"key_chunk": 32, "inplace_sp": True, "use_sum_mma": False}, "inplace_sp requires"),
            ({"key_chunk": 32, "inplace_sp": True, "half_pp": 2}, "inplace_sp requires"),
            ({"key_chunk": 32, "split_pv_v2": True}, "split_pv_v2 requires"),
            ({"key_chunk": 64, "split_pv_v2": True, "split_pv": True}, "split_pv_v2 requires"),
            ({"key_chunk": 64, "split_pv_v2": True, "no_dep0": True, "sched_fence": True}, "split_pv_v2 requires"),
            ({"key_chunk": 64, "split_pv_v2": True, "use_sum_mma": False}, "split_pv_v2 requires"),
            ({"key_chunk": 128, "split_q": False}, "key_chunk=128 requires"),
            ({"key_chunk": 128, "row_group": 2, "split_q": True, "bias_step_64": True}, "key_chunk=128 requires"),
            ({"key_chunk": 128, "row_group": 2, "split_q": True, "dbl_s": True}, "key_chunk=128 requires"),
            ({"key_chunk": 64, "q_in_registers": False, "fast_desc": True}, "fast_desc requires"),
            ({"key_chunk": 64, "pv_fp16_flush": 1, "fast_desc": True}, "fast_desc requires"),
            ({"key_chunk": 64, "pv_fp16_flush": 1, "pre_vmax": True}, "pre_vmax requires"),
            ({"key_chunk": 32, "bias_step_64": True, "dbl_s": True}, "bias_step_64 requires"),
            ({"key_chunk": 64, "bias_step_64": True, "preload_bias": True}, "bias_step_64 requires"),
            ({"key_chunk": 32, "bias_step_64": True, "half_pp": 2}, "half_pp=2 requires|bias_step_64 requires"),
            ({"key_chunk": 32, "pv_fp16_flush": 3}, "pv_fp16_flush must be"),
            ({"key_chunk": 64, "pv_smem_o": True}, "pv_smem_o requires"),
            ({"key_chunk": 64, "pv_fp16_flush": 1, "use_sum_mma": False}, "pv_fp16_flush requires"),
            ({"key_chunk": 64, "pv_fp16_flush": 1, "split_pv": True}, "pv_fp16_flush requires"),
            ({"key_chunk": 64, "pv_fp16_flush": 1, "half_pp": 2}, "pv_fp16_flush requires"),
            ({"key_chunk": 64, "pv_fp16_flush": 1, "inplace_sp": True}, "pv_fp16_flush requires"),
            ({"key_chunk": 64, "pv_fp16_flush": 1, "preload_bias": True}, "pv_fp16_flush requires"),
            ({"key_chunk": 32, "sched_fence": True, "no_dep0": True}, "sched_fence requires"),
            ({"key_chunk": 32, "sched_fence": True, "inplace_sp": True}, "sched_fence requires"),
            ({"key_chunk": 64, "row_group": 4, "split_q": True}, "split_q=True requires row_group"),
            ({"key_chunk": 64, "row_group": 2, "split_q": True, "split_pv_v2": True}, "split_pv_v2 requires|split_q requires"),
            ({"key_chunk": 64, "row_group": 2, "split_q": True, "preload_bias": True}, "split_q requires"),
        ):
            with pytest.raises(ValueError, match=pat):
                triattn_cute.band_attention_fp16(empty16, empty16, empty16, staged, bits, empty16, scale=32 ** -0.5, **bad_kw)
        for kw in (
            {"key_chunk": 32, "quad_pairs": 3, "no_dep0": True},
            {"key_chunk": 32, "quad_pairs": 3, "dbl_s": True, "early_b_load": True},
            {"key_chunk": 32, "quad_pairs": 3, "q_stages": 1, "kv_stages": 3, "no_dep0": True, "dbl_s": True},
            {"key_chunk": 64, "quad_pairs": 2, "q_stages": 1, "kv_stages": 3, "early_b_load": True},
            {"key_chunk": 64, "quad_pairs": 2, "q_stages": 1, "kv_stages": 3, "no_dep0": True},
            {"key_chunk": 64, "quad_pairs": 2, "split_pv": True},
            {"key_chunk": 64, "quad_pairs": 2, "split_pv": True, "sched_fence": True},
            {"key_chunk": 32, "quad_pairs": 3, "row_group": 4, "q_stages": 1, "kv_stages": 2, "b_stages": 2, "q_in_registers": False, "sched_fence": True},
            {"key_chunk": 64, "quad_pairs": 2, "split_pv_v2": True, "sched_fence": True},
            {"key_chunk": 64, "quad_pairs": 3, "split_pv_v2": True, "sched_fence": True},
            {"key_chunk": 64, "quad_pairs": 2, "row_group": 3, "q_stages": 1, "kv_stages": 3, "b_stages": 3, "bias_step_64": True, "q_in_registers": True, "split_pv_v2": True, "sched_fence": True},
            {"key_chunk": 64, "quad_pairs": 3, "row_group": 3, "q_stages": 1, "kv_stages": 3, "b_stages": 3, "bias_step_64": True, "q_in_registers": True, "split_pv_v2": True, "sched_fence": True},
            {"key_chunk": 32, "quad_pairs": 3, "q_stages": 1, "kv_stages": 3, "no_dep0": True, "dbl_s": True, "use_sum_mma": False, "interleave_quad": True},
            {"key_chunk": 64, "quad_pairs": 3, "split_pv": True, "use_sum_mma": False, "interleave_quad": True},
            {"key_chunk": 64, "quad_pairs": 3, "q_in_registers": False, "no_dep0": True, "use_sum_mma": False, "interleave_quad": True},
            {"key_chunk": 64, "quad_pairs": 2, "row_group": 3, "q_stages": 2, "kv_stages": 2, "b_stages": 2, "q_in_registers": True, "half_pp": 2},
            {"key_chunk": 64, "quad_pairs": 3, "row_group": 3, "q_stages": 2, "kv_stages": 2, "b_stages": 2, "q_in_registers": True, "half_pp": 2},
            {"key_chunk": 32, "quad_pairs": 3, "row_group": 4, "q_stages": 1, "kv_stages": 2, "b_stages": 2, "q_in_registers": True, "half_pp": 2},
            {"key_chunk": 32, "quad_pairs": 4, "row_group": 4, "q_stages": 1, "kv_stages": 2, "b_stages": 2, "q_in_registers": True, "half_pp": 2},
            {"key_chunk": 32, "quad_pairs": 3, "row_group": 4, "q_stages": 1, "kv_stages": 2, "b_stages": 2, "q_in_registers": False, "half_pp": 4},
            {"key_chunk": 32, "quad_pairs": 3, "row_group": 3, "q_stages": 2, "kv_stages": 2, "b_stages": 2, "q_in_registers": True, "half_pp": 4},
            {"key_chunk": 64, "quad_pairs": 2, "row_group": 3, "q_stages": 2, "kv_stages": 2, "b_stages": 2, "q_in_registers": True, "inplace_sp": True},
            {"key_chunk": 64, "quad_pairs": 3, "row_group": 3, "q_stages": 2, "kv_stages": 2, "b_stages": 2, "q_in_registers": True, "inplace_sp": True, "interleave_quad": True},
            {"key_chunk": 32, "quad_pairs": 3, "row_group": 4, "q_stages": 1, "kv_stages": 2, "b_stages": 2, "q_in_registers": True, "inplace_sp": True},
            {"key_chunk": 32, "quad_pairs": 3, "row_group": 3, "q_stages": 2, "kv_stages": 2, "b_stages": 2, "q_in_registers": True, "inplace_sp": True},
            {"key_chunk": 64, "quad_pairs": 2, "row_group": 2, "q_stages": 2, "kv_stages": 3, "b_stages": 3, "q_in_registers": True, "no_dep0": True, "split_q": True},
            {"key_chunk": 64, "quad_pairs": 3, "row_group": 2, "q_stages": 2, "kv_stages": 3, "b_stages": 3, "q_in_registers": True, "no_dep0": True, "dbl_s": True, "split_q": True},
            {"key_chunk": 32, "quad_pairs": 3, "row_group": 3, "q_stages": 2, "kv_stages": 2, "b_stages": 2, "q_in_registers": True, "split_q": True},
            {"key_chunk": 32, "quad_pairs": 3, "row_group": 3, "q_stages": 1, "kv_stages": 3, "b_stages": 2, "q_in_registers": True, "no_dep0": True, "split_q": True},
            {"key_chunk": 64, "quad_pairs": 1, "row_group": 2, "q_stages": 2, "kv_stages": 3, "b_stages": 3, "q_in_registers": True, "no_dep0": True, "split_q": True},
            {"key_chunk": 32, "quad_pairs": 2, "row_group": 3, "q_stages": 2, "kv_stages": 2, "b_stages": 2, "q_in_registers": False, "split_q": True},
            {"key_chunk": 64, "quad_pairs": 2, "row_group": 4, "q_stages": 1, "kv_stages": 2, "b_stages": 2, "q_in_registers": False, "split_pv": True},
            {"key_chunk": 64, "quad_pairs": 2, "row_group": 3, "q_stages": 2, "kv_stages": 2, "b_stages": 2, "q_in_registers": True, "split_pv_v2": True, "sched_fence": True, "pv_fp16_flush": 2},
            {"key_chunk": 32, "quad_pairs": 3, "row_group": 3, "q_stages": 1, "kv_stages": 3, "b_stages": 2, "q_in_registers": True, "no_dep0": True, "dbl_s": True, "pv_fp16_flush": 2},
            {"key_chunk": 64, "quad_pairs": 3, "row_group": 3, "q_stages": 1, "kv_stages": 3, "b_stages": 2, "bias_step_64": True, "q_in_registers": True, "no_dep0": True, "pv_fp16_flush": 2, "pv_smem_o": True},
            {"key_chunk": 64, "quad_pairs": 2, "row_group": 3, "q_stages": 1, "kv_stages": 3, "b_stages": 2, "bias_step_64": True, "q_in_registers": True, "no_dep0": True, "pv_fp16_flush": 1, "pv_smem_o": True},
            {"key_chunk": 32, "quad_pairs": 3, "row_group": 4, "q_stages": 1, "kv_stages": 2, "b_stages": 2, "bias_step_64": True, "q_in_registers": True, "no_dep0": True, "pv_fp16_flush": 2, "pv_smem_o": True},
            {"key_chunk": 64, "quad_pairs": 2, "row_group": 2, "q_stages": 2, "kv_stages": 3, "b_stages": 3, "bias_step_64": True, "q_in_registers": True, "no_dep0": True, "split_q": True, "pv_fp16_flush": 2, "pv_smem_o": True},
            {"key_chunk": 64, "quad_pairs": 2, "row_group": 2, "q_stages": 2, "kv_stages": 3, "b_stages": 3, "q_in_registers": True, "no_dep0": True, "split_q": True, "fast_desc": True, "pre_vmax": True},
            {"key_chunk": 128, "quad_pairs": 2, "row_group": 2, "q_stages": 2, "kv_stages": 3, "b_stages": 3, "q_in_registers": True, "no_dep0": True, "split_q": True, "fast_desc": True, "pre_vmax": True},
            {"key_chunk": 128, "quad_pairs": 3, "row_group": 2, "q_stages": 2, "kv_stages": 3, "b_stages": 3, "q_in_registers": True, "no_dep0": True, "split_q": True, "fast_desc": True, "pre_vmax": True},
            {"key_chunk": 64, "quad_pairs": 2, "row_group": 3, "q_stages": 2, "kv_stages": 2, "b_stages": 2, "q_in_registers": True, "split_pv_v2": True, "no_dep0": True, "fast_desc": True, "pre_vmax": True},
            {"key_chunk": 64, "quad_pairs": 3, "row_group": 3, "q_stages": 2, "kv_stages": 2, "b_stages": 2, "q_in_registers": True, "split_pv_v2": True, "no_dep0": True, "fast_desc": True, "pre_vmax": True},
            {"key_chunk": 64, "quad_pairs": 4, "row_group": 2, "q_stages": 2, "kv_stages": 3, "b_stages": 3, "q_in_registers": True, "no_dep0": True, "split_q": True, "fast_desc": True, "pre_vmax": True},
            {"key_chunk": 128, "quad_pairs": 2, "row_group": 2, "q_stages": 2, "kv_stages": 3, "b_stages": 3, "q_in_registers": True, "no_dep0": False, "split_q": True, "fast_desc": True, "pre_vmax": True},
            {"key_chunk": 64, "quad_pairs": 2, "row_group": 3, "q_stages": 2, "kv_stages": 2, "b_stages": 2, "q_in_registers": True, "split_pv_v2": True, "no_dep0": False, "sched_fence": False, "fast_desc": True, "pre_vmax": True},
            {"key_chunk": 64, "quad_pairs": 3, "row_group": 3, "q_stages": 2, "kv_stages": 2, "b_stages": 2, "q_in_registers": True, "split_pv_v2": True, "no_dep0": False, "sched_fence": False, "fast_desc": True, "pre_vmax": True},
            {"key_chunk": 32, "quad_pairs": 3, "row_group": 4, "q_stages": 1, "kv_stages": 2, "b_stages": 2, "q_in_registers": True, "fast_desc": True, "pre_vmax": True},
            {"key_chunk": 32, "quad_pairs": 2, "row_group": 4, "q_stages": 1, "kv_stages": 2, "b_stages": 2, "q_in_registers": True, "fast_desc": True, "pre_vmax": True},
        ):
            with pytest.raises(RuntimeError, match="CUDA"):
                triattn_cute.band_attention_fp16(empty16, empty16, empty16, staged, bits, empty16, scale=32 ** -0.5, **kw)

    src_text = cute_path.read_text()
    assert "shf.l.clamp.b32" in src_text
    assert "shl.b32 %s, %t, 10;" not in src_text

    # Guard Round 040/042/049 pipelining invariants: single kt loop, epilogue valid==0, release_read after wg(0).
    consume_src = src_text.split("def consume_fp16(")[1].split("class Fp16AccAttention:")[0]
    assert "if valid == 0:" not in consume_src
    assert consume_src.count("for kt in cutlass.range(") == 1
    assert "def warp_sched_fence(" in src_text
    assert "bar.warp.sync 0xffffffff" in src_text
    for release_prefix in consume_src.split("release_read(bars, b_empty_base")[:-1]:
        tail_after_wg1 = release_prefix.split("warpgroup.wait_group(1)")[-1]
        assert "warpgroup.wait_group(0)" in tail_after_wg1 or "if cutlass.const_expr(no_dep0):" in tail_after_wg1
    spv2_src = consume_src.split("if cutlass.const_expr(split_pv_v2):")[1].split("elif cutlass.const_expr(split_pv):")[0]
    for wg0_prefix in spv2_src.split("warpgroup.wait_group(0)")[:-1]:
        if "warpgroup.wait_group(1)" in wg0_prefix or "softmax_slow_sub_fp16(" in wg0_prefix:
            assert "warp_sched_fence(" in wg0_prefix
            assert wg0_prefix.rindex("warp_sched_fence(") > -1
    assert spv2_src.count("softmax_slow_sub_fp16(") == 4

    consume_sq_src = src_text.split("def consume_fp16_sq(")[1].split("def consume_fp16(")[0].rsplit("@cute.jit", 1)[0]
    sq_tree = ast.parse("def consume_fp16_sq(" + consume_sq_src)
    sq_names = {n.id for n in ast.walk(sq_tree) if isinstance(n, ast.Name)}
    assert "if valid == 0:" not in consume_sq_src
    assert consume_sq_src.count("for kt in cutlass.range(") == 1
    assert "neg_m_f32" not in sq_names
    import re
    load_bias_src = src_text.split("def load_bias_step_ring_fp16(")[1].split("def tree_max_row_fp16(")[0]
    assert not re.search(r"(?:%|//)\s*3\b", load_bias_src)
    assert not re.search(r"(?:%|//)\s*3\b", consume_sq_src)

    consume_ip_src = src_text.split("def consume_fp16_inplace(")[1].split("def consume_fp16_hpp(")[0].rsplit("@cute.jit", 1)[0]
    ip_tree = ast.parse("def consume_fp16_inplace(" + consume_ip_src)
    ip_names = {n.id for n in ast.walk(ip_tree) if isinstance(n, ast.Name)}
    assert "if valid == 0:" not in consume_ip_src
    assert consume_ip_src.count("for kt in cutlass.range(") == 1
    assert {"tOrP", "tOrP1", "neg_m_f32"}.isdisjoint(ip_names)
    assert "pv.partition_shape_A" not in consume_ip_src
    assert "warpgroup_any_ne(" in consume_ip_src
    assert "vote_any_sync" not in consume_ip_src
    for release_prefix in consume_ip_src.split("release_read(bars, b_empty_base")[:-1]:
        tail_after_wg1 = release_prefix.split("warpgroup.wait_group(1)")[-1]
        assert "warpgroup.wait_group(0)" in tail_after_wg1
    for ovf_prefix in consume_ip_src.split("if ovf != 0:")[:-1]:
        after_wg1 = ovf_prefix.split("warpgroup.wait_group(1)")[-1]
        assert "warpgroup_any_ne(" in after_wg1
        assert "warpgroup.wait_group(0)" in after_wg1
        assert after_wg1.index("warpgroup_any_ne(") < after_wg1.index("warpgroup.wait_group(0)")
    for slow_prefix in consume_ip_src.split("softmax_slow_inplace_fp16(")[:-1]:
        slow_block = slow_prefix.split("if ovf != 0:")[-1]
        assert "issue_qk_chunk(qk_mma," in slow_block
        assert "warpgroup.wait_group(0)" in slow_block

    consume_hpp_src = src_text.split("def consume_fp16_hpp(")[1].split("def consume_fp16_sq(")[0]
    assert "if valid == 0:" not in consume_hpp_src
    assert consume_hpp_src.count("for kt in cutlass.range(") == 1
    assert "def _hpp4_steady_u(" in src_text


@pytest.mark.cuda
@pytest.mark.parametrize("n", (65, 193, 513))
@pytest.mark.parametrize(
    ("key_chunk", "row_group", "q_stages", "q_in_registers", "half_pp"),
    (
        (32, 4, 1, True, 2),
        (64, 3, 2, True, 2),
        (32, 3, 2, True, 4),
        (32, 4, 1, False, 4),
    ),
)
def test_fp16_half_pp_matches_reference_sm90(n, key_chunk, row_group, q_stages, q_in_registers, half_pp):
    """SM90 CUDA check for H-PP2 and H-PP4 at small (n=65 -> n_kt=1), tail, and multi-tile sizes."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper SM90 CUDA GPU")
    g = torch.Generator().manual_seed(4700 + n + key_chunk + half_pp + row_group)
    band, heads = 4, 4
    valid_n = max(1, n - 7)
    q = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    k = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    v = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    bias = torch.randn((heads, n, n), generator=g, dtype=torch.bfloat16).cuda()
    seq_valid = torch.arange(n, device="cuda") < valid_n
    row_valid = torch.arange(band, device="cuda") < band - 1
    key_mask = row_valid[:, None] & seq_valid[None, :]
    full_mask = seq_valid[:, None] & seq_valid[None, :]
    scale = 32 ** -0.5

    call = triattn_cute.stage_call_fp16(bias, scale, full_mask, backend="triton")
    bits = triattn_cute.row_flags(key_mask)
    qf, kf, vf = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
    out = torch.empty_like(vf)
    res = triattn_cute.band_attention_fp16(
        qf, kf, vf, call["staged"], bits, out, scale=scale,
        key_chunk=key_chunk, quad_pairs=3 if key_chunk == 32 else 2,
        row_group=row_group, q_stages=q_stages, kv_stages=2, b_stages=2,
        q_in_registers=q_in_registers, half_pp=half_pp,
    )
    torch.cuda.synchronize()
    assert int(res["status"].item()) == 0
    assert res["timeouts"].sum().item() == 0
    unstaged = triattn_cute.unstage_bias_fp16(call["staged"], n)
    want = triattn_cute.reference_fp16_attention(qf, kf, vf, unstaged, key_mask, scale=scale, key_chunk=key_chunk)
    diff = (out.float() - want.float())[row_valid[:, None, None, None] & seq_valid[None, None, :, None]].abs()
    assert torch.isfinite(out).all()
    assert (out[-1] == 0).all()
    assert float(diff.mean()) < 0.002
    assert float(diff.max()) < 0.025


@pytest.mark.cuda
@pytest.mark.parametrize("n", (65, 193, 513))
@pytest.mark.parametrize(
    ("key_chunk", "quad_pairs", "row_group", "q_stages", "q_in_registers", "interleave_quad"),
    (
        (32, 3, 4, 1, True, False),
        (32, 3, 4, 1, False, False),
        (64, 2, 3, 2, True, False),
        (32, 3, 3, 2, True, False),
    ),
)
def test_fp16_inplace_sp_matches_reference_sm90(
    n, key_chunk, quad_pairs, row_group, q_stages, q_in_registers, interleave_quad,
):
    """SM90 CUDA check for inplace_sp across k32/k64, RG=4/RG=3 RS-Q/SS-Q, and single-warp divergent spikes."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper SM90 CUDA GPU")
    g = torch.Generator().manual_seed(4800 + n + key_chunk + row_group + quad_pairs + int(q_in_registers))
    band, heads = 4, 4
    valid_n = max(1, n - 7)
    q = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    k = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    v = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    bias = torch.randn((heads, n, n), generator=g, dtype=torch.bfloat16).cuda()
    # Force late-key score growth on warp 0 rows only (warps 1..3 non-overflowing) to test warpgroup bar.red.or.
    if n >= 193:
        bias[:, 0:4, 128:] += 24.0
    seq_valid = torch.arange(n, device="cuda") < valid_n
    row_valid = torch.arange(band, device="cuda") < band - 1
    key_mask = row_valid[:, None] & seq_valid[None, :]
    full_mask = seq_valid[:, None] & seq_valid[None, :]
    scale = 32 ** -0.5

    call = triattn_cute.stage_call_fp16(bias, scale, full_mask, backend="triton")
    bits = triattn_cute.row_flags(key_mask)
    qf, kf, vf = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
    out = torch.empty_like(vf)
    res = triattn_cute.band_attention_fp16(
        qf, kf, vf, call["staged"], bits, out, scale=scale,
        key_chunk=key_chunk, quad_pairs=quad_pairs, row_group=row_group,
        q_stages=q_stages, kv_stages=2, b_stages=2, q_in_registers=q_in_registers,
        inplace_sp=True, interleave_quad=interleave_quad,
    )
    torch.cuda.synchronize()
    assert int(res["status"].item()) == 0
    assert res["timeouts"].sum().item() == 0
    unstaged = triattn_cute.unstage_bias_fp16(call["staged"], n)
    want = triattn_cute.reference_fp16_attention(qf, kf, vf, unstaged, key_mask, scale=scale, key_chunk=key_chunk)
    diff = (out.float() - want.float())[row_valid[:, None, None, None] & seq_valid[None, None, :, None]].abs()
    assert torch.isfinite(out).all()
    assert (out[-1] == 0).all()
    assert float(diff.mean()) < 0.002
    assert float(diff.max()) < 0.025


@pytest.mark.cuda
@pytest.mark.parametrize("n", (65, 193, 513))
@pytest.mark.parametrize(
    ("key_chunk", "quad_pairs", "row_group", "q_stages", "kv_stages", "b_stages", "q_in_registers",
     "split_pv", "split_pv_v2", "sched_fence", "bias_step_64"),
    (
        (64, 2, 3, 2, 2, 2, True, True, False, True, False),
        (32, 3, 4, 1, 2, 2, False, False, False, True, False),
        (64, 2, 3, 2, 2, 2, True, False, True, True, False),
        (64, 2, 3, 1, 3, 3, True, False, True, True, True),
    ),
)
def test_fp16_split_pv_v2_matches_reference_sm90(
    n, key_chunk, quad_pairs, row_group, q_stages, kv_stages, b_stages, q_in_registers,
    split_pv, split_pv_v2, sched_fence, bias_step_64,
):
    """SM90 CUDA check for split_pv_v2, sched_fence, and kv3+b3_64 across sub=0/sub=1 late spikes."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper SM90 CUDA GPU")
    g = torch.Generator().manual_seed(4900 + n + key_chunk + row_group + int(split_pv_v2) + int(bias_step_64))
    band, heads = 4, 4
    valid_n = max(1, n - 7)
    q = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    k = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    v = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    bias = torch.randn((heads, n, n), generator=g, dtype=torch.bfloat16).cuda()
    # Force late-key score growth on BOTH sub=0 (128..160) and sub=1 (160..192) on selected rows.
    if n >= 193:
        bias[:, 0:4, 128:160] += 24.0
        bias[:, 4:8, 160:min(192, n)] += 26.0
    seq_valid = torch.arange(n, device="cuda") < valid_n
    row_valid = torch.arange(band, device="cuda") < band - 1
    key_mask = row_valid[:, None] & seq_valid[None, :]
    full_mask = seq_valid[:, None] & seq_valid[None, :]
    scale = 32 ** -0.5

    call = triattn_cute.stage_call_fp16(bias, scale, full_mask, backend="triton")
    bits = triattn_cute.row_flags(key_mask)
    qf, kf, vf = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
    out = torch.empty_like(vf)
    res = triattn_cute.band_attention_fp16(
        qf, kf, vf, call["staged"], bits, out, scale=scale,
        key_chunk=key_chunk, quad_pairs=quad_pairs, row_group=row_group,
        q_stages=q_stages, kv_stages=kv_stages, b_stages=b_stages, q_in_registers=q_in_registers,
        split_pv=split_pv, split_pv_v2=split_pv_v2, sched_fence=sched_fence, bias_step_64=bias_step_64,
    )
    torch.cuda.synchronize()
    assert int(res["status"].item()) == 0
    assert res["timeouts"].sum().item() == 0
    unstaged = triattn_cute.unstage_bias_fp16(call["staged"], n)
    want = triattn_cute.reference_fp16_attention(qf, kf, vf, unstaged, key_mask, scale=scale, key_chunk=key_chunk)
    diff = (out.float() - want.float())[row_valid[:, None, None, None] & seq_valid[None, None, :, None]].abs()
    assert torch.isfinite(out).all()
    assert (out[-1] == 0).all()
    assert float(diff.mean()) < 0.002
    assert float(diff.max()) < 0.025


@pytest.mark.cuda
@pytest.mark.parametrize("n", (65, 193, 513))
@pytest.mark.parametrize(
    ("key_chunk", "quad_pairs", "row_group", "q_stages", "kv_stages", "b_stages", "q_in_registers", "no_dep0", "dbl_s"),
    (
        (64, 1, 2, 2, 3, 3, True, True, False),
        (64, 2, 2, 2, 3, 3, True, True, False),
        (64, 3, 2, 2, 3, 3, True, True, True),
        (32, 3, 3, 2, 2, 2, True, False, False),
        (32, 3, 3, 1, 3, 2, True, True, False),
        (32, 2, 3, 2, 2, 2, False, False, False),
    ),
)
def test_fp16_split_q_matches_reference_sm90(
    n, key_chunk, quad_pairs, row_group, q_stages, kv_stages, b_stages, q_in_registers, no_dep0, dbl_s,
):
    """SM90 CUDA check for 64-row split-Q consumer (sq4 hyb1/2/ds & sq6 RS-Q/SS-Q) across late bias spikes."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper SM90 CUDA GPU")
    g = torch.Generator().manual_seed(
        5000 + n + key_chunk + quad_pairs + row_group + int(q_in_registers) + int(dbl_s) + int(no_dep0)
    )
    band, heads = 5, 4
    valid_n = max(1, n - 7)
    q = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    k = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    v = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    bias = torch.randn((heads, n, n), generator=g, dtype=torch.bfloat16).cuda()
    if n >= 193:
        bias[:, 10:14, 128:160] += 24.0
        bias[:, 72:76, 160:min(192, n)] += 26.0
    seq_valid = torch.arange(n, device="cuda") < valid_n
    row_valid = torch.arange(band, device="cuda") < band - 1
    key_mask = row_valid[:, None] & seq_valid[None, :]
    full_mask = seq_valid[:, None] & seq_valid[None, :]
    scale = 32 ** -0.5

    call = triattn_cute.stage_call_fp16(bias, scale, full_mask, backend="triton")
    bits = triattn_cute.row_flags(key_mask)
    qf, kf, vf = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
    out = torch.empty_like(vf)
    res = triattn_cute.band_attention_fp16(
        qf, kf, vf, call["staged"], bits, out, scale=scale,
        key_chunk=key_chunk, quad_pairs=quad_pairs, row_group=row_group,
        q_stages=q_stages, kv_stages=kv_stages, b_stages=b_stages, q_in_registers=q_in_registers,
        no_dep0=no_dep0, dbl_s=dbl_s, split_q=True,
    )
    torch.cuda.synchronize()
    assert int(res["status"].item()) == 0
    assert res["timeouts"].sum().item() == 0
    unstaged = triattn_cute.unstage_bias_fp16(call["staged"], n)
    want = triattn_cute.reference_fp16_attention(qf, kf, vf, unstaged, key_mask, scale=scale, key_chunk=key_chunk)
    diff = (out.float() - want.float())[row_valid[:, None, None, None] & seq_valid[None, None, :, None]].abs()
    assert torch.isfinite(out).all()
    assert (out[-1] == 0).all()
    assert float(diff.mean()) < 0.002
    assert float(diff.max()) < 0.025


@pytest.mark.cuda
@pytest.mark.parametrize("n", (65, 193, 513))
@pytest.mark.parametrize(
    ("key_chunk", "quad_pairs", "row_group", "q_stages", "kv_stages", "b_stages", "bias_step_64",
     "no_dep0", "dbl_s", "split_pv_v2", "sched_fence", "split_q", "pv_fp16_flush", "pv_smem_o"),
    (
        (64, 2, 3, 2, 2, 2, False, False, False, True, True, False, 2, False),
        (32, 3, 3, 1, 3, 2, False, True, True, False, False, False, 2, False),
        (64, 3, 3, 1, 3, 2, True, True, False, False, False, False, 2, True),
        (64, 2, 3, 1, 3, 2, True, True, False, False, False, False, 1, True),
        (32, 3, 4, 1, 2, 2, True, True, False, False, False, False, 2, True),
        (64, 2, 2, 2, 3, 3, True, True, False, False, False, True, 2, True),
    ),
)
def test_fp16_pv_flush_matches_reference_sm90(
    n, key_chunk, quad_pairs, row_group, q_stages, kv_stages, b_stages, bias_step_64,
    no_dep0, dbl_s, split_pv_v2, sched_fence, split_q, pv_fp16_flush, pv_smem_o,
):
    """SM90 CUDA check for periodic FP32-flushed FP16-acc PV across k32/k64, reg/SMEM sO_f32, RG=3/RG=4/sq4."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper SM90 CUDA GPU")
    g = torch.Generator().manual_seed(
        5300 + n + key_chunk + row_group + pv_fp16_flush + int(pv_smem_o) + int(split_q)
    )
    band, heads = 5, 4
    valid_n = max(1, n - 7)
    q = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    k = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    v = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    bias = torch.randn((heads, n, n), generator=g, dtype=torch.bfloat16).cuda()
    if n >= 193:
        bias[:, 10:14, 128:160] += 24.0
        bias[:, 72:76, 160:min(192, n)] += 26.0
    seq_valid = torch.arange(n, device="cuda") < valid_n
    row_valid = torch.arange(band, device="cuda") < band - 1
    key_mask = row_valid[:, None] & seq_valid[None, :]
    full_mask = seq_valid[:, None] & seq_valid[None, :]
    scale = 32 ** -0.5

    call = triattn_cute.stage_call_fp16(bias, scale, full_mask, backend="triton")
    bits = triattn_cute.row_flags(key_mask)
    qf, kf, vf = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
    out = torch.empty_like(vf)
    res = triattn_cute.band_attention_fp16(
        qf, kf, vf, call["staged"], bits, out, scale=scale,
        key_chunk=key_chunk, quad_pairs=quad_pairs, row_group=row_group,
        q_stages=q_stages, kv_stages=kv_stages, b_stages=b_stages, q_in_registers=True,
        no_dep0=no_dep0, dbl_s=dbl_s, split_pv_v2=split_pv_v2, sched_fence=sched_fence,
        bias_step_64=bias_step_64, split_q=split_q, pv_fp16_flush=pv_fp16_flush, pv_smem_o=pv_smem_o,
    )
    torch.cuda.synchronize()
    assert int(res["status"].item()) == 0
    assert res["timeouts"].sum().item() == 0
    unstaged = triattn_cute.unstage_bias_fp16(call["staged"], n)
    want = triattn_cute.reference_fp16_attention(qf, kf, vf, unstaged, key_mask, scale=scale, key_chunk=key_chunk)
    diff = (out.float() - want.float())[row_valid[:, None, None, None] & seq_valid[None, None, :, None]].abs()
    assert torch.isfinite(out).all()
    assert (out[-1] == 0).all()
    assert float(diff.mean()) < 0.005
    assert float(diff.max()) < 0.03


def test_fp16_sum_mma_preserves_ones_n8_unit_mode():
    """Guard against ONES_N8 partition_shape_C dropping the size-1 value mode ((2, 2, ONES_N8 // 8))."""
    from pathlib import Path

    cute_path = Path(__file__).resolve().parents[3] / "src" / "kernels" / "_triattn_sm90_fp16_cute.py"
    src_text = cute_path.read_text()
    assert "partition_shape_C((SM90_QUERY_TILE, ONES_N8))" not in src_text
    assert "partition_shape_C((64, ONES_N8))" not in src_text
    assert src_text.count("((2, 2, ONES_N8 // 8), SM90_QUERY_TILE // 64, 1)") >= 2
    assert src_text.count("((2, 2, ONES_N8 // 8), 1, 1)") >= 2


@pytest.mark.cuda
@pytest.mark.parametrize("n", (65, 193, 513))
@pytest.mark.parametrize(
    ("key_chunk", "quad_pairs", "row_group", "q_stages", "kv_stages", "b_stages", "split_pv_v2", "no_dep0", "split_q"),
    (
        (64, 2, 2, 2, 3, 3, False, True, True),
        (128, 3, 2, 2, 3, 3, False, True, True),
        (64, 2, 3, 2, 2, 2, True, True, False),
    ),
)
def test_fp16_round054_fast_desc_k128_spv2_sm90(
    n, key_chunk, quad_pairs, row_group, q_stages, kv_stages, b_stages, split_pv_v2, no_dep0, split_q,
):
    """SM90 CUDA parity check for Round 054 fast_desc + pre_vmax + sq4-k128 + spv2-nd0."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper SM90 CUDA GPU")
    g = torch.Generator().manual_seed(5400 + n + key_chunk + int(split_pv_v2) + int(split_q))
    band, heads = 5, 4
    valid_n = max(1, n - 7)
    q = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    k = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    v = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    bias = torch.randn((heads, n, n), generator=g, dtype=torch.bfloat16).cuda()
    if n >= 193:
        bias[:, 10:14, 128:160] += 24.0
        bias[:, 72:76, 160:min(192, n)] += 26.0
    seq_valid = torch.arange(n, device="cuda") < valid_n
    row_valid = torch.arange(band, device="cuda") < band - 1
    key_mask = row_valid[:, None] & seq_valid[None, :]
    full_mask = seq_valid[:, None] & seq_valid[None, :]
    scale = 32 ** -0.5

    call = triattn_cute.stage_call_fp16(bias, scale, full_mask, backend="triton")
    bits = triattn_cute.row_flags(key_mask)
    qf, kf, vf = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
    out = torch.empty_like(vf)
    res = triattn_cute.band_attention_fp16(
        qf, kf, vf, call["staged"], bits, out, scale=scale,
        key_chunk=key_chunk, quad_pairs=quad_pairs, row_group=row_group,
        q_stages=q_stages, kv_stages=kv_stages, b_stages=b_stages, q_in_registers=True,
        split_pv_v2=split_pv_v2, no_dep0=no_dep0, split_q=split_q, fast_desc=True, pre_vmax=True,
    )
    torch.cuda.synchronize()
    assert int(res["status"].item()) == 0
    assert res["timeouts"].sum().item() == 0
    unstaged = triattn_cute.unstage_bias_fp16(call["staged"], n)
    want = triattn_cute.reference_fp16_attention(qf, kf, vf, unstaged, key_mask, scale=scale, key_chunk=key_chunk)
    diff = (out.float() - want.float())[row_valid[:, None, None, None] & seq_valid[None, None, :, None]].abs()
    assert torch.isfinite(out).all()
    assert (out[-1] == 0).all()
    assert float(diff.mean()) < 0.002
    assert float(diff.max()) < 0.025


def _exp2_quad_9op_fp16(z_f16: torch.Tensor) -> torch.Tensor:
    """Bit-exact PyTorch model of 9-op exp2_quad_9op_fp16x2 (hmax.f16x2 >= -15, 1039 shift, deg-2, mul 2^fl)."""
    zc = torch.maximum(z_f16, torch.tensor(-15.0, dtype=torch.float16, device=z_f16.device)).to(torch.float16)
    c_1039 = torch.tensor(1039.0, dtype=torch.float16, device=z_f16.device)
    c_m1039 = torch.tensor(-1039.0, dtype=torch.float16, device=z_f16.device)
    c2 = torch.tensor(0.239990234375, dtype=torch.float16, device=z_f16.device)
    c1 = torch.tensor(0.703125, dtype=torch.float16, device=z_f16.device)
    c_one = torch.tensor(1.0, dtype=torch.float16, device=z_f16.device)

    t = (zc + c_1039).to(torch.float16)
    fl = (t + c_m1039).to(torch.float16)
    f = (zc - fl).to(torch.float16)
    p = (c2 * f + c1).to(torch.float16)
    p = (p * f + c_one).to(torch.float16)
    t_u16 = t.view(torch.uint16).to(torch.int32)
    s_u16 = ((t_u16 << 10) & 0x7C00).to(torch.uint16).view(torch.float16)
    return (p.float() * s_u16.float()).to(torch.float16)


def test_exp2_quad_iadd3_packed_bitwise_identity():
    """Verify packed 32-bit IADD3 (p + s + 0xC3FFC400) equals exact 9-op exp2_quad for all z<=15 FP16 pairs."""
    u16_all = torch.arange(65536, dtype=torch.int32).to(torch.uint16)
    f16_all = u16_all.view(torch.float16)
    finite_le15 = (~torch.isnan(f16_all)) & (f16_all.float() <= 15.0)
    z_ok = f16_all[finite_le15]
    idx_rev = torch.flip(torch.arange(z_ok.numel()), dims=(0,))
    z0 = torch.cat([z_ok, z_ok])
    z1 = torch.cat([z_ok, z_ok[idx_rev]])

    def eval_iadd3_pair(x0: torch.Tensor, x1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        zc0 = torch.maximum(x0, torch.tensor(-15.0, dtype=torch.float16)).to(torch.float16)
        zc1 = torch.maximum(x1, torch.tensor(-15.0, dtype=torch.float16)).to(torch.float16)
        c1039 = torch.tensor(1039.0, dtype=torch.float16)
        cm1039 = torch.tensor(-1039.0, dtype=torch.float16)
        t0, t1 = (zc0 + c1039).to(torch.float16), (zc1 + c1039).to(torch.float16)
        fl0, fl1 = (t0 + cm1039).to(torch.float16), (t1 + cm1039).to(torch.float16)
        f0, f1 = (zc0 - fl0).to(torch.float16), (zc1 - fl1).to(torch.float16)
        c2, c1, cone = torch.tensor(0.239990234375, dtype=torch.float16), torch.tensor(0.703125, dtype=torch.float16), torch.tensor(1.0, dtype=torch.float16)
        p0 = ((c2 * f0 + c1).to(torch.float16) * f0 + cone).to(torch.float16)
        p1 = ((c2 * f1 + c1).to(torch.float16) * f1 + cone).to(torch.float16)
        s0 = (t0.view(torch.uint16).to(torch.int64) << 10) & 0x7C00
        s1 = (t1.view(torch.uint16).to(torch.int64) << 10) & 0x7C00
        p32 = (p0.view(torch.uint16).to(torch.int64) & 0xFFFF) | ((p1.view(torch.uint16).to(torch.int64) & 0xFFFF) << 16)
        s32 = s0 | (s1 << 16)
        out32 = (p32 + s32 + 0xC3FFC400) & 0xFFFFFFFF
        return (out32 & 0xFFFF).to(torch.int32), ((out32 >> 16) & 0xFFFF).to(torch.int32)

    o0, o1 = eval_iadd3_pair(z0, z1)
    w0 = _exp2_quad_9op_fp16(z0).view(torch.uint16).to(torch.int32)
    w1 = _exp2_quad_9op_fp16(z1).view(torch.uint16).to(torch.int32)
    # Normal range (z >= -14) and zeroed range (z <= -15) are bit-identical across all 512x512 lane pairs.
    z0f, z1f = z0.float(), z1.float()
    pair_norm = ((z0f >= -14.0) | (z0f <= -15.0)) & ((z1f >= -14.0) | (z1f <= -15.0))
    assert torch.equal(o0[pair_norm], w0[pair_norm])
    assert torch.equal(o1[pair_norm], w1[pair_norm])
    # Subnormal tail (-15 < z < -14) matches 2^z within 4e-5 with zero cross-lane carry leakage.
    o0_f = o0.to(torch.uint16).view(torch.float16).float()
    o1_f = o1.to(torch.uint16).view(torch.float16).float()
    assert float((o0_f - w0.to(torch.uint16).view(torch.float16).float()).abs().max()) < 4e-5
    assert float((o1_f - w1.to(torch.uint16).view(torch.float16).float()).abs().max()) < 4e-5


@pytest.mark.cuda
@pytest.mark.parametrize("n", (65, 193, 513))
@pytest.mark.parametrize(
    ("quad_iadd3", "opt_loop", "ping_pong", "preload_c1_bias"),
    (
        (True, False, False, False),
        (True, True, False, False),
        (True, True, True, False),
        (True, True, False, True),
    ),
)
def test_fp16_round057_iadd3_opt_ping_pong_sm90(n, quad_iadd3, opt_loop, ping_pong, preload_c1_bias):
    """SM90 CUDA parity check for Round 057 quad_iadd3, opt_loop, ping_pong, and preload_c1_bias."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper SM90 CUDA GPU")
    g = torch.Generator().manual_seed(5700 + n + int(opt_loop) + 2 * int(ping_pong) + 4 * int(preload_c1_bias))
    band, heads = 4, 4
    valid_n = max(1, n - 5)
    q = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    k = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    v = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    bias = torch.randn((heads, n, n), generator=g, dtype=torch.bfloat16).cuda()
    if n >= 193:
        bias[:, 10:14, 128:160] += 24.0
    seq_valid = torch.arange(n, device="cuda") < valid_n
    row_valid = torch.arange(band, device="cuda") < band - 1
    key_mask = row_valid[:, None] & seq_valid[None, :]
    full_mask = seq_valid[:, None] & seq_valid[None, :]
    scale = 32 ** -0.5

    call = triattn_cute.stage_call_fp16(bias, scale, full_mask, backend="triton")
    bits = triattn_cute.row_flags(key_mask)
    qf, kf, vf = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
    out = torch.empty_like(vf)
    res = triattn_cute.band_attention_fp16(
        qf, kf, vf, call["staged"], bits, out, scale=scale,
        key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True,
        no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True,
        quad_iadd3=quad_iadd3, opt_loop=opt_loop, ping_pong=ping_pong, preload_c1_bias=preload_c1_bias,
    )
    torch.cuda.synchronize()
    assert int(res["status"].item()) == 0
    assert res["timeouts"].sum().item() == 0
    unstaged = triattn_cute.unstage_bias_fp16(call["staged"], n)
    want = triattn_cute.reference_fp16_attention(qf, kf, vf, unstaged, key_mask, scale=scale, key_chunk=64)
    diff = (out.float() - want.float())[row_valid[:, None, None, None] & seq_valid[None, None, :, None]].abs()
    assert torch.isfinite(out).all()
    assert (out[-1] == 0).all()
    assert float(diff.mean()) < 0.002
    assert float(diff.max()) < 0.025


@pytest.mark.cuda
@pytest.mark.parametrize("n", (65, 193, 513))
@pytest.mark.parametrize(
    ("quad_pairs", "opt_loop", "interleave_quad", "preload_c1_bias", "preload_all_bias"),
    (
        (3, True, False, False, False),
        (3, True, True, False, False),
        (3, True, False, True, False),
        (3, True, True, True, False),
        (3, True, False, False, True),
        (2, True, False, False, True),
    ),
)
def test_fp16_round058_inplace_preload_sm90(n, quad_pairs, opt_loop, interleave_quad, preload_c1_bias, preload_all_bias):
    """SM90 CUDA parity check for Round 058 pure opt_loop, lockstep exp2_inplace, and c=0/1 preload overlap."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper SM90 CUDA GPU")
    g = torch.Generator().manual_seed(
        5800 + n + 7 * quad_pairs + 2 * int(interleave_quad) + 4 * int(preload_c1_bias) + 8 * int(preload_all_bias)
    )
    band, heads = 4, 4
    valid_n = max(1, n - 5)
    q = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    k = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    v = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    bias = torch.randn((heads, n, n), generator=g, dtype=torch.bfloat16).cuda()
    if n >= 193:
        bias[:, 10:14, 128:160] += 24.0
    if n >= 256:
        bias[:, 18:22, 192:224] += 28.0
    seq_valid = torch.arange(n, device="cuda") < valid_n
    row_valid = torch.arange(band, device="cuda") < band - 1
    key_mask = row_valid[:, None] & seq_valid[None, :]
    full_mask = seq_valid[:, None] & seq_valid[None, :]
    scale = 32 ** -0.5

    call = triattn_cute.stage_call_fp16(bias, scale, full_mask, backend="triton")
    bits = triattn_cute.row_flags(key_mask)
    qf, kf, vf = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
    out = torch.empty_like(vf)
    res = triattn_cute.band_attention_fp16(
        qf, kf, vf, call["staged"], bits, out, scale=scale,
        key_chunk=64, quad_pairs=quad_pairs, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True,
        no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True,
        interleave_quad=interleave_quad, opt_loop=opt_loop,
        preload_c1_bias=preload_c1_bias, preload_all_bias=preload_all_bias,
    )
    torch.cuda.synchronize()
    assert int(res["status"].item()) == 0
    assert res["timeouts"].sum().item() == 0
    unstaged = triattn_cute.unstage_bias_fp16(call["staged"], n)
    want = triattn_cute.reference_fp16_attention(qf, kf, vf, unstaged, key_mask, scale=scale, key_chunk=64)
    diff = (out.float() - want.float())[row_valid[:, None, None, None] & seq_valid[None, None, :, None]].abs()
    assert torch.isfinite(out).all()
    assert (out[-1] == 0).all()
    assert float(diff.mean()) < 0.002
    assert float(diff.max()) < 0.025


@pytest.mark.cuda
@pytest.mark.parametrize("n", (65, 193, 513))
@pytest.mark.parametrize(
    ("quad_pairs", "early_trywait", "preload_c0_mid", "lo32_loop", "quad_iadd3_imm", "init_stagger"),
    (
        (2, False, False, False, False, False),
        (3, True, False, False, False, False),
        (3, False, True, False, False, False),
        (3, False, False, True, False, False),
        (3, False, False, False, True, False),
        (3, False, False, False, False, True),
    ),
)
def test_fp16_round059_stagger_lo32_sm90(
    n, quad_pairs, early_trywait, preload_c0_mid, lo32_loop, quad_iadd3_imm, init_stagger,
):
    """SM90 CUDA parity check for Round 059 trywait, preload_c0_mid, lo32_loop, quad_iadd3_imm, and init_stagger."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper SM90 CUDA GPU")
    g = torch.Generator().manual_seed(
        5900 + n + 7 * quad_pairs + int(early_trywait) + 2 * int(preload_c0_mid)
        + 4 * int(lo32_loop) + 8 * int(quad_iadd3_imm) + 16 * int(init_stagger)
    )
    band, heads = 4, 4
    valid_n = max(1, n - 5)
    q = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    k = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    v = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    bias = torch.randn((heads, n, n), generator=g, dtype=torch.bfloat16).cuda()
    if n >= 193:
        bias[:, 10:14, 128:160] += 24.0
    if n >= 256:
        bias[:, 18:22, 192:224] += 28.0
    seq_valid = torch.arange(n, device="cuda") < valid_n
    row_valid = torch.arange(band, device="cuda") < band - 1
    key_mask = row_valid[:, None] & seq_valid[None, :]
    full_mask = seq_valid[:, None] & seq_valid[None, :]
    scale = 32 ** -0.5

    call = triattn_cute.stage_call_fp16(bias, scale, full_mask, backend="triton")
    bits = triattn_cute.row_flags(key_mask)
    qf, kf, vf = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
    out = torch.empty_like(vf)
    res = triattn_cute.band_attention_fp16(
        qf, kf, vf, call["staged"], bits, out, scale=scale,
        key_chunk=64, quad_pairs=quad_pairs, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True,
        no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True,
        early_trywait=early_trywait, preload_c0_mid=preload_c0_mid, lo32_loop=lo32_loop,
        quad_iadd3_imm=quad_iadd3_imm, init_stagger=init_stagger,
    )
    torch.cuda.synchronize()
    assert int(res["status"].item()) == 0
    assert res["timeouts"].sum().item() == 0
    unstaged = triattn_cute.unstage_bias_fp16(call["staged"], n)
    want = triattn_cute.reference_fp16_attention(qf, kf, vf, unstaged, key_mask, scale=scale, key_chunk=64)
    diff = (out.float() - want.float())[row_valid[:, None, None, None] & seq_valid[None, None, :, None]].abs()
    assert torch.isfinite(out).all()
    assert (out[-1] == 0).all()
    assert float(diff.mean()) < 0.002
    assert float(diff.max()) < 0.025


@pytest.mark.cuda
@pytest.mark.parametrize("n", (65, 193, 513))
@pytest.mark.parametrize("band", (4, 7))
@pytest.mark.parametrize(
    ("kv_stages", "b_stages", "early_b_rel", "cluster_m"),
    (
        (3, 3, True, 1),
        (4, 2, True, 1),
        (3, 3, True, 2),
        (4, 2, True, 2),
        (3, 3, True, 4),
        (4, 2, True, 4),
    ),
)
def test_fp16_round061_ebr_kv4b2_cluster_sm90(n, band, kv_stages, b_stages, early_b_rel, cluster_m):
    """SM90 CUDA parity check for early_b_rel, q2kv4b2, and cluster_m in {2, 4} including non-multiple band."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper SM90 CUDA GPU")
    g = torch.Generator().manual_seed(6100 + n + 31 * band + kv_stages + 10 * cluster_m)
    heads = 4
    valid_n = max(1, n - 5)
    q = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    k = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    v = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    bias = torch.randn((heads, n, n), generator=g, dtype=torch.bfloat16).cuda()
    if n >= 193:
        bias[:, 10:14, 128:160] += 24.0
    if n >= 256:
        bias[:, 18:22, 192:224] += 28.0
    seq_valid = torch.arange(n, device="cuda") < valid_n
    row_valid = torch.arange(band, device="cuda") < band - 1
    key_mask = row_valid[:, None] & seq_valid[None, :]
    full_mask = seq_valid[:, None] & seq_valid[None, :]
    scale = 32 ** -0.5

    call = triattn_cute.stage_call_fp16(bias, scale, full_mask, backend="triton")
    bits = triattn_cute.row_flags(key_mask)
    qf, kf, vf = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
    out = torch.empty_like(vf)
    res = triattn_cute.band_attention_fp16(
        qf, kf, vf, call["staged"], bits, out, scale=scale,
        key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=kv_stages, b_stages=b_stages,
        q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True,
        opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=early_b_rel, cluster_m=cluster_m,
    )
    torch.cuda.synchronize()
    assert int(res["status"].item()) == 0
    assert res["timeouts"].sum().item() == 0
    unstaged = triattn_cute.unstage_bias_fp16(call["staged"], n)
    want = triattn_cute.reference_fp16_attention(qf, kf, vf, unstaged, key_mask, scale=scale, key_chunk=64)
    diff = (out.float() - want.float())[row_valid[:, None, None, None] & seq_valid[None, None, :, None]].abs()
    assert torch.isfinite(out).all()
    assert (out[-1] == 0).all()
    assert float(diff.mean()) < 0.002
    assert float(diff.max()) < 0.025


@pytest.mark.cuda
@pytest.mark.parametrize(("cluster_m", "max_clusters"), ((2, 56), (4, 21)))
def test_fp16_round062_max_clusters_sm90(cluster_m, max_clusters):
    """SM90 CUDA check verifying runtime max_clusters sizing on c2 and c4."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper SM90 CUDA GPU")
    n, band, heads = 193, 37, 4
    g = torch.Generator().manual_seed(6200 + 17 * cluster_m + max_clusters)
    valid_n = n - 5
    q = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    k = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    v = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    bias = torch.randn((heads, n, n), generator=g, dtype=torch.bfloat16).cuda()
    bias[:, 10:14, 128:160] += 24.0
    seq_valid = torch.arange(n, device="cuda") < valid_n
    row_valid = torch.arange(band, device="cuda") < band - 2
    key_mask = row_valid[:, None] & seq_valid[None, :]
    full_mask = seq_valid[:, None] & seq_valid[None, :]
    scale = 32 ** -0.5

    call = triattn_cute.stage_call_fp16(bias, scale, full_mask, backend="triton")
    bits = triattn_cute.row_flags(key_mask)
    qf, kf, vf = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
    out = torch.empty_like(vf)
    res = triattn_cute.band_attention_fp16(
        qf, kf, vf, call["staged"], bits, out, scale=scale,
        key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3,
        q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True,
        opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True,
        cluster_m=cluster_m, max_clusters=max_clusters,
    )
    torch.cuda.synchronize()
    assert int(res["status"].item()) == 0
    assert res["timeouts"].sum().item() == 0
    unstaged = triattn_cute.unstage_bias_fp16(call["staged"], n)
    want = triattn_cute.reference_fp16_attention(qf, kf, vf, unstaged, key_mask, scale=scale, key_chunk=64)
    diff = (out.float() - want.float())[row_valid[:, None, None, None] & seq_valid[None, None, :, None]].abs()
    assert torch.isfinite(out).all()
    assert (out[-2:] == 0).all()
    assert float(diff.mean()) < 0.002
    assert float(diff.max()) < 0.025


@pytest.mark.cuda
@pytest.mark.parametrize("n", (65, 193, 513))
@pytest.mark.parametrize(
    ("q_stages", "kv_stages", "b_stages", "preload_c0_ebr", "interleave_vmax"),
    (
        (1, 4, 3, False, False),
        (2, 3, 3, True, False),
        (1, 4, 3, True, False),
        (1, 4, 3, True, True),
    ),
)
def test_fp16_round063_q1kv4b3_pc0_ivm_sm90(n, q_stages, kv_stages, b_stages, preload_c0_ebr, interleave_vmax):
    """SM90 CUDA parity check for q1kv4b3, preload_c0_ebr, and interleave_vmax across small, tail, and multi-tile."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper SM90 CUDA GPU")
    band, heads = 7, 4
    g = torch.Generator().manual_seed(6300 + n + 7 * kv_stages + 13 * int(preload_c0_ebr) + 19 * int(interleave_vmax))
    valid_n = max(1, n - 5)
    q = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    k = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    v = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    bias = torch.randn((heads, n, n), generator=g, dtype=torch.bfloat16).cuda()
    if n >= 193:
        bias[:, 10:14, 128:160] += 24.0
    if n >= 256:
        bias[:, 72:76, 192:224] += 26.0
    seq_valid = torch.arange(n, device="cuda") < valid_n
    row_valid = torch.arange(band, device="cuda") < band - 2
    key_mask = row_valid[:, None] & seq_valid[None, :]
    full_mask = seq_valid[:, None] & seq_valid[None, :]
    scale = 32 ** -0.5

    call = triattn_cute.stage_call_fp16(bias, scale, full_mask, backend="triton")
    bits = triattn_cute.row_flags(key_mask)
    qf, kf, vf = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
    out = torch.empty_like(vf)
    res = triattn_cute.band_attention_fp16(
        qf, kf, vf, call["staged"], bits, out, scale=scale,
        key_chunk=64, quad_pairs=3, row_group=2, q_stages=q_stages, kv_stages=kv_stages, b_stages=b_stages,
        q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True,
        opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True,
        preload_c0_ebr=preload_c0_ebr, interleave_vmax=interleave_vmax,
    )
    torch.cuda.synchronize()
    assert int(res["status"].item()) == 0
    assert res["timeouts"].sum().item() == 0
    unstaged = triattn_cute.unstage_bias_fp16(call["staged"], n)
    want = triattn_cute.reference_fp16_attention(qf, kf, vf, unstaged, key_mask, scale=scale, key_chunk=64)
    diff = (out.float() - want.float())[row_valid[:, None, None, None] & seq_valid[None, None, :, None]].abs()
    assert torch.isfinite(out).all()
    assert (out[-2:] == 0).all()
    assert float(diff.mean()) < 0.002
    assert float(diff.max()) < 0.025


@pytest.mark.cuda
@pytest.mark.parametrize("n", (65, 193, 513))
@pytest.mark.parametrize(
    ("q_stages", "k_stages", "kv_stages", "b_stages", "pv_sum_intlv", "htw_p0", "spec_mufu"),
    (
        (1, 3, 4, 3, False, False, False),
        (1, 3, 4, 3, True, False, False),
        (1, 3, 4, 3, True, True, False),
        (1, 3, 4, 3, True, True, True),
        (2, None, 4, 2, True, True, True),
    ),
)
def test_fp16_round064_q1dk3v4b3_psi_htw_smu_sm90(
    n, q_stages, k_stages, kv_stages, b_stages, pv_sum_intlv, htw_p0, spec_mufu,
):
    """SM90 CUDA parity check for q1d-k3v4b3, pv_sum_intlv, htw_p0, & spec_mufu across small, tail, & multi-tile."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper SM90 CUDA GPU")
    band, heads = 7, 4
    seed = 6400 + n + 3 * q_stages + 7 * (k_stages or kv_stages) + 11 * int(pv_sum_intlv) + 13 * int(htw_p0) + 17 * int(spec_mufu)
    g = torch.Generator().manual_seed(seed)
    valid_n = max(1, n - 5)
    q = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    k = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    v = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    bias = torch.randn((heads, n, n), generator=g, dtype=torch.bfloat16).cuda()
    if n >= 193:
        bias[:, 10:14, 128:160] += 24.0
    if n >= 256:
        bias[:, 72:76, 192:224] += 26.0
    seq_valid = torch.arange(n, device="cuda") < valid_n
    row_valid = torch.arange(band, device="cuda") < band - 2
    key_mask = row_valid[:, None] & seq_valid[None, :]
    full_mask = seq_valid[:, None] & seq_valid[None, :]
    scale = 32 ** -0.5

    call = triattn_cute.stage_call_fp16(bias, scale, full_mask, backend="triton")
    bits = triattn_cute.row_flags(key_mask)
    qf, kf, vf = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
    out = torch.empty_like(vf)
    res = triattn_cute.band_attention_fp16(
        qf, kf, vf, call["staged"], bits, out, scale=scale,
        key_chunk=64, quad_pairs=3, row_group=2, q_stages=q_stages, k_stages=k_stages,
        kv_stages=kv_stages, b_stages=b_stages, q_in_registers=True, no_dep0=True, split_q=True,
        fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True,
        early_b_rel=True, pv_sum_intlv=pv_sum_intlv, htw_p0=htw_p0, spec_mufu=spec_mufu,
    )
    torch.cuda.synchronize()
    assert int(res["status"].item()) == 0
    assert res["timeouts"].sum().item() == 0
    unstaged = triattn_cute.unstage_bias_fp16(call["staged"], n)
    want = triattn_cute.reference_fp16_attention(qf, kf, vf, unstaged, key_mask, scale=scale, key_chunk=64)
    diff = (out.float() - want.float())[row_valid[:, None, None, None] & seq_valid[None, None, :, None]].abs()
    assert torch.isfinite(out).all()
    assert (out[-2:] == 0).all()
    assert float(diff.mean()) < 0.002
    assert float(diff.max()) < 0.025


@pytest.mark.cuda
@pytest.mark.parametrize("n", (65, 193, 512))
@pytest.mark.parametrize(
    ("kv_stages", "b_stages", "htw_p0", "mid_b_rel", "split_kv_tw"),
    (
        (4, 2, True, False, False),
        (4, 2, True, True, True),
        (3, 3, True, False, False),
        (3, 3, True, True, True),
    ),
)
def test_fp16_round065_htw_htw2_sm90(
    n, kv_stages, b_stages, htw_p0, mid_b_rel, split_kv_tw,
):
    """SM90 CUDA parity check for clean -htw and -htw2 (mid_b_rel + split_kv_tw) on q2kv4b2 and q2kv3b3."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper SM90 CUDA GPU")
    band, heads = 7, 4
    seed = 6500 + n + 5 * kv_stages + 7 * b_stages + 11 * int(htw_p0) + 13 * int(mid_b_rel) + 17 * int(split_kv_tw)
    g = torch.Generator().manual_seed(seed)
    valid_n = max(1, n - 5)
    q = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    k = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    v = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    bias = torch.randn((heads, n, n), generator=g, dtype=torch.bfloat16).cuda()
    if n >= 193:
        bias[:, 10:14, 128:160] += 24.0
    if n >= 256:
        bias[:, 72:76, 192:224] += 26.0
    seq_valid = torch.arange(n, device="cuda") < valid_n
    row_valid = torch.arange(band, device="cuda") < band - 2
    key_mask = row_valid[:, None] & seq_valid[None, :]
    full_mask = seq_valid[:, None] & seq_valid[None, :]
    scale = 32 ** -0.5

    call = triattn_cute.stage_call_fp16(bias, scale, full_mask, backend="triton")
    bits = triattn_cute.row_flags(key_mask)
    qf, kf, vf = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
    out = torch.empty_like(vf)
    res = triattn_cute.band_attention_fp16(
        qf, kf, vf, call["staged"], bits, out, scale=scale,
        key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=kv_stages, b_stages=b_stages,
        q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True,
        opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True,
        htw_p0=htw_p0, mid_b_rel=mid_b_rel, split_kv_tw=split_kv_tw,
    )
    torch.cuda.synchronize()
    assert int(res["status"].item()) == 0
    assert res["timeouts"].sum().item() == 0
    unstaged = triattn_cute.unstage_bias_fp16(call["staged"], n)
    want = triattn_cute.reference_fp16_attention(qf, kf, vf, unstaged, key_mask, scale=scale, key_chunk=64)
    diff = (out.float() - want.float())[row_valid[:, None, None, None] & seq_valid[None, None, :, None]].abs()
    assert torch.isfinite(out).all()
    assert (out[-2:] == 0).all()
    assert float(diff.mean()) < 0.002
    assert float(diff.max()) < 0.025


@pytest.mark.cuda
@pytest.mark.parametrize("n", (65, 193, 512))
@pytest.mark.parametrize(
    ("pv_sum_intlv", "mid_b_rel", "split_kv_tw"),
    (
        (False, False, False),
        (False, True, True),
        (True, True, True),
    ),
)
def test_fp16_round066_smu2_sm90(
    n, pv_sum_intlv, mid_b_rel, split_kv_tw,
):
    """SM90 CUDA parity check for low-register spec_mufu_lr (-smu2) composed with -htw/-htw2/-psi."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper SM90 CUDA GPU")
    band, heads = 7, 4
    seed = 6600 + n + 5 * int(pv_sum_intlv) + 11 * int(mid_b_rel) + 17 * int(split_kv_tw)
    g = torch.Generator().manual_seed(seed)
    valid_n = max(1, n - 5)
    q = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    k = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    v = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    bias = torch.randn((heads, n, n), generator=g, dtype=torch.bfloat16).cuda()
    if n >= 193:
        bias[:, 10:14, 128:160] += 24.0
    if n >= 256:
        bias[:, 72:76, 192:224] += 26.0
    seq_valid = torch.arange(n, device="cuda") < valid_n
    row_valid = torch.arange(band, device="cuda") < band - 2
    key_mask = row_valid[:, None] & seq_valid[None, :]
    full_mask = seq_valid[:, None] & seq_valid[None, :]
    scale = 32 ** -0.5

    call = triattn_cute.stage_call_fp16(bias, scale, full_mask, backend="triton")
    bits = triattn_cute.row_flags(key_mask)
    qf, kf, vf = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
    out = torch.empty_like(vf)
    res = triattn_cute.band_attention_fp16(
        qf, kf, vf, call["staged"], bits, out, scale=scale,
        key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=2,
        q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True,
        opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True,
        pv_sum_intlv=pv_sum_intlv, htw_p0=True, mid_b_rel=mid_b_rel, split_kv_tw=split_kv_tw,
        spec_mufu_lr=True,
    )
    torch.cuda.synchronize()
    assert int(res["status"].item()) == 0
    assert res["timeouts"].sum().item() == 0
    unstaged = triattn_cute.unstage_bias_fp16(call["staged"], n)
    want = triattn_cute.reference_fp16_attention(qf, kf, vf, unstaged, key_mask, scale=scale, key_chunk=64)
    diff = (out.float() - want.float())[row_valid[:, None, None, None] & seq_valid[None, None, :, None]].abs()
    assert torch.isfinite(out).all()
    assert (out[-2:] == 0).all()
    assert float(diff.mean()) < 0.002
    assert float(diff.max()) < 0.025


@pytest.mark.cuda
@pytest.mark.parametrize("n", (65, 193, 444, 512))
@pytest.mark.parametrize(
    ("quad_pairs", "vec_epilogue", "split_mufu", "late_b_tw", "sum_f16"),
    (
        (3, True, False, False, False),
        (3, True, True, False, False),
        (3, True, True, True, False),
        (3, True, True, True, True),
        (4, True, True, True, False),
    ),
)
def test_fp16_round067_sm90(
    n, quad_pairs, vec_epilogue, split_mufu, late_b_tw, sum_f16,
):
    """SM90 CUDA parity check for Round 067 (-vepi, -smu3, -lbt, -sf16, hyb4-smu3) on non-pow2 and standard shapes."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper SM90 CUDA GPU")
    band, heads = 7, 4
    seed = (
        6700 + n + 3 * quad_pairs + 5 * int(vec_epilogue) + 7 * int(split_mufu)
        + 11 * int(late_b_tw) + 13 * int(sum_f16)
    )
    g = torch.Generator().manual_seed(seed)
    valid_n = max(1, n - 5)
    q = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    k = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    v = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    bias = torch.randn((heads, n, n), generator=g, dtype=torch.bfloat16).cuda()
    if n >= 193:
        bias[:, 10:14, 128:160] += 24.0
    if n >= 256:
        bias[:, 72:76, 192:224] += 26.0
    seq_valid = torch.arange(n, device="cuda") < valid_n
    row_valid = torch.arange(band, device="cuda") < band - 2
    key_mask = row_valid[:, None] & seq_valid[None, :]
    full_mask = seq_valid[:, None] & seq_valid[None, :]
    scale = 32 ** -0.5

    call = triattn_cute.stage_call_fp16(bias, scale, full_mask, backend="triton")
    bits = triattn_cute.row_flags(key_mask)
    qf, kf, vf = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
    out = torch.empty_like(vf)
    res = triattn_cute.band_attention_fp16(
        qf, kf, vf, call["staged"], bits, out, scale=scale,
        key_chunk=64, quad_pairs=quad_pairs, row_group=2, q_stages=2, kv_stages=4, b_stages=2,
        q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True,
        opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True,
        pv_sum_intlv=True, htw_p0=True, mid_b_rel=True, split_kv_tw=True, spec_mufu_lr=True,
        vec_epilogue=vec_epilogue, split_mufu=split_mufu, late_b_tw=late_b_tw, sum_f16=sum_f16,
    )
    torch.cuda.synchronize()
    assert int(res["status"].item()) == 0
    assert res["timeouts"].sum().item() == 0
    unstaged = triattn_cute.unstage_bias_fp16(call["staged"], n)
    want = triattn_cute.reference_fp16_attention(qf, kf, vf, unstaged, key_mask, scale=scale, key_chunk=64)
    diff = (out.float() - want.float())[row_valid[:, None, None, None] & seq_valid[None, None, :, None]].abs()
    assert torch.isfinite(out).all()
    assert (out[-2:] == 0).all()
    assert float(diff.mean()) < 0.002
    assert float(diff.max()) < 0.025


@pytest.mark.cuda
@pytest.mark.parametrize("n", (65, 193, 444, 512))
@pytest.mark.parametrize(
    ("uniform_reg_free", "early_eb", "sum_f16", "pv_f16_lo"),
    (
        (True, False, False, False),
        (True, True, False, False),
        (True, False, True, False),
        (True, True, True, False),
        (True, True, True, True),
    ),
)
def test_fp16_round068_sm90(
    n, uniform_reg_free, early_eb, sum_f16, pv_f16_lo,
):
    """SM90 CUDA parity check for Round 068 (-urf, -ep, -urf-sf16, -urf-pv16) including c=0/c=1 rescale spikes."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper SM90 CUDA GPU")
    band, heads = 7, 4
    seed = (
        6800 + n + 3 * int(uniform_reg_free) + 5 * int(early_eb)
        + 7 * int(sum_f16) + 11 * int(pv_f16_lo)
    )
    g = torch.Generator().manual_seed(seed)
    valid_n = max(1, n - 5)
    q = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    k = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    v = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    bias = torch.randn((heads, n, n), generator=g, dtype=torch.bfloat16).cuda()
    if n >= 193:
        bias[:, 10:14, 128:160] += 24.0
    if n >= 256:
        bias[:, 72:76, 192:224] += 26.0
    seq_valid = torch.arange(n, device="cuda") < valid_n
    row_valid = torch.arange(band, device="cuda") < band - 2
    key_mask = row_valid[:, None] & seq_valid[None, :]
    full_mask = seq_valid[:, None] & seq_valid[None, :]
    scale = 32 ** -0.5

    call = triattn_cute.stage_call_fp16(bias, scale, full_mask, backend="triton")
    bits = triattn_cute.row_flags(key_mask)
    qf, kf, vf = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
    out = torch.empty_like(vf)
    res = triattn_cute.band_attention_fp16(
        qf, kf, vf, call["staged"], bits, out, scale=scale,
        key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=2,
        q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True,
        opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True,
        pv_sum_intlv=True, htw_p0=True, mid_b_rel=True, split_kv_tw=True, spec_mufu_lr=True,
        vec_epilogue=True, split_mufu=True, late_b_tw=True, sum_f16=sum_f16,
        uniform_reg_free=uniform_reg_free, early_eb=early_eb, pv_f16_lo=pv_f16_lo,
    )
    torch.cuda.synchronize()
    assert int(res["status"].item()) == 0
    assert res["timeouts"].sum().item() == 0
    unstaged = triattn_cute.unstage_bias_fp16(call["staged"], n)
    want = triattn_cute.reference_fp16_attention(qf, kf, vf, unstaged, key_mask, scale=scale, key_chunk=64)
    diff = (out.float() - want.float())[row_valid[:, None, None, None] & seq_valid[None, None, :, None]].abs()
    assert torch.isfinite(out).all()
    assert (out[-2:] == 0).all()
    assert float(diff.mean()) < (0.003 if pv_f16_lo else 0.002)
    assert float(diff.max()) < (0.035 if pv_f16_lo else 0.025)


@pytest.mark.cuda
@pytest.mark.parametrize("n", (65, 193, 444, 512))
@pytest.mark.parametrize(
    ("early_eb", "epilogue_recompute", "sum_f16", "sum_f16_single", "mufu_sched_barrier"),
    (
        (True, False, False, False, False),
        (False, True, False, False, False),
        (True, True, True, False, False),
        (True, True, True, True, False),
        (True, True, False, False, True),
    ),
)
def test_fp16_round069_sm90(
    n, early_eb, epilogue_recompute, sum_f16, sum_f16_single, mufu_sched_barrier,
):
    """SM90 CUDA parity check for Round 069 (-ep, -epir, -epir-sf16, -epir-sf16s, -epir-ms) with rescale spikes."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper SM90 CUDA GPU")
    band, heads = 7, 4
    seed = (
        6900 + n + 3 * int(early_eb) + 5 * int(epilogue_recompute)
        + 7 * int(sum_f16) + 11 * int(sum_f16_single) + 13 * int(mufu_sched_barrier)
    )
    g = torch.Generator().manual_seed(seed)
    valid_n = max(1, n - 5)
    q = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    k = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    v = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    bias = torch.randn((heads, n, n), generator=g, dtype=torch.bfloat16).cuda()
    if n >= 193:
        bias[:, 10:14, 128:160] += 24.0
    if n >= 256:
        bias[:, 72:76, 192:224] += 26.0
    seq_valid = torch.arange(n, device="cuda") < valid_n
    row_valid = torch.arange(band, device="cuda") < band - 2
    key_mask = row_valid[:, None] & seq_valid[None, :]
    full_mask = seq_valid[:, None] & seq_valid[None, :]
    scale = 32 ** -0.5

    call = triattn_cute.stage_call_fp16(bias, scale, full_mask, backend="triton")
    bits = triattn_cute.row_flags(key_mask)
    qf, kf, vf = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
    out = torch.empty_like(vf)
    res = triattn_cute.band_attention_fp16(
        qf, kf, vf, call["staged"], bits, out, scale=scale,
        key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=2,
        q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True,
        opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True,
        pv_sum_intlv=True, htw_p0=True, mid_b_rel=True, split_kv_tw=True, spec_mufu_lr=True,
        vec_epilogue=True, split_mufu=True, late_b_tw=True, sum_f16=sum_f16,
        early_eb=early_eb, epilogue_recompute=epilogue_recompute,
        sum_f16_single=sum_f16_single, mufu_sched_barrier=mufu_sched_barrier,
    )
    torch.cuda.synchronize()
    assert int(res["status"].item()) == 0
    assert res["timeouts"].sum().item() == 0
    unstaged = triattn_cute.unstage_bias_fp16(call["staged"], n)
    want = triattn_cute.reference_fp16_attention(qf, kf, vf, unstaged, key_mask, scale=scale, key_chunk=64)
    diff = (out.float() - want.float())[row_valid[:, None, None, None] & seq_valid[None, None, :, None]].abs()
    assert torch.isfinite(out).all()
    assert (out[-2:] == 0).all()
    assert float(diff.mean()) < 0.002
    assert float(diff.max()) < 0.025


@pytest.mark.cuda
@pytest.mark.parametrize("n", (65, 193, 444, 512))
@pytest.mark.parametrize(
    ("b_stages", "bias_step_64", "ping_pong_v2", "split_mufu_v4"),
    (
        (2, False, True, False),
        (4, True, False, False),
        (4, True, True, False),
        (2, False, False, True),
        (4, True, True, True),
    ),
)
def test_fp16_round070_sm90(n, b_stages, bias_step_64, ping_pong_v2, split_mufu_v4):
    """SM90 CUDA parity check for Round 070 (-pp2, q2kv4b4s64, -smu4) across single/multi-tile & rescale spikes."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper SM90 CUDA GPU")
    band, heads = 7, 4
    seed = 7000 + n + 3 * b_stages + 5 * int(bias_step_64) + 7 * int(ping_pong_v2) + 11 * int(split_mufu_v4)
    g = torch.Generator().manual_seed(seed)
    valid_n = max(1, n - 5)
    q = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    k = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    v = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    bias = torch.randn((heads, n, n), generator=g, dtype=torch.bfloat16).cuda()
    if n >= 193:
        bias[:, 10:14, 128:160] += 24.0
    if n >= 256:
        bias[:, 72:76, 192:224] += 26.0
    seq_valid = torch.arange(n, device="cuda") < valid_n
    row_valid = torch.arange(band, device="cuda") < band - 2
    key_mask = row_valid[:, None] & seq_valid[None, :]
    full_mask = seq_valid[:, None] & seq_valid[None, :]
    scale = 32 ** -0.5

    call = triattn_cute.stage_call_fp16(bias, scale, full_mask, backend="triton")
    bits = triattn_cute.row_flags(key_mask)
    qf, kf, vf = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
    out = torch.empty_like(vf)
    res = triattn_cute.band_attention_fp16(
        qf, kf, vf, call["staged"], bits, out, scale=scale,
        key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=b_stages,
        bias_step_64=bias_step_64,
        q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True,
        opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True,
        pv_sum_intlv=True, htw_p0=True, mid_b_rel=True, split_kv_tw=True, spec_mufu_lr=True,
        vec_epilogue=True, split_mufu=True, late_b_tw=True,
        ping_pong_v2=ping_pong_v2, split_mufu_v4=split_mufu_v4,
    )
    torch.cuda.synchronize()
    assert int(res["status"].item()) == 0
    assert res["timeouts"].sum().item() == 0
    unstaged = triattn_cute.unstage_bias_fp16(call["staged"], n)
    want = triattn_cute.reference_fp16_attention(qf, kf, vf, unstaged, key_mask, scale=scale, key_chunk=64)
    diff = (out.float() - want.float())[row_valid[:, None, None, None] & seq_valid[None, None, :, None]].abs()
    assert torch.isfinite(out).all()
    assert (out[-2:] == 0).all()
    assert float(diff.mean()) < 0.002
    assert float(diff.max()) < 0.025


def test_champion_preset_smem_validation_ast_and_cpu_guard():
    """Verify Note 17's finalized CUTLASS CuTe champion config, SMEM budget, validation, AST, and CPU refusal."""
    import ast
    from pathlib import Path

    preset = triattn_cute.CHAMPION_PRESET
    cfg = triattn_cute.CHAMPION_CONFIG
    assert preset == "fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi"
    assert triattn_cute.SM90_CUTE_PRESETS[preset] == cfg
    assert triattn_cute.attention_fp16_smem_bytes(
        row_group=cfg["row_group"],
        q_stages=cfg["q_stages"],
        kv_stages=cfg["kv_stages"],
        b_stages=cfg["b_stages"],
        q_in_registers=cfg["q_in_registers"],
        split_q=cfg["split_q"],
    ) == 231_424 <= triattn_cute.SM90_BLOCK_SMEM

    assert int(torch.tensor([9.5], dtype=torch.float16).view(torch.uint16).item()) == 0x48C0
    assert 64 * (2.0**9.5) < 65504.0

    dummy = torch.empty((1, 4, 32, 32), dtype=torch.float16)
    bias = torch.empty((1,), dtype=torch.int32)
    bits = torch.empty((1, 1), dtype=torch.int32)

    with pytest.raises(ValueError, match="split_mufu requires"):
        triattn_cute.band_attention_fp16(
            dummy, dummy, dummy, bias, bits, dummy, scale=32**-0.5, **{**cfg, "spec_mufu_lr": False},
        )
    with pytest.raises(ValueError, match="late_b_tw requires"):
        triattn_cute.band_attention_fp16(
            dummy, dummy, dummy, bias, bits, dummy, scale=32**-0.5, **{**cfg, "split_mufu": False},
        )
    bad_out = torch.empty((1, 4, 32, 64), dtype=torch.float16)[..., ::2]
    with pytest.raises(ValueError, match="vec_epilogue requires"):
        triattn_cute.band_attention_fp16(dummy, dummy, dummy, bias, bits, bad_out, scale=32**-0.5, **cfg)
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="requires a CUDA device"):
            triattn_cute.band_attention_champion(dummy, dummy, dummy, bias, bits, dummy, scale=32**-0.5)

    cute_src = (Path(__file__).resolve().parents[3] / "src" / "kernels" / "_triattn_sm90_fp16_cute.py").read_text()
    mod_ast = ast.parse(cute_src)
    fn_names = {n.name for n in mod_ast.body if isinstance(n, ast.FunctionDef)}
    assert {
        "ex2_and_quad_fused_fp16x2",
        "cvt_rn_f16x2_f32",
        "st_global_b32",
        "exp2_inplace_sub_smu3_half_64",
    }.issubset(fn_names)
    consume_fn = next(n for n in mod_ast.body if isinstance(n, ast.FunctionDef) and n.name == "consume_fp16_sq")
    sq_args = {a.arg for a in consume_fn.args.args + consume_fn.args.kwonlyargs}
    assert {"vec_epilogue", "split_mufu", "late_b_tw", "out_ptr", "out_sb", "out_sh", "out_sq"}.issubset(sq_args)


@pytest.mark.cuda
@pytest.mark.parametrize("n", (65, 193, 444, 512))
def test_fp16_champion_matches_reference_sm90(n):
    """SM90 CUDA parity check for Note 17's finalized CUTLASS CuTe champion."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper SM90 CUDA GPU")
    band, heads = 7, 4
    g = torch.Generator().manual_seed(7100 + n)
    valid_n = max(1, n - 5)
    q = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    k = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    v = torch.randn((band, heads, n, 32), generator=g, dtype=torch.bfloat16).cuda()
    bias = torch.randn((heads, n, n), generator=g, dtype=torch.bfloat16).cuda()
    if n >= 193:
        bias[:, 10:14, 128:160] += 24.0
    if n >= 256:
        bias[:, 72:76, 192:224] += 26.0
    seq_valid = torch.arange(n, device="cuda") < valid_n
    row_valid = torch.arange(band, device="cuda") < band - 2
    key_mask = row_valid[:, None] & seq_valid[None, :]
    full_mask = seq_valid[:, None] & seq_valid[None, :]
    scale = 32**-0.5

    call = triattn_cute.stage_call_fp16(bias, scale, full_mask, backend="triton")
    bits = triattn_cute.row_flags(key_mask)
    qf, kf, vf = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
    out = torch.empty_like(vf)
    res = triattn_cute.band_attention_champion(qf, kf, vf, call["staged"], bits, out, scale=scale)
    torch.cuda.synchronize()
    assert int(res["status"].item()) == 0
    assert res["timeouts"].sum().item() == 0
    unstaged = triattn_cute.unstage_bias_fp16(call["staged"], n)
    want = triattn_cute.reference_fp16_attention(qf, kf, vf, unstaged, key_mask, scale=scale, key_chunk=64)
    diff = (out.float() - want.float())[row_valid[:, None, None, None] & seq_valid[None, None, :, None]].abs()
    assert torch.isfinite(out).all()
    assert (out[-2:] == 0).all()
    assert float(diff.mean()) < 0.002
    assert float(diff.max()) < 0.025
