"""CPU unit tests for Gate 81A fused c1a de0->NVFP4 TriMul + async host carry overlap."""

from __future__ import annotations

import pytest
import torch

from benchmarks.kernels import gate81_c1a_fused_nvfp4_overlap_trial as g81


def test_state_bytes_and_smem_caps() -> None:
    b4k = g81.compute_exact_state_bytes(4096)
    b8k = g81.compute_exact_state_bytes(8192)
    assert 1.0 < b4k["c1a_gpu_pair_gib"] < 1.05
    assert 4.0 < b8k["c1a_gpu_pair_gib"] < 4.10
    assert b8k["gpu_compression_ratio"] > 3.9
    smem = g81._estimate_kernel_smem_bytes()
    for key, val in smem.items():
        if key != "rtx4090_smem_limit_bytes":
            assert val <= g81.RTX4090_SMEM_LIMIT_BYTES


def test_c1a_state_roundtrip_and_diag_preservation() -> None:
    dev = torch.device("cpu")
    act, mask, _, _ = g81._make_outlier_synthetic_input(50, dev, seed=7)
    mask[-2:, :] = False
    mask[:, -2:] = False
    act = torch.where(mask.unsqueeze(-1), act, torch.zeros_like(act))

    st = g81.C1aPairState(50, g81.C_PAIR, dev, pin_host=False)
    try:
        st.init_from_dense_cpu(act, mask, band_rows=32)
        rec_full = st.reconstruct_dense_cpu(mask, include_lo=True, band_rows=32)
        rec_hi = st.reconstruct_dense_cpu(mask, include_lo=False, band_rows=32)

        # Diagonal must be preserved cleanly (within BF16 rounding of z_ii - mu + mu).
        idx = torch.arange(50)
        diag_err = (rec_hi[idx, idx].float() - act[idx, idx].float()).abs().max().item()
        assert diag_err < 0.25

        # Including 4-bit host carry must strictly improve reconstruction RMS over hi-only.
        rms_hi = g81._chunked_rel_rms(rec_hi, act)["rel_rms"]
        rms_full = g81._chunked_rel_rms(rec_full, act)["rel_rms"]
        assert rms_full < rms_hi * 0.25
        # Masked rows stay zero.
        assert torch.count_nonzero(rec_full[-2:, :]) == 0
        assert torch.count_nonzero(rec_full[:, -2:]) == 0
    finally:
        st.close()


def test_triton_launchers_fail_fast_on_cpu() -> None:
    z_hi = torch.zeros((16, 16, 64), dtype=torch.uint8)
    s_hi = torch.ones((1, 1, 128), dtype=torch.float16)
    mu = torch.zeros((128,), dtype=torch.float32)
    diag = torch.zeros((16, 128), dtype=torch.bfloat16)
    ln = torch.ones((128,), dtype=torch.float32)
    glu = torch.zeros((128, 2, 128), dtype=torch.bfloat16)
    mask = torch.ones((16, 16), dtype=torch.bfloat16)
    q_out = torch.zeros((128, 128, 16), dtype=torch.uint8)
    s_out = torch.zeros((128, 128, 4), dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="CUDA"):
        g81.project_de0_nvfp4_fused_triton(
            z_hi, s_hi, mu, diag, ln, ln, glu, mask, ln, band_offset=0, outgoing=True, q_out=q_out, s_swiz_out=s_out
        )


def test_run_cpu_check_aligned_and_tail_bit_identical() -> None:
    res = g81.run_cpu_check()
    assert res["passed"] is True
    for name in ("aligned_48_b16", "tail_50_b32"):
        c = res["cases"][name]
        assert c["sync_async_bit_identical"] is True
        assert c["det2x"] is True
        assert c["passed"] is True
