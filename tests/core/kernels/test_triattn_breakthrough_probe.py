"""CPU unit tests for benchmarks/kernels/triattn_breakthrough_probe.py."""

from __future__ import annotations

from pathlib import Path

import torch

from benchmarks.kernels.triattn_breakthrough_probe import (
    eval_breakthrough_variants,
    exp2_hfma2_e4m3_shift256,
    exp2_quad_bf16,
    exp2_schraudolph_bf16,
    hadamard_matrix,
)


def test_exp2_bit_approximations() -> None:
    z = torch.linspace(-20.0, 0.0, 2001, dtype=torch.float32)
    exact = torch.exp2(z)

    p_schr = exp2_schraudolph_bf16(z, c=5.5).float()
    rel_schr = ((p_schr - exact).abs() / exact).max().item()
    assert rel_schr < 0.036

    p_quad = exp2_quad_bf16(z, a=0.330).float()
    rel_quad = ((p_quad - exact).abs() / exact).max().item()
    assert rel_quad < 0.009
    assert exp2_quad_bf16(torch.tensor([0.0])).item() == 1.0

    neg_inf = torch.tensor([float("-inf"), -1e9])
    assert torch.all(exp2_schraudolph_bf16(neg_inf).float() == 0.0)
    assert torch.all(exp2_quad_bf16(neg_inf).float() == 0.0)

    z14 = torch.linspace(-14.0, 0.0, 1401, dtype=torch.float16)
    ex256 = torch.exp2(z14.float() + 8.0)
    p_f8 = exp2_hfma2_e4m3_shift256(z14, c=0.35).float()
    assert ((p_f8 - ex256).abs() / ex256).max().item() < 0.08
    assert exp2_hfma2_e4m3_shift256(torch.tensor([0.0])).float().item() == 256.0
    assert torch.all(exp2_hfma2_e4m3_shift256(torch.tensor([float("-inf"), -1000.0])).float() == 0.0)


def test_hadamard_and_kmean_invariance() -> None:
    h32 = hadamard_matrix(32, torch.device("cpu"))
    ident = h32 @ h32.T
    assert (ident - torch.eye(32)).abs().max().item() < 1e-6

    torch.manual_seed(0)
    q = torch.randn(2, 4, 33, 32)
    k = torch.randn(2, 4, 33, 32) + 2.0
    d_bal = torch.linspace(0.5, 2.0, 32).view(1, 1, 1, 32)
    km = torch.ones(2, 33, dtype=torch.bool)
    km[:, -3:] = False
    k_mean = torch.where(km[:, None, :, None], k, 0.0).sum(dim=2, keepdim=True) / km[:, None, :, None].sum(dim=2, keepdim=True)
    k_c = torch.where(km[:, None, :, None], k - k_mean, 0.0)

    q_r = (q * d_bal) @ h32
    k_r = (k_c / d_bal) @ h32
    logits_orig = q @ k.transpose(-1, -2)
    logits_rot = q_r @ k_r.transpose(-1, -2)
    logits_orig = logits_orig.masked_fill(~km[:, None, None, :], float("-inf"))
    logits_rot = logits_rot.masked_fill(~km[:, None, None, :], float("-inf"))
    assert (torch.softmax(logits_orig, dim=-1) - torch.softmax(logits_rot, dim=-1)).abs().max().item() < 1e-5


def test_eval_breakthrough_variants_smoke() -> None:
    torch.manual_seed(3)
    band, heads, n, dim = 2, 4, 65, 32
    qh = torch.randn(band, heads, n, dim, dtype=torch.bfloat16) * 0.5
    kh = torch.randn(band, heads, n, dim, dtype=torch.bfloat16) * 0.5
    vh = torch.randn(band, heads, n, dim, dtype=torch.bfloat16) * 0.5
    bias = torch.randn(heads, n, n, dtype=torch.bfloat16) * 0.3
    key_mask = torch.ones(band, n, dtype=torch.bool)
    key_mask[:, -5:] = False

    outs, telemetry = eval_breakthrough_variants(qh, kh, vh, bias, key_mask, scale=dim**-0.5, chunk_r=2)
    assert telemetry["fp16_qk_all_finite"] is True
    assert telemetry["max_abs_q"] > 0.0
    ctrl = outs["bf16_exact_ctrl"].float()
    for name, val in outs.items():
        assert val.shape == (band, heads, n, dim), name
        assert val.dtype == torch.bfloat16, name
        assert torch.isfinite(val).all(), name
    assert (outs["fp16_qk_acc_exact"].float() - ctrl).abs().max().item() < 1.5e-2
    assert (outs["quad_bf16_a330"].float() - ctrl).abs().max().item() < 1.5e-2


def test_job_script_accepts_breakthrough() -> None:
    text = Path("benchmarks/kernels/triattn_int8_job.sh").read_text(encoding="utf-8")
    assert "diag-skip|breakthrough)" in text
    assert "triattn_breakthrough_probe.py" in text
