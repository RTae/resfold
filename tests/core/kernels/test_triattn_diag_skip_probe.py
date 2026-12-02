"""CPU unit tests for the diagonal-first deep-score tile-skipping probe."""

from __future__ import annotations

from pathlib import Path

import torch

from benchmarks.kernels.triattn_diag_skip_probe import eval_online_diag_skip
from src.kernels.flash_attention import reference_attention
from src.kernels.triattn_sm90_mp import reference_mp_attention


def test_diag_and_seq_match_bf16_bias_reference() -> None:
    torch.manual_seed(0)
    b, h, n, d = 2, 4, 193, 32
    scale = d**-0.5
    q = torch.randn((b, h, n, d), dtype=torch.bfloat16)
    k = torch.randn((b, h, n, d), dtype=torch.bfloat16)
    v = torch.randn((b, h, n, d), dtype=torch.bfloat16)
    bias = torch.randn((h, n, n), dtype=torch.bfloat16) * 1.5
    valid = torch.arange(n) < 170
    key_mask = valid[None].expand(b, n).contiguous()

    bias_div_bf16 = (bias.float() / scale).to(torch.bfloat16).float()
    ref_mp = reference_mp_attention(q, k, v, bias_div_bf16, key_mask, scale=scale, key_chunk=32)
    ref_f32 = reference_attention(q.float(), k.float(), v.float(), bias=(bias_div_bf16 * scale)[None], key_mask=key_mask, mask_mode="where")

    out_seq, st_seq = eval_online_diag_skip(
        q, k, v, bias, key_mask, scale=scale, order="sequential", skip_threshold=None, collect_stats=True, chunk_r=2,
    )
    out_diag, st_diag = eval_online_diag_skip(
        q, k, v, bias, key_mask, scale=scale, order="diagonal", skip_threshold=None, collect_stats=True, chunk_r=2,
    )
    assert st_seq is not None and st_diag is not None
    assert (out_seq.float() - ref_mp.float()).abs().max().item() < 1e-4
    assert (out_seq.float() - ref_f32).abs().max().item() < 1e-2
    assert (out_diag.float() - ref_f32).abs().max().item() < 1e-2
    # Both traversal orders evaluate identical tiles modulo floating-point associativity.
    assert (out_seq.float() - out_diag.float()).abs().max().item() < 1e-2
    assert (out_seq.float() - out_diag.float()).abs().mean().item() < 5e-4


def test_diagonal_first_beats_sequential_and_preserves_granularity_monotonicity() -> None:
    torch.manual_seed(7)
    b, h, n, d = 1, 2, 384, 32
    scale = d**-0.5
    q = torch.randn((b, h, n, d), dtype=torch.bfloat16) * 0.2
    k = torch.randn((b, h, n, d), dtype=torch.bfloat16) * 0.2
    v = torch.randn((b, h, n, d), dtype=torch.bfloat16)
    idx = torch.arange(n, dtype=torch.float32)
    # Strongly diagonal-peaked bias across all heads.
    bias = (-0.5 * (idx[:, None] - idx[None, :]).abs())[None].expand(h, n, n).to(torch.bfloat16).contiguous()
    key_mask = torch.ones((b, n), dtype=torch.bool)

    _, st_seq = eval_online_diag_skip(
        q, k, v, bias, key_mask, scale=scale, order="sequential", collect_stats=True, chunk_r=1,
    )
    _, st_diag = eval_online_diag_skip(
        q, k, v, bias, key_mask, scale=scale, order="diagonal", collect_stats=True, chunk_r=1,
    )
    assert st_seq is not None and st_diag is not None

    assert st_diag["thresholds"]["16"]["warp16x32_all_pct"] > st_seq["thresholds"]["16"]["warp16x32_all_pct"]
    assert st_diag["thresholds"]["16"]["warp16x32_all_pct"] >= 30.0

    # Granularity hierarchy & threshold monotonicity
    prev_w16 = 100.0
    for ts in ("10", "12", "14", "16", "18", "20", "24"):
        row = st_diag["thresholds"][ts]
        assert row["warp16x32_all_pct"] >= row["warp32x32_all_pct"] >= row["wg128x32_all_pct"]
        assert row["warp16x32_all_pct"] >= row["half64x32_all_pct"] >= row["wg128x32_all_pct"]
        assert row["wg128x32_all_pct"] >= row["bias_bound_wg128x32_all_pct"]
        assert row["warp16x32_all_pct"] <= prev_w16 + 1e-9
        prev_w16 = row["warp16x32_all_pct"]


def test_job_script_accepts_diag_skip_stage() -> None:
    text = Path("benchmarks/kernels/triattn_int8_job.sh").read_text(encoding="utf-8")
    assert "verify|real|all|ncu|verify-ncu|diag-skip" in text
    assert 'if [[ "$STAGE" == diag-skip ]]' in text
