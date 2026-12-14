"""Mac-side CPU tests for Gate 75 Track B Trial B1 (Blackwell sm_120a DiagTile TriMul)."""

from __future__ import annotations

import torch

from benchmarks.kernels import _gate75_diagtile_trimul_cuda as b1_cuda
from benchmarks.kernels import gate75_diagtile_trimul_trial as b1_trial


def test_trimul_cuda_syntax_zero_warnings_and_negative_guard() -> None:
    res = b1_cuda.check_trimul_cuda_syntax()
    assert res["ok"] is True, res
    assert res["cu"]["compiler_checked"] is True
    assert res["cu"]["compiler_ok"] is True
    assert res["cu"]["compiler_errors"] == []
    assert res["cu"]["compiler_warnings"] == []
    assert res["cpp"]["compiler_checked"] is True
    assert res["cpp"]["compiler_ok"] is True
    assert res["cpp"]["compiler_errors"] == []
    assert res["cpp"]["compiler_warnings"] == []

    broken_cu = b1_cuda.TRIMUL_SM120A_CU.replace(
        "nvfp4_pack_operand_kernel(",
        "nvfp4_pack_operand_kernel(int broken_syntax_missing_comma ",
        1,
    )
    neg = b1_cuda.check_trimul_cuda_syntax(cu_source=broken_cu)
    assert neg["ok"] is False
    assert neg["cu"]["compiler_ok"] is False


def test_trimul_smem_budgets_fit_hardware_limits() -> None:
    smem = b1_cuda.compute_trimul_smem_bytes()
    assert smem["nvfp4_gemm_smem_bytes"] <= b1_cuda.TRIMUL_SMEM_BUDGET_BYTES
    assert smem["int8_gemm_smem_bytes"] <= b1_cuda.TRIMUL_SMEM_BUDGET_BYTES
    assert smem["nvfp4_gemm_smem_bytes"] <= b1_cuda.TRIMUL_SMEM_LIMIT_BYTES
    assert smem["int8_gemm_smem_bytes"] <= b1_cuda.TRIMUL_SMEM_LIMIT_BYTES
    assert smem["nvfp4_branch_bytes"] > 0
    assert smem["bf16_branch_bytes"] > 0


def test_nvfp4_global_scale_and_clip_count_guard() -> None:
    g = torch.Generator().manual_seed(7)
    x = torch.randn((4, 67, 67), generator=g, dtype=torch.bfloat16)
    x[:, 3, 3] = 500.0
    g_c = b1_cuda.compute_nvfp4_global_scale(x, diag_mode=1)
    q_u8, s_u8, g_out, diag_bf16, clip_count = b1_cuda.nvfp4_pack_operand_cpu_ref(
        x, g_scale=g_c, diag_mode=1
    )
    assert clip_count == 0
    assert q_u8.shape == (4, 67, 128 // 2)
    assert s_u8.shape == (4, 67, 128 // 16)
    assert diag_bf16 is not None and diag_bf16.shape == (4, 67, 3)
    assert torch.equal(diag_bf16[:, 3, 1], x[:, 3, 3])
    assert torch.equal(g_out, g_c)

    # Deliberately undersized global scale must report clip_count > 0.
    _, _, _, _, bad_clips = b1_cuda.nvfp4_pack_operand_cpu_ref(
        x, g_scale=g_c * 0.01, diag_mode=1
    )
    assert bad_clips > 0


def test_nvfp4_and_int8_cpu_refs_diag_mode_tail_and_exact_masks() -> None:
    g = torch.Generator().manual_seed(11)
    for n_tok in (67, 131):
        a = torch.randn((4, n_tok, n_tok), generator=g, dtype=torch.bfloat16) * 0.5
        b = torch.randn((4, n_tok, n_tok), generator=g, dtype=torch.bfloat16) * 0.5
        idx = torch.arange(n_tok)
        a[:, idx, idx] = 25.0
        b[:, idx, idx] = -18.0
        exact = torch.bmm(a.float(), b.float().transpose(1, 2)).to(torch.bfloat16)

        y_bulk, m_bulk = b1_cuda.nvfp4_trimul_cpu_ref(a, b, diag_mode=0)
        y_diag, m_diag = b1_cuda.nvfp4_trimul_cpu_ref(a, b, diag_mode=1)
        assert m_bulk["clip_count_a"] == 0 and m_bulk["clip_count_b"] == 0
        assert m_diag["clip_count_a"] == 0 and m_diag["clip_count_b"] == 0
        assert m_diag["diag_tiles"] > 0
        assert y_bulk.shape == exact.shape and y_diag.shape == exact.shape

        # Diagonal tiles in diag_mode=1 must match exact BF16 exactly.
        assert torch.equal(y_diag[:, :64, :64], exact[:, :64, :64])
        # Diagonal excision must cut error sharply compared to raw bulk when diagonal spikes exist.
        err_bulk = (y_bulk.float() - exact.float()).norm().item()
        err_diag = (y_diag.float() - exact.float()).norm().item()
        assert err_diag < err_bulk

        # Full k_exact_mask and full channel_mask must each recover exact BF16 identically.
        all_k = torch.ones((n_tok,), dtype=torch.bool)
        y_all_k, _ = b1_cuda.nvfp4_trimul_cpu_ref(a, b, diag_mode=1, k_exact_mask=all_k)
        assert torch.allclose(y_all_k.float(), exact.float(), atol=1e-2, rtol=1e-2)

        ch_mask = torch.tensor([True, False, True, False], dtype=torch.bool)
        y_ch, _ = b1_cuda.nvfp4_trimul_cpu_ref(a, b, diag_mode=0, channel_mask=ch_mask)
        assert torch.equal(y_ch[ch_mask], exact[ch_mask])

        # INT8 DiagTile reference matches exact on diagonal tiles too.
        y_i8, m_i8 = b1_cuda.int8_trimul_cpu_ref(a, b, diag_mode=1)
        assert m_i8["diag_tiles"] > 0
        assert torch.equal(y_i8[:, :64, :64], exact[:, :64, :64])


def test_incoming_and_outgoing_band_row_offset_parity() -> None:
    g = torch.Generator().manual_seed(19)
    n_tok = 70
    a_full = torch.randn((3, n_tok, n_tok), generator=g, dtype=torch.bfloat16) * 0.4
    b_full = torch.randn((3, n_tok, n_tok), generator=g, dtype=torch.bfloat16) * 0.4
    g_a = b1_cuda.compute_nvfp4_global_scale(a_full, diag_mode=1)
    g_b = b1_cuda.compute_nvfp4_global_scale(b_full, diag_mode=1)

    y_whole, _ = b1_cuda.nvfp4_trimul_cpu_ref(a_full, b_full, diag_mode=1, g_a=g_a, g_b=g_b)
    y_top, _ = b1_cuda.nvfp4_trimul_cpu_ref(a_full[:, :64, :], b_full, row_offset=0, diag_mode=1, g_a=g_a, g_b=g_b)
    y_bot, _ = b1_cuda.nvfp4_trimul_cpu_ref(a_full[:, 64:, :], b_full, row_offset=64, diag_mode=1, g_a=g_a, g_b=g_b)
    assert torch.equal(torch.cat([y_top, y_bot], dim=1), y_whole)

    # Incoming transpose helper is an exact in-place transpose per channel.
    x_copy = a_full.clone()
    out_t = b1_trial._transpose_3d_inplace_per_channel(x_copy)
    assert torch.equal(out_t, a_full.transpose(1, 2))


def test_verdict_guards_zero_ms_clip_count_sass_and_stop_rules() -> None:
    good = {
        "precheck": {"passed": True, "sass_ok": True, "sass_summary": {"duplicate_symbols": []}},
        "cases": {
            "4k_10fd": {
                "tokens": 4096,
                "input_origin": "real_af3_block0",
                "orientations": {
                    "outgoing": {
                        "arms": {
                            "bf16_cute": {"status": "ok", "median_ms": 40.0},
                            "nvfp4_diagtile_64x64x64": {
                                "status": "ok",
                                "median_ms": 20.0,
                                "clip_count": 0,
                                "deterministic_5x": True,
                                "parity_ok": True,
                            },
                        }
                    }
                },
            },
            "8k_8vb4": {
                "tokens": 8256,
                "input_origin": "real_af3_block0",
                "orientations": {
                    "outgoing": {
                        "arms": {
                            "bf16_cute": {"status": "ok", "median_ms": 300.0},
                            "nvfp4_diagtile_64x64x64": {
                                "status": "ok",
                                "median_ms": 150.0,
                                "clip_count": 0,
                                "deterministic_5x": True,
                                "parity_ok": True,
                            },
                        }
                    }
                },
            },
        },
    }
    v_go = b1_trial.evaluate_trial_b1_verdict(good)
    assert v_go["verdict"] == "GO", v_go

    # 0.0 ms timing must hard-fail NO-GO and record zero_ms_failures.
    zero_rep = {
        **good,
        "cases": {
            **good["cases"],
            "4k_10fd": {
                **good["cases"]["4k_10fd"],
                "orientations": {
                    "outgoing": {
                        "arms": {
                            "bf16_cute": {"status": "ok", "median_ms": 40.0},
                            "nvfp4_diagtile_64x64x64": {
                                "status": "ok",
                                "median_ms": 0.0,
                                "clip_count": 0,
                                "deterministic_5x": True,
                                "parity_ok": True,
                            },
                        }
                    }
                },
            },
        },
    }
    v_zero = b1_trial.evaluate_trial_b1_verdict(zero_rep)
    assert v_zero["verdict"] == "NO-GO"
    assert len(v_zero["zero_ms_failures"]) >= 1

    # Duplicate SASS symbols must hard-fail NO-GO.
    dup_rep = {
        **good,
        "precheck": {"passed": True, "sass_ok": True, "sass_summary": {"duplicate_symbols": ["foo"]}},
    }
    assert b1_trial.evaluate_trial_b1_verdict(dup_rep)["verdict"] == "NO-GO"

    # Nonzero clip_count must fail NO-GO.
    clip_rep = {
        **good,
        "cases": {
            **good["cases"],
            "8k_8vb4": {
                **good["cases"]["8k_8vb4"],
                "orientations": {
                    "outgoing": {
                        "arms": {
                            "bf16_cute": {"status": "ok", "median_ms": 300.0},
                            "nvfp4_diagtile_64x64x64": {
                                "status": "ok",
                                "median_ms": 150.0,
                                "clip_count": 3,
                                "deterministic_5x": True,
                                "parity_ok": True,
                            },
                        }
                    }
                },
            },
        },
    }
    assert b1_trial.evaluate_trial_b1_verdict(clip_rep)["verdict"] == "NO-GO"


def test_sass_audit_uses_real_parse_cuobjdump_schema() -> None:
    from benchmarks.kernels._gate75_sm120a_ext import parse_cuobjdump_sass

    sample = """
Fatbin elf code:
================
arch = sm_120a
code for sm_120a
    Function : _Z24nvfp4_trimul_gemm_kernelv
    /*0010*/ OMMA.16864.F32.E2M1.E2M1 R4, R8, R12, R4 ;
    /*0020*/ HMMA.16816.F32.BF16 R4, R8, R12, R4 ;
    Function : _Z23int8_trimul_gemm_kernelv
    /*0010*/ IMMA.16832.S32.S8.S8 R4, R8, R12, R4 ;
    /*0020*/ HMMA.16816.F32.BF16 R4, R8, R12, R4 ;
"""
    parsed = parse_cuobjdump_sass(sample)
    parsed["cuobjdump_available"] = True
    ok, errs = b1_trial._check_sass_audit(parsed)
    assert ok is True and errs == [], (ok, errs)

    missing_omma = parse_cuobjdump_sass(sample.replace("OMMA.16864.F32.E2M1.E2M1", "FFMA"))
    missing_omma["cuobjdump_available"] = True
    ok2, errs2 = b1_trial._check_sass_audit(missing_omma)
    assert ok2 is False and any("OMMA/HMMA" in e for e in errs2), (ok2, errs2)


def test_cli_check_syntax_exits_zero() -> None:
    rc = b1_trial.main(["--check-syntax"])
    assert rc == 0
