"""Mac-side CPU tests for Gate 75 Track B Trial B2 (Blackwell sm_120a DiagTile TriAttn)."""

from __future__ import annotations

import math

import torch

from benchmarks.kernels import _gate75_diagtile_triattn_cuda as b2_cuda
from benchmarks.kernels import gate75_diagtile_triattn_trial as b2_trial


def test_triattn_cuda_syntax_zero_warnings_and_negative_guard() -> None:
    res = b2_cuda.check_triattn_cuda_syntax()
    assert res["passed"] is True, res
    assert res["zero_warnings"] is True
    assert res["smem_ok"] is True
    assert res["cu"]["compiler_checked"] is True and res["cu"]["compiler_ok"] is True
    assert res["cu"]["compiler_errors"] == [] and res["cu"]["compiler_warnings"] == []
    assert res["cpp"]["compiler_checked"] is True and res["cpp"]["compiler_ok"] is True
    assert res["cpp"]["compiler_errors"] == [] and res["cpp"]["compiler_warnings"] == []

    broken_cu = b2_cuda.TRIATTN_SM120A_CU.replace(
        "triattn_flash_sm120a_kernel(",
        "triattn_flash_sm120a_kernel(int syntax_broken ",
        1,
    )
    neg = b2_cuda.check_triattn_cuda_syntax(cu_source=broken_cu)
    assert neg["passed"] is False
    assert neg["cu"]["compiler_ok"] is False


def test_triattn_smem_budgets_fit_hardware_limits() -> None:
    smem = b2_cuda.compute_triattn_smem_bytes()
    assert smem["max_kernel_smem_bytes"] <= b2_cuda.MAX_STATIC_SMEM_BYTES
    assert smem["max_kernel_smem_bytes"] <= b2_cuda.RTX_4090_SHARED_MEMORY
    assert smem["triattn_flash_sm120a_kernel"] > 0
    assert smem["triattn_coarse_router_kernel"] > 0


def test_triattn_cpu_ref_modes_hp_modes_tail_and_all_masked() -> None:
    g = torch.Generator().manual_seed(23)
    for n_tok in (67, 131):
        b_rows, heads, dim = 2, 4, 32
        q = torch.randn((b_rows, heads, n_tok, dim), generator=g, dtype=torch.bfloat16) * 0.4
        k = torch.randn((b_rows, heads, n_tok, dim), generator=g, dtype=torch.bfloat16) * 0.4
        v = torch.randn((b_rows, heads, n_tok, dim), generator=g, dtype=torch.bfloat16) * 0.4
        bias = torch.randn((heads, n_tok, n_tok), generator=g, dtype=torch.bfloat16) * 0.3
        km = torch.ones((b_rows, n_tok), dtype=torch.uint8)
        km[0, :] = 0  # Row 0 completely masked -> must produce exact zeros, zero NaNs.
        km[1, n_tok - 3 :] = 0

        # Exact FP32 reference for row 1.
        sc = 1.0 / math.sqrt(dim)
        s_ref = (q[1].float() @ k[1].float().transpose(-1, -2)) * sc + bias.float()
        s_ref = s_ref.masked_fill((km[1] == 0)[None, None, :], -1e30)
        p_ref = torch.softmax(s_ref, dim=-1)
        o_ref = (p_ref @ v[1].float()).to(torch.bfloat16)

        n_tiles = (n_tok + b2_cuda.TRIATTN_BQ - 1) // b2_cuda.TRIATTN_BQ
        all_hp = b2_cuda.build_tile_bitmask(
            n_tok, hp_tiles=[(qt, kt) for qt in range(n_tiles) for kt in range(n_tiles)]
        )
        # All-HP bitmask must match exact BF16 attention closely across every mode.
        for mode in (
            b2_cuda.MODE_FP8_QKVP,
            b2_cuda.MODE_HYBRID_FP8QK_NVFP4PV,
            b2_cuda.MODE_NVFP4_QKVP,
        ):
            o_hp = b2_cuda.triattn_sm120a_cpu_ref(
                q, k, v, bias, km, mode=mode, hp_mode=b2_cuda.HP_MODE_BITMASK, tile_bitmask=all_hp
            )
            assert torch.isfinite(o_hp).all()
            assert (o_hp[0] == 0.0).all()
            rel = (o_hp[1].float() - o_ref.float()).norm() / o_ref.float().norm().clamp_min(1e-6)
            assert float(rel.item()) < 0.01

        # DiagTile + bulk + custom bitmask modes must all stay finite and zero on all-masked row 0.
        custom_bm = b2_cuda.build_tile_bitmask(n_tok, hp_tiles=[(0, 0), (0, 1)])
        for mode, hp_mode, bm in (
            (b2_cuda.MODE_FP8_QKVP, b2_cuda.HP_MODE_BULK, None),
            (b2_cuda.MODE_FP8_QKVP, b2_cuda.HP_MODE_DIAGTILE, None),
            (b2_cuda.MODE_HYBRID_FP8QK_NVFP4PV, b2_cuda.HP_MODE_BULK, None),
            (b2_cuda.MODE_HYBRID_FP8QK_NVFP4PV, b2_cuda.HP_MODE_DIAGTILE, None),
            (b2_cuda.MODE_NVFP4_QKVP, b2_cuda.HP_MODE_BULK, None),
            (b2_cuda.MODE_NVFP4_QKVP, b2_cuda.HP_MODE_BITMASK, custom_bm),
        ):
            out = b2_cuda.triattn_sm120a_cpu_ref(q, k, v, bias, km, mode=mode, hp_mode=hp_mode, tile_bitmask=bm)
            assert out.shape == q.shape
            assert torch.isfinite(out).all()
            assert (out[0] == 0.0).all()


def test_coarse_k20_bitmask_includes_diagonal_and_respects_budget() -> None:
    g = torch.Generator().manual_seed(31)
    n_tok = 192
    q = torch.randn((2, 4, n_tok, 32), generator=g, dtype=torch.bfloat16) * 0.3
    k = torch.randn((2, 4, n_tok, 32), generator=g, dtype=torch.bfloat16) * 0.3
    bias = torch.randn((4, n_tok, n_tok), generator=g, dtype=torch.bfloat16) * 0.2
    km = torch.ones((2, n_tok), dtype=torch.uint8)
    bm = b2_cuda.build_coarse_k20_bitmask_cpu(q, k, bias, km, top_k=20)
    assert bm.shape == (2, 4, 3, 1)
    # Every diagonal tile (qt == kt) must have its bit set.
    for qt in range(3):
        bits = bm[:, :, qt, 0].to(torch.int64)
        assert bool((((bits >> qt) & 1) == 1).all().item())


def test_verdict_guards_zero_ms_sass_and_speedup_bars() -> None:
    good = {
        "precheck": {"passed": True},
        "sass_audit": {
            "cuobjdump_available": True,
            "duplicate_symbols": [],
            "all_mma_opcodes": ["OMMA", "QMMA", "HMMA"],
        },
        "rows": [
            {
                "case": "4k_10fd",
                "tokens": 4096,
                "orientation": "starting",
                "arm": "bf16_cute",
                "median_ms": 50.0,
                "det_5x_ok": True,
                "accuracy": {"finite": True, "rel_rmse": 0.0},
                "speedup_vs_bf16_cute": 1.0,
            },
            {
                "case": "4k_10fd",
                "tokens": 4096,
                "orientation": "starting",
                "arm": "hybrid_fp8qk_nvfp4pv_diagtile",
                "median_ms": 30.0,
                "det_5x_ok": True,
                "accuracy": {"finite": True, "rel_rmse": 0.02},
                "speedup_vs_bf16_cute": 1.6667,
            },
            {
                "case": "8k_8vb4",
                "tokens": 8256,
                "orientation": "starting",
                "arm": "bf16_cute",
                "median_ms": 400.0,
                "det_5x_ok": True,
                "accuracy": {"finite": True, "rel_rmse": 0.0},
                "speedup_vs_bf16_cute": 1.0,
            },
            {
                "case": "8k_8vb4",
                "tokens": 8256,
                "orientation": "starting",
                "arm": "hybrid_fp8qk_nvfp4pv_diagtile",
                "median_ms": 220.0,
                "det_5x_ok": True,
                "accuracy": {"finite": True, "rel_rmse": 0.025},
                "speedup_vs_bf16_cute": 1.8182,
            },
        ],
    }
    v_go = b2_trial.evaluate_trial_b2_verdict(good)
    assert v_go["status"] == "GO" and v_go["passed"] is True, v_go

    # 0.0 ms timing must hard-fail NO_GO.
    bad_zero = {
        **good,
        "rows": [{**good["rows"][0], "median_ms": 0.0}, *good["rows"][1:]],
    }
    v_zero = b2_trial.evaluate_trial_b2_verdict(bad_zero)
    assert v_zero["status"] == "NO_GO" and v_zero["passed"] is False

    # Missing OMMA family in cuobjdump SASS must fail NO_GO.
    bad_sass = {
        **good,
        "sass_audit": {
            "cuobjdump_available": True,
            "duplicate_symbols": [],
            "all_mma_opcodes": ["QMMA", "HMMA"],
        },
    }
    assert b2_trial.evaluate_trial_b2_verdict(bad_sass)["passed"] is False


def test_smooth_k_incompatible_modes_raise_and_bulk_fp8_passes() -> None:
    import pytest

    g = torch.Generator().manual_seed(41)
    q = torch.randn((1, 2, 64, 32), generator=g, dtype=torch.bfloat16) * 0.4
    k = torch.randn((1, 2, 64, 32), generator=g, dtype=torch.bfloat16) * 0.4
    v = torch.randn((1, 2, 64, 32), generator=g, dtype=torch.bfloat16) * 0.4
    bias = torch.randn((2, 64, 64), generator=g, dtype=torch.bfloat16) * 0.2
    km = torch.ones((1, 64), dtype=torch.uint8)

    out_bulk = b2_cuda.triattn_sm120a_cpu_ref(
        q, k, v, bias, km, mode=b2_cuda.MODE_FP8_QKVP, hp_mode=b2_cuda.HP_MODE_BULK, smooth_k=True
    )
    assert torch.isfinite(out_bulk).all()

    with pytest.raises(ValueError, match="smooth_k"):
        b2_cuda.triattn_sm120a_cpu_ref(
            q, k, v, bias, km, mode=b2_cuda.MODE_FP8_QKVP, hp_mode=b2_cuda.HP_MODE_DIAGTILE, smooth_k=True
        )
    with pytest.raises(ValueError, match="smooth_k"):
        b2_cuda.triattn_sm120a_cpu_ref(
            q, k, v, bias, km, mode=b2_cuda.MODE_NVFP4_QKVP, hp_mode=b2_cuda.HP_MODE_BULK, smooth_k=True
        )


def test_cli_check_syntax_exits_zero() -> None:
    rc = b2_trial.main(["--check-syntax"])
    assert rc == 0


def test_atomic_json_checkpoint_and_progress_log(tmp_path, capsys) -> None:
    import json

    out = tmp_path / "sub" / "b2_partial.json"
    b2_trial._write_json_atomic(out, {"partial": True, "rows": [{"arm": "bf16_cute"}]})
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["partial"] is True
    assert loaded["rows"][0]["arm"] == "bf16_cute"
    assert not (tmp_path / "sub" / "b2_partial.json.tmp").exists()

    b2_trial._log("probe ok")
    assert "[gate75-b2] probe ok" in capsys.readouterr().out
