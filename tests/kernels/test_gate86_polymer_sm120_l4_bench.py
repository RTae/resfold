"""Offline CPU unit tests for Gate 86 (Level-4 SM120 Polymer NVFP4 TriMul + Probe C TriAttn)."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import torch

from benchmarks.accuracy import gate84_polymer_4bit_probe as gate84
from benchmarks.kernels import gate72_nvfp4_trimul_trial as gate72
from benchmarks.kernels import gate75_diagtile_triattn_trial as gate75
from benchmarks.kernels import gate78_fp8_cute_triattn_trial as gate78
from benchmarks.kernels import gate81b_fp8_triattn_fused_trial as gate81b
from benchmarks.kernels import gate86_polymer_sm120_l4_bench as gate86
from src.kernels import constants


def test_gate86_stage_check_passes() -> None:
    res = gate86.run_stage_check("cpu")
    assert res["passed"] is True
    assert res["polymer_identity_rel_rmse"] < 0.01
    assert res["polymer_swiz_vs_gate84_rel_rmse"] < 1e-4
    assert res["probe_c_all_active_rel_rmse"] < 0.01
    assert res["probe_c_skip16_rel_rmse"] < 0.01
    assert res["probe_c_synth_dead_frac"] > 0.25


def test_gate86_rc_shortcut_matches_gate84_exact() -> None:
    """Verify 1-pass algebraic (r, c) shortcut matches Gate 84 polymer_split_2d to FP32 precision."""
    gen = torch.Generator(device="cpu").manual_seed(8611)
    for n, n_valid in ((20, 17), (45, 39)):
        m1d = torch.zeros((n,), dtype=torch.bool)
        m1d[:n_valid] = True
        x = (torch.randn((3, n, n), generator=gen) * 3.0).to(torch.bfloat16)
        r_g84, c_g84, _, far_g84 = gate84.polymer_split_2d(x, m1d, use_rc=True, band_w=16)
        st = gate86.polymer_compute_rc_and_stats_torch(x, m1d, band_w=16)
        assert float((st["r"] - r_g84).abs().max().item()) < 1e-5
        assert float((st["c"] - c_g84).abs().max().item()) < 1e-5
        assert float((st["far_amax"] - far_g84.abs().amax(dim=(-2, -1))).abs().max().item()) < 1e-5


def test_gate86_timing_summary_and_drop_first() -> None:
    st = gate86.summarize_timings_ms([120.0, 100.0, 101.0, 99.0, 100.5])
    assert st["repeats"] == 5
    assert st["median_ms"] == 100.5
    assert st["drop_first_median_ms"] == 100.25
    assert st["spread_pct"] > 0.0


def _defined_symbols(mod) -> set[str]:
    """Collect runtime attributes plus AST-defined top-level/guarded classes, defs, and assigns."""
    syms = set(dir(mod))
    src_file = getattr(mod, "__file__", None)
    if src_file:
        tree = ast.parse(Path(src_file).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                syms.add(node.name)
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        syms.add(tgt.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                syms.add(node.target.id)
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    syms.add(alias.asname or alias.name)
    return syms


def test_gate86_all_external_module_attributes_exist() -> None:
    """Guard against misspelled helper references across benchmark modules (including CUDA-guarded defs)."""
    mods = {
        "gate72": _defined_symbols(gate72),
        "gate75": _defined_symbols(gate75),
        "gate78": _defined_symbols(gate78),
        "gate81b": _defined_symbols(gate81b),
        "gate84": _defined_symbols(gate84),
        "constants": _defined_symbols(constants),
    }
    tree = ast.parse(Path(gate86.__file__).read_text(encoding="utf-8"))
    missing: list[tuple[int, str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in mods:
            if node.attr not in mods[node.value.id]:
                missing.append((node.lineno, node.value.id, node.attr))
    assert missing == [], f"missing referenced attributes: {missing}"


def test_gate86_probe_c_c_abi_format_matches_call_and_launch() -> None:
    """Verify _PROBE_C_ABI_FMT matches _FlashFwdFp8TileSkipKernel.__call__ types and launch_compiled arg count."""
    tree = ast.parse(Path(gate86.__file__).read_text(encoding="utf-8"))
    call_types: list[str] = []
    launch_arg_count: int | None = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "_FlashFwdFp8TileSkipKernel":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__call__":
                    for arg in item.args.args[1:]:
                        ann = ast.unparse(arg.annotation) if arg.annotation is not None else "stream"
                        if ann == "cutlass.Int64":
                            call_types.append("q")
                        elif ann == "cutlass.Int32":
                            call_types.append("i")
                        elif ann == "cutlass.Float32":
                            call_types.append("f")
                        else:
                            call_types.append("Q")
        elif isinstance(node, ast.FunctionDef) and node.name == "flash_fwd_fp8_probe_c_cute":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "launch_compiled":
                    # First 4 positional args are (cache, key, builder, abi_fmt); rest are ABI args.
                    launch_arg_count = len(sub.args) - 4
    expected_fmt = "".join(call_types)
    assert expected_fmt == gate86._PROBE_C_ABI_FMT
    assert launch_arg_count == len(gate86._PROBE_C_ABI_FMT)


def test_gate86_chunked_accuracy_metrics_matches_dense_f64() -> None:
    """Chunked OOM-free accuracy_metrics_f64 must match unchunked float64 on masked & unmasked tensors."""
    gen = torch.Generator(device="cpu").manual_seed(8621)
    ref = torch.randn((37, 37, 16), generator=gen, dtype=torch.float32)
    cand = (ref + 0.03 * torch.randn((37, 37, 16), generator=gen)).to(torch.bfloat16)
    mask2d = torch.zeros((37, 37), dtype=torch.bool)
    mask2d[:31, :31] = True
    for m in (None, mask2d):
        m_full = gate86.accuracy_metrics_f64(cand, ref, m, chunk_rows=1024)
        m_chunk = gate86.accuracy_metrics_f64(cand, ref, m, chunk_rows=7)
        assert m_chunk == m_full


def test_gate86_rc_from_partials_and_u_identity_exact() -> None:
    """Verify O(CN) prefix-sum (r, c, s, far_amax_ub) and fused u = X@c_other - gamma identities across tiny & padded N."""
    gen = torch.Generator(device="cpu").manual_seed(8629)
    for n, n_valid in ((12, 10), (20, 17), (53, 47)):
        m1d = torch.zeros((n,), dtype=torch.bool)
        m1d[:n_valid] = True
        valid2d = m1d[:, None] & m1d[None, :]
        _, far_mask = gate84._band_and_far_masks(n, m1d, 16)
        a = torch.where(valid2d.unsqueeze(0), (torch.randn((4, n, n), generator=gen) * 2.5).to(torch.bfloat16), 0.0)
        b = torch.where(valid2d.unsqueeze(0), (torch.randn((4, n, n), generator=gen) * 2.5).to(torch.bfloat16), 0.0)

        st_a = gate86.polymer_compute_rc_and_stats_torch(a, m1d, band_w=16)
        st_b = gate86.polymer_compute_rc_and_stats_torch(b, m1d, band_w=16, c_other=st_a["c"])
        st_a = gate86.polymer_compute_rc_and_stats_torch(a, m1d, band_w=16, c_other=st_b["c"])

        af = a.float()
        bf = b.float()
        neg_big = torch.full_like(af, -3.0e38)
        pos_big = torch.full_like(af, 3.0e38)
        r_a, c_a, s_a, ub_a = gate86._polymer_rc_from_partials_torch(
            torch.where(far_mask, af, 0.0).sum(dim=-1),
            af.sum(dim=-1),
            torch.where(far_mask, af, 0.0).sum(dim=-2),
            af.sum(dim=-2),
            torch.where(far_mask, af, neg_big).amax(dim=-1),
            torch.where(far_mask, af, pos_big).amin(dim=-1),
            m1d,
            band_w=16,
        )
        r_b, c_b, s_b, ub_b = gate86._polymer_rc_from_partials_torch(
            torch.where(far_mask, bf, 0.0).sum(dim=-1),
            bf.sum(dim=-1),
            torch.where(far_mask, bf, 0.0).sum(dim=-2),
            bf.sum(dim=-2),
            torch.where(far_mask, bf, neg_big).amax(dim=-1),
            torch.where(far_mask, bf, pos_big).amin(dim=-1),
            m1d,
            band_w=16,
        )
        assert float((r_a - st_a["r"]).abs().max().item()) < 1e-5
        assert float((c_a - st_a["c"]).abs().max().item()) < 1e-5
        assert float((s_a - st_a["s"]).abs().max().item()) < 1e-4
        assert float((r_b - st_b["r"]).abs().max().item()) < 1e-5
        assert float((c_b - st_b["c"]).abs().max().item()) < 1e-5
        assert float((s_b - st_b["s"]).abs().max().item()) < 1e-4
        assert bool((ub_a >= st_a["far_amax"] - 1e-5).all().item())
        assert bool((ub_b >= st_b["far_amax"] - 1e-5).all().item())
        assert bool(torch.isfinite(ub_a).all().item() and torch.isfinite(ub_b).all().item())

        gamma = (c_a * c_b).sum(dim=-1)
        u_a_fused = torch.where(m1d, torch.einsum("cik,ck->ci", af, c_b) - gamma.unsqueeze(-1), 0.0)
        v_b_fused = torch.where(m1d, torch.einsum("cik,ck->ci", bf, c_a) - gamma.unsqueeze(-1), 0.0)
        assert float((u_a_fused - st_a["u"]).abs().max().item()) < 1e-4
        assert float((v_b_fused - st_b["u"]).abs().max().item()) < 1e-4


def test_gate86_precomputed_pairbias_stats_bit_identical() -> None:
    """Hoisting bias_tmax/diag_bias outside the band loop must match inline computation bit-for-bit."""
    gen = torch.Generator(device="cpu").manual_seed(8633)
    q = torch.randn((4, 4, 150, 32), generator=gen, dtype=torch.bfloat16)
    k = torch.randn((4, 4, 150, 32), generator=gen, dtype=torch.bfloat16)
    bias = (torch.randn((4, 150, 150), generator=gen) * 5.0 - 8.0).to(torch.bfloat16)
    km = torch.ones((4, 150), dtype=torch.bool)
    km[:, -5:] = False

    ki0, kc0, st0 = gate86.build_pairbias_active_tiles_torch(q, k, bias, km, bq=64, bk=64, rows=2, delta_cut=16.0)
    bmax, bdiag = gate86.precompute_pairbias_tile_stats_torch(bias, bq=64, bk=64)
    ki1, kc1, st1 = gate86.build_pairbias_active_tiles_torch(
        q, k, bias, km, bq=64, bk=64, rows=2, delta_cut=16.0, bias_tmax=bmax, diag_bias=bdiag
    )
    assert torch.equal(ki0, ki1)
    assert torch.equal(kc0, kc1)
    assert st0 == st1


def test_gate86_op_call_kwargs_match_signatures() -> None:
    """Guard against unknown keyword args in calls to src/ ops (e.g., residual=False on triangle_attention)."""
    from src.kernels.fused_linear import gated_projection, layer_norm_linear
    from src.kernels.triangle_multiplication import triangle_multiplication
    from src.ops.triangle import triangle_attention

    targets = {
        "triangle_attention": inspect.signature(triangle_attention),
        "triangle_multiplication": inspect.signature(triangle_multiplication),
        "layer_norm_linear": inspect.signature(layer_norm_linear),
        "gated_projection": inspect.signature(gated_projection),
    }
    tree = ast.parse(Path(gate86.__file__).read_text(encoding="utf-8"))
    bad: list[tuple[int, str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in targets:
            sig = targets[node.func.id]
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            if has_varkw:
                continue
            for kw in node.keywords:
                if kw.arg is not None and kw.arg not in sig.parameters:
                    bad.append((node.lineno, node.func.id, kw.arg))
    assert bad == [], f"invalid keyword arguments in Gate 86 calls: {bad}"


def test_gate86_probe_c_kernel_self_attrs_match_parent() -> None:
    """Every self.<attr> accessed in _FlashFwdFp8TileSkipKernel must be defined in gate78._FlashFwdFp8Kernel or itself."""
    parent_tree = ast.parse(Path(gate78.__file__).read_text(encoding="utf-8"))
    child_tree = ast.parse(Path(gate86.__file__).read_text(encoding="utf-8"))

    defined: set[str] = set()
    for node in ast.walk(parent_tree):
        if isinstance(node, ast.ClassDef) and node.name == "_FlashFwdFp8Kernel":
            for sub in ast.walk(node):
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    defined.add(sub.name)
                elif isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == "self":
                    if isinstance(sub.ctx, ast.Store):
                        defined.add(sub.attr)

    used: set[str] = set()
    for node in ast.walk(child_tree):
        if isinstance(node, ast.ClassDef) and node.name == "_FlashFwdFp8TileSkipKernel":
            for sub in ast.walk(node):
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    defined.add(sub.name)
                elif isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == "self":
                    if isinstance(sub.ctx, ast.Store):
                        defined.add(sub.attr)
                    elif isinstance(sub.ctx, ast.Load):
                        used.add(sub.attr)

    missing = sorted(used - defined)
    assert missing == [], f"undefined self.<attr> in _FlashFwdFp8TileSkipKernel: {missing}"


def test_gate86_reference_trimul_fp32_subset_exact() -> None:
    """Banded subset FP32 reference for 8k+ must match full reference_trimul_fp32 to FP32 precision."""
    n, n_valid, c = 45, 39, 16
    act, pair_mask, w_out, w_in = gate72.make_synthetic_trimul_input(n, torch.device("cpu"), c=c, seed=8641)
    pair_mask = torch.zeros((n, n), dtype=torch.bool)
    pair_mask[:n_valid, :n_valid] = True
    for outgoing, w in ((True, w_out), (False, w_in)):
        ref_full = gate72.reference_trimul_fp32(act, pair_mask, w, outgoing=outgoing, fast_variance=True, residual=False)
        ref_sub, row_idx = gate86.reference_trimul_fp32_subset(
            act, pair_mask, w, outgoing=outgoing, fast_variance=True, max_rows=16, band_cols=11
        )
        assert row_idx.shape == (16,)
        diff = float((ref_sub - ref_full[row_idx]).abs().max().item())
        assert diff < 1e-5, f"subset ref mismatch (outgoing={outgoing}): max_abs={diff}"


def test_gate86_e2m1_mag_thresholds_match_encoder() -> None:
    """Verify fused 1-pass E2M1 magnitude thresholds match _gate72 encode_e2m1_codes + E2M1 levels bit-for-bit."""
    from benchmarks.kernels._gate72_cublaslt_nvfp4 import encode_e2m1_codes

    e2m1_lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
    xs = torch.tensor(
        [-7.0, -5.01, -5.0, -4.99, -3.51, -3.5, -2.51, -2.5, -1.75, -1.25, -0.75, -0.25, -0.01,
         0.0, 0.01, 0.25, 0.26, 0.74, 0.75, 1.25, 1.26, 1.74, 1.75, 2.5, 2.51, 3.49, 3.5, 5.0, 5.01, 8.0],
        dtype=torch.float32,
    )
    ax = xs.abs()
    code = torch.full_like(ax, 6, dtype=torch.int32)
    val = torch.full_like(ax, 4.0, dtype=torch.float32)
    for mask, c_v, f_v in (
        (ax > 5.0, 7, 6.0),
        (ax < 3.5, 5, 3.0),
        (ax <= 2.5, 4, 2.0),
        (ax < 1.75, 3, 1.5),
        (ax <= 1.25, 2, 1.0),
        (ax < 0.75, 1, 0.5),
        (ax <= 0.25, 0, 0.0),
    ):
        code = torch.where(mask, c_v, code)
        val = torch.where(mask, f_v, val)
    sign = torch.where(xs < 0.0, 8, 0).to(torch.uint8)
    fused_code = code.to(torch.uint8) | sign
    ref_code = encode_e2m1_codes(xs)
    assert torch.equal(fused_code, ref_code)
    ref_mag = e2m1_lut[(ref_code & 7).long()]
    assert torch.equal(val, ref_mag)


def test_gate86_e2m1_bitwise_decode_exact_all_16_codes() -> None:
    """Branchless IEEE-754 bitwise E2M1 decode must match unpack_e2m1_nibbles on all 16 codes (0..15)."""
    from benchmarks.kernels._gate72_cublaslt_nvfp4 import unpack_e2m1_nibbles

    codes = torch.arange(16, dtype=torch.int64)
    mag = codes & 7
    sign_bits = (codes & 8) << 28
    bits = torch.where(mag >= 2, (mag << 22) + 0x3F000000, torch.where(mag == 1, 0x3F000000, 0)) | sign_bits
    decoded = bits.to(torch.uint32).view(torch.float32)

    # Pack pairs (0,1), (2,3), ..., (14,15) and unpack via reference LUT.
    packed = (codes[0::2] | (codes[1::2] << 4)).to(torch.uint8).view(1, 8)
    ref = unpack_e2m1_nibbles(packed).view(16)
    assert torch.equal(decoded, ref)
    # Also check -0.0 sign bit is preserved on code 8 and value equals 0.0.
    assert float(decoded[8].item()) == 0.0
    assert int(bits[8].item()) == 0x80000000


def test_gate86_compact_band_and_4bit_stage4_matches_gate84() -> None:
    """Compact D_A/D_B + 4-bit Stage 4 must match Gate 84 polymer contraction and keep D_A@D_B^T inside |ib-jb|<=1."""
    from benchmarks.kernels._gate72_cublaslt_nvfp4 import (
        E2M1_MAX,
        E4M3_MAX,
        dequantize_nvfp4_packed_torch,
        nvfp4_scale_shape,
        round_up,
    )

    gen = torch.Generator(device="cpu").manual_seed(8651)
    for n, n_valid in ((45, 39), (150, 141)):
        cc = 3
        m1d = torch.zeros((n,), dtype=torch.bool)
        m1d[:n_valid] = True
        valid2d = m1d[:, None] & m1d[None, :]
        a = (torch.randn((cc, n, n), generator=gen) * 1.5).to(torch.bfloat16)
        b = (torch.randn((cc, n, n), generator=gen) * 1.5).to(torch.bfloat16)
        diag = torch.arange(n)
        a[:, diag, diag] += 20.0
        b[:, diag, diag] -= 18.0
        a = torch.where(valid2d.unsqueeze(0), a, 0.0)
        b = torch.where(valid2d.unsqueeze(0), b, 0.0)

        st_a = gate86.polymer_compute_rc_and_stats_torch(a, m1d, band_w=16)
        st_b = gate86.polymer_compute_rc_and_stats_torch(b, m1d, band_w=16, c_other=st_a["c"])
        st_a = gate86.polymer_compute_rc_and_stats_torch(a, m1d, band_w=16, c_other=st_b["c"])

        r_a, c_a, s_a = st_a["r"], st_a["c"], st_a["s"]
        r_b, c_b, s_b = st_b["r"], st_b["c"], st_b["s"]
        g_a = (st_a["far_amax"] / (E2M1_MAX * E4M3_MAX)).contiguous()
        g_b = (st_b["far_amax"] / (E2M1_MAX * E4M3_MAX)).contiguous()
        g_ab = (g_a * g_b).contiguous()

        da = gate86.polymer_extract_band_torch(a, r_a, c_a, m1d, band_w=16)
        db = gate86.polymer_extract_band_torch(b, r_b, c_b, m1d, band_w=16)
        assert da.shape == (cc, n, gate86.POLYMER_BAND_STRIDE)

        # Verify compact D_A matches exact Gate 84 band residual bit-for-bit, and D_A@D_B^T lives inside |ib-jb|<=1.
        band_mask, _ = gate84._band_and_far_masks(n, m1d, 16)
        ea_band_ref = torch.where(band_mask, a.float() - r_a.unsqueeze(-1) - c_a.unsqueeze(-2), 0.0).to(torch.bfloat16)
        eb_band_ref = torch.where(band_mask, b.float() - r_b.unsqueeze(-1) - c_b.unsqueeze(-2), 0.0).to(torch.bfloat16)
        for off in range(33):
            k_shift = off - 16
            i_lo, i_hi = max(0, -k_shift), min(n, n - k_shift)
            idx_i = torch.arange(i_lo, i_hi)
            assert torch.equal(da[:, idx_i, off], ea_band_ref[:, idx_i, idx_i + k_shift])
            assert torch.equal(db[:, idx_i, off], eb_band_ref[:, idx_i, idx_i + k_shift])
        dadb = torch.bmm(ea_band_ref.float(), eb_band_ref.float().transpose(-1, -2))
        tile_i = torch.arange(n) // 128
        far_tile_mask = (tile_i[:, None] - tile_i[None, :]).abs() > 1
        assert float(dadb[:, far_tile_mask].abs().max().item() if far_tile_mask.any() else 0.0) == 0.0

        # Pack 4/6 far-field, run unscaled far BMM, then v4 4-bit Stage 4 epilogue vs Gate 84 contraction.
        aq, a_s = gate86.polymer_pack_swizzle_46_torch(a, r_a, c_a, g_a, m1d, band_w=16)
        bq, b_s = gate86.polymer_pack_swizzle_46_torch(b, r_b, c_b, g_b, m1d, band_w=16)
        k_pad = round_up(n, 32)
        n_pad, _ = nvfp4_scale_shape(n, k_pad)
        dq_a_u = dequantize_nvfp4_packed_torch(aq, a_s, torch.ones_like(g_a), n_pad, k_pad)[:, :n, :n]
        dq_b_u = dequantize_nvfp4_packed_torch(bq, b_s, torch.ones_like(g_b), n_pad, k_pad)[:, :n, :n]
        ofar = torch.zeros((cc, n_pad, n_pad), dtype=torch.bfloat16)
        ofar[:, :n, :n] = torch.bmm(dq_a_u, dq_b_u.transpose(-1, -2)).to(torch.bfloat16)

        o_v4 = gate86.polymer_band_epilogue_q_torch(
            ofar, aq, a_s, bq, b_s, da, db,
            r_a, c_a, r_b, c_b, s_a, s_b, st_a["u"], st_b["u"], g_a, g_b, g_ab, m1d, band_w=16,
        )
        o_g84, _ = gate84.polymer_bilinear_contract_chunk(
            a,
            b,
            m1d,
            use_rc=True,
            band_w=16,
            quantize_far=True,
            per_channel=True,
            a_global_amax=1.0,
            b_global_amax=1.0,
            four_over_six=True,
            rht16=None,
        )
        # Theoretical BF16 output rounding floor vs FP32 o_g84 is 2^-7 / sqrt(12) ~= 0.00226.
        rel_vs_g84 = gate86.accuracy_metrics_f64(o_v4, o_g84, valid2d)["rel_rmse"]
        assert rel_vs_g84 < 4e-3, f"n={n}: v4 Stage 4 drifted from Gate 84: rel_rmse={rel_vs_g84}"


def test_gate86_triton_kernel_call_arg_counts_match_defs() -> None:
    """Every Triton kernel[grid](...) call in Gate 86 must match its @triton.jit positional & constexpr signature."""
    tree = ast.parse(Path(gate86.__file__).read_text(encoding="utf-8"))
    kernel_sigs: dict[str, tuple[list[str], set[str]]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_polymer_") and node.name.endswith("_kernel"):
            pos_args: list[str] = []
            kw_constexpr: set[str] = set()
            for arg in node.args.args:
                if arg.annotation is not None and "constexpr" in ast.unparse(arg.annotation):
                    kw_constexpr.add(arg.arg)
                else:
                    pos_args.append(arg.arg)
            kernel_sigs[node.name] = (pos_args, kw_constexpr)

    assert set(kernel_sigs) == {
        "_polymer_rc_partials_kernel",
        "_polymer_pack_swizzle_46_u_kernel",
        "_polymer_band_w16_epilogue_kernel",
        "_polymer_band_w0_epilogue_kernel",
        "_polymer_epilogue_rank5_stage5_kernel",
    }
    triton_meta_kwargs = {"num_warps", "num_stages", "num_ctas", "maxnreg"}
    checked = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript):
            if isinstance(node.func.value, ast.Name) and node.func.value.id in kernel_sigs:
                kname = node.func.value.id
                pos_args, kw_constexpr = kernel_sigs[kname]
                assert len(node.args) == len(pos_args), (
                    f"{kname} call at line {node.lineno}: expected {len(pos_args)} positional args, got {len(node.args)}"
                )
                passed_kw = {kw.arg for kw in node.keywords if kw.arg is not None}
                unknown = passed_kw - kw_constexpr - triton_meta_kwargs
                missing = kw_constexpr - passed_kw
                assert unknown == set(), f"{kname} call at line {node.lineno}: unknown kwargs {unknown}"
                assert missing == set(), f"{kname} call at line {node.lineno}: missing constexpr kwargs {missing}"
                checked += 1
    assert checked >= 9, f"expected >= 9 kernel launch call sites checked, got {checked}"


def test_gate86_w_minus1_and_w0_match_gate84_and_rc_partials() -> None:
    """Verify band_w=-1 (L+4/6) and band_w=0 (self-pair diag) rc partials, D extraction, and Stage 4 vs Gate 84."""
    from benchmarks.kernels._gate72_cublaslt_nvfp4 import (
        E2M1_MAX,
        E4M3_MAX,
        dequantize_nvfp4_packed_torch,
        nvfp4_scale_shape,
        round_up,
    )

    gen = torch.Generator(device="cpu").manual_seed(8661)
    for n, n_valid in ((45, 39), (150, 141)):
        cc = 3
        m1d = torch.zeros((n,), dtype=torch.bool)
        m1d[:n_valid] = True
        valid2d = m1d[:, None] & m1d[None, :]
        a = (torch.randn((cc, n, n), generator=gen) * 1.5).to(torch.bfloat16)
        b = (torch.randn((cc, n, n), generator=gen) * 1.5).to(torch.bfloat16)
        diag = torch.arange(n)
        a[:, diag, diag] += 20.0
        b[:, diag, diag] -= 18.0
        a = torch.where(valid2d.unsqueeze(0), a, 0.0)
        b = torch.where(valid2d.unsqueeze(0), b, 0.0)
        af, bf = a.float(), b.float()
        neg_big = torch.full_like(af, -3.0e38)
        pos_big = torch.full_like(af, 3.0e38)

        for bw in (-1, 0):
            _, far_mask = gate84._band_and_far_masks(n, m1d, bw)
            st_a = gate86.polymer_compute_rc_and_stats_torch(a, m1d, band_w=bw)
            st_b = gate86.polymer_compute_rc_and_stats_torch(b, m1d, band_w=bw, c_other=st_a["c"])
            st_a = gate86.polymer_compute_rc_and_stats_torch(a, m1d, band_w=bw, c_other=st_b["c"])

            r_a, c_a, s_a, ub_a = gate86._polymer_rc_from_partials_torch(
                torch.where(far_mask, af, 0.0).sum(dim=-1),
                af.sum(dim=-1),
                torch.where(far_mask, af, 0.0).sum(dim=-2),
                af.sum(dim=-2),
                torch.where(far_mask, af, neg_big).amax(dim=-1),
                torch.where(far_mask, af, pos_big).amin(dim=-1),
                m1d,
                band_w=bw,
            )
            r_b, c_b, s_b, ub_b = gate86._polymer_rc_from_partials_torch(
                torch.where(far_mask, bf, 0.0).sum(dim=-1),
                bf.sum(dim=-1),
                torch.where(far_mask, bf, 0.0).sum(dim=-2),
                bf.sum(dim=-2),
                torch.where(far_mask, bf, neg_big).amax(dim=-1),
                torch.where(far_mask, bf, pos_big).amin(dim=-1),
                m1d,
                band_w=bw,
            )
            assert float((r_a - st_a["r"]).abs().max().item()) < 1e-5
            assert float((c_a - st_a["c"]).abs().max().item()) < 1e-5
            assert float((s_a - st_a["s"]).abs().max().item()) < 1e-4
            assert bool((ub_a >= st_a["far_amax"] - 1e-5).all().item())
            assert bool((ub_b >= st_b["far_amax"] - 1e-5).all().item())

            g_a = (st_a["far_amax"] / (E2M1_MAX * E4M3_MAX)).contiguous()
            g_b = (st_b["far_amax"] / (E2M1_MAX * E4M3_MAX)).contiguous()
            g_ab = (g_a * g_b).contiguous()
            da = gate86.polymer_extract_band_torch(a, r_a, c_a, m1d, band_w=0) if bw == 0 else None
            db = gate86.polymer_extract_band_torch(b, r_b, c_b, m1d, band_w=0) if bw == 0 else None
            if bw == 0:
                assert da is not None and db is not None and da.shape == (cc, n)
                _, _, da_g84, _ = gate84.polymer_split_2d(a, m1d, use_rc=True, band_w=0)
                assert torch.equal(da, torch.diagonal(da_g84, dim1=-2, dim2=-1).to(torch.bfloat16))

            aq, a_s = gate86.polymer_pack_swizzle_46_torch(a, r_a, c_a, g_a, m1d, band_w=bw)
            bq, b_s = gate86.polymer_pack_swizzle_46_torch(b, r_b, c_b, g_b, m1d, band_w=bw)
            k_pad = round_up(n, 32)
            n_pad, _ = nvfp4_scale_shape(n, k_pad)
            dq_a_u = dequantize_nvfp4_packed_torch(aq, a_s, torch.ones_like(g_a), n_pad, k_pad)[:, :n, :n]
            dq_b_u = dequantize_nvfp4_packed_torch(bq, b_s, torch.ones_like(g_b), n_pad, k_pad)[:, :n, :n]
            ofar = torch.zeros((cc, n_pad, n_pad), dtype=torch.bfloat16)
            ofar[:, :n, :n] = torch.bmm(dq_a_u, dq_b_u.transpose(-1, -2)).to(torch.bfloat16)

            o_v5 = gate86.polymer_band_epilogue_q_torch(
                ofar, aq, a_s, bq, b_s, da, db,
                r_a, c_a, r_b, c_b, s_a, s_b, st_a["u"], st_b["u"], g_a, g_b, g_ab, m1d, band_w=bw,
            )
            o_g84, _ = gate84.polymer_bilinear_contract_chunk(
                a, b, m1d, use_rc=True, band_w=bw, quantize_far=True, per_channel=True,
                a_global_amax=1.0, b_global_amax=1.0, four_over_six=True, rht16=None,
            )
            rel_vs_g84 = gate86.accuracy_metrics_f64(o_v5, o_g84, valid2d)["rel_rmse"]
            assert rel_vs_g84 < 4e-3, f"n={n}, bw={bw}: Stage 4 drifted from Gate 84: rel_rmse={rel_vs_g84}"
