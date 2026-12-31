"""CPU unit tests for Gate 77 (Joint 4b+4b Host-DRAM Z + Pure-Bulk Blackwell Low-Bit Compute L3 Gate)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from benchmarks.accuracy import gate60_trunk_mantissa_compaction_probe as gate60
from benchmarks.accuracy import gate73_nvfp4_codesign_proof as gate73
from benchmarks.accuracy import gate77_joint_l3_gate as g77
from benchmarks.accuracy.gate66_channel_rotation_z_probe import _rel_rmse
from benchmarks.kernels import gate75_de0_pair_offload_trial as gate75_de0
from src.kernels.flash_attention import reference_attention
from src.kernels.triangle_multiplication import (
    TriangleMultiplicationWeights,
    reference_triangle_multiplication,
)
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS
from src.models.boltz2.trunk import BOLTZ2_TRUNK_CONVENTIONS
from src.ops.triangle import triangle_attention as ops_triangle_attention
from src.ops.weights import (
    PairBiasAttentionWeights,
    PairLogitsWeights,
    TransitionWeights,
    TriangleAttentionWeights,
)
from src.runtime.policy import FastPolicy
from src.stacks import gpu as trunk_gpu
from src.stacks.weights import PairformerBlockWeights, PairUpdateWeights

REPO_ROOT = Path(__file__).resolve().parents[2]
GATE_SCRIPT = REPO_ROOT / "benchmarks" / "accuracy" / "gate77_joint_l3_gate.py"
JOB_SCRIPT = REPO_ROOT / "benchmarks" / "cluster" / "gate77_joint_l3_job.sh"
TEST_FILE = Path(__file__).resolve()


def _make_synthetic_pf_block(
    c_pair: int = g77.C_PAIR,
    c_single: int = 32,
    heads: int = 4,
    seed: int = 0,
) -> PairformerBlockWeights:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dtype = torch.bfloat16

    def _w(*shape: int) -> torch.Tensor:
        return (torch.randn(shape, generator=gen) * (shape[0] ** -0.5)).to(dtype)

    def _tm() -> TriangleMultiplicationWeights:
        return TriangleMultiplicationWeights(
            ln_scale=torch.ones(c_pair, dtype=dtype),
            ln_offset=torch.zeros(c_pair, dtype=dtype),
            w_projection=_w(c_pair, 2 * c_pair),
            w_gate=_w(c_pair, 2 * c_pair),
            center_scale=torch.ones(c_pair, dtype=dtype),
            center_offset=torch.zeros(c_pair, dtype=dtype),
            w_output=_w(c_pair, c_pair),
            w_gating=_w(c_pair, c_pair),
        )

    def _ta() -> TriangleAttentionWeights:
        return TriangleAttentionWeights(
            norm_scale=torch.ones(c_pair, dtype=dtype),
            norm_offset=torch.zeros(c_pair, dtype=dtype),
            pair_bias=_w(c_pair, heads),
            q=_w(c_pair, c_pair),
            k=_w(c_pair, c_pair),
            v=_w(c_pair, c_pair),
            gate=_w(c_pair, c_pair),
            output=_w(c_pair, c_pair),
            num_heads=heads,
        )

    def _tr(dim: int) -> TransitionWeights:
        return TransitionWeights(
            norm_scale=torch.ones(dim, dtype=dtype),
            norm_offset=torch.zeros(dim, dtype=dtype),
            glu=_w(dim, 2, 2 * dim),
            output=_w(2 * dim, dim),
        )

    return PairformerBlockWeights(
        pair=PairUpdateWeights(_tm(), _tm(), _ta(), _ta(), _tr(c_pair)),
        single_pair_logits=PairLogitsWeights(
            norm_scale=torch.ones(c_pair, dtype=dtype),
            norm_offset=torch.zeros(c_pair, dtype=dtype),
            projection=_w(c_pair, heads),
        ),
        single_attention=PairBiasAttentionWeights(
            norm_scale=torch.ones(c_single, dtype=dtype),
            norm_offset=torch.zeros(c_single, dtype=dtype),
            q=_w(c_single, c_single),
            q_bias=torch.zeros(c_single, dtype=dtype),
            k=_w(c_single, c_single),
            v=_w(c_single, c_single),
            gate=_w(c_single, c_single),
            output=_w(c_single, c_single),
            num_heads=heads,
        ),
        single_transition=_tr(c_single),
    )


def _make_row(
    *,
    model: str,
    case: str,
    arm: str,
    seed: int = 1,
    tm: float = 0.990,
    lddt: float = 0.940,
    dockq: float | None = 0.800,
    clashes: int = 10,
    bonds: int = 1,
    angles: int = 2,
    status: str = "fit",
    coords_finite: bool = True,
    geometry_status: str = "ok",
    gpu_name: str = "NVIDIA RTX PRO 6000 Blackwell Server Edition",
) -> dict[str, Any]:
    return {
        "model": model,
        "case": case,
        "arm": arm,
        "gate77_arm": arm,
        "seed": seed,
        "status": status,
        "coords_finite": coords_finite,
        "geometry_status": geometry_status,
        "tm_score": tm,
        "lddt": lddt,
        "dockq_global": dockq,
        "dockq_status": "ok" if dockq is not None else "not_applicable",
        "clashes_top": clashes,
        "bond_outliers_top": bonds,
        "angle_outliers_top": angles,
        "top_sample_index": 0,
        "gpu_name": gpu_name,
    }


def _make_stage1_passing_rows() -> list[dict[str, Any]]:
    """Build complete 24-row Stage 1 dataset (2 models x 2 cases x 6 arms) where all 3 joint arms pass."""
    ctrl_specs = {
        ("af3", "2k_30gd"): (0.991, 0.935, 0.800, 12, 0, 1),
        ("boltz2", "2k_30gd"): (0.690, 0.892, 0.500, 65, 2, 2),
        ("af3", "4k_10fd"): (0.940, 0.910, None, 72, 2, 4),
        ("boltz2", "4k_10fd"): (0.793, 0.875, None, 200, 20, 15),
    }
    rows: list[dict[str, Any]] = []
    for (m, c), (tm, ld, dq, cl, bo, an) in ctrl_specs.items():
        rows.append(_make_row(model=m, case=c, arm="ctrl_bf16", tm=tm, lddt=ld, dockq=dq, clashes=cl, bonds=bo, angles=an))
        rows.append(
            _make_row(
                model=m, case=c, arm="ctrl_z4b4b_bf16_compute",
                tm=tm - 0.002, lddt=ld - 0.002, dockq=None if dq is None else dq - 0.005,
                clashes=cl + 2, bonds=bo + 1, angles=an + 1,
            )
        )
        for idx, ja in enumerate(g77.JOINT_CANDIDATE_PRIORITY):
            rows.append(
                _make_row(
                    model=m, case=c, arm=ja,
                    tm=tm - 0.004 - 0.001 * idx,
                    lddt=ld - 0.004,
                    dockq=None if dq is None else dq - 0.010,
                    clashes=cl + 4 + idx,
                    bonds=bo + 2,
                    angles=an + 3,
                )
            )
        rows.append(
            _make_row(
                model=m, case=c, arm="pos_ctrl_z_4b0b",
                tm=0.160, lddt=0.240, dockq=None if dq is None else 0.040,
                clashes=cl + 450, bonds=bo + 120, angles=an + 180,
                geometry_status="missing_bond",
            )
        )
    return rows


# ------------------------------------------------------------------ 1. De0HostPairStore Parity & Host DMA


def test_de0_host_pair_store_masked_parity_and_bytes() -> None:
    gen = torch.Generator(device="cpu").manual_seed(7701)
    # Non-16-multiple valid grid (N_valid=37) inside padded N_full=48 (exact 65.0 B/pair).
    n_valid, n_full = 37, 48
    z = torch.randn((n_full, n_full, g77.C_PAIR), generator=gen, dtype=torch.float32) * 0.8
    d_idx = torch.arange(n_valid)
    z[d_idx, d_idx, :] *= 15.0
    # Inject massive padded garbage to prove padding-mask zeroing prevents boundary 16x16 tile corruption.
    z[n_valid:, :, :] = 500.0
    z[:, n_valid:, :] = -500.0
    z_orig = z.to(torch.bfloat16).contiguous()

    seq_m = torch.zeros((n_full,), dtype=torch.bool)
    seq_m[:n_valid] = True
    pm = (seq_m[:, None] & seq_m[None, :]).float()

    z_store = z_orig.clone()
    with g77.De0HostPairStore(n_full, torch.device("cpu"), chunk_rows=32) as store:
        store.roundtrip_inplace(z_store, pm)
        stats = store.stats()

    z_ref = gate73.quantize_storage_arm_slice(z_orig, "de0_i4_t16_c1", row_offset=0, valid_mask=(pm > 0.5))

    # Exact 1D BF16 diagonal preservation and strict padded zeroing.
    assert float((z_store[d_idx, d_idx] - z_orig[d_idx, d_idx]).abs().max().item()) == 0.0
    assert float(z_store[~(pm > 0.5)].abs().max().item()) == 0.0

    # Exact parity against gate73 quant_i4_t16_c1_2limb.
    valid_m = pm > 0.5
    rmse_store = float(_rel_rmse(z_store[valid_m], z_orig[valid_m]))
    rmse_ref = float(_rel_rmse(z_ref[valid_m], z_orig[valid_m]))
    assert abs(rmse_store - rmse_ref) <= 1e-4
    assert float(_rel_rmse(z_store[valid_m], z_ref[valid_m])) <= 1e-4

    # Exact 65.0 B/pair host DMA accounting.
    expected_bytes = n_full * n_full * 65
    assert stats["roundtrips"] == 1
    assert stats["host_slab_bytes"] == expected_bytes
    assert stats["host_d2h_bytes"] == expected_bytes
    assert stats["host_h2d_bytes"] == expected_bytes
    assert stats["host_bytes_per_pair"] == 65.0
    assert stats["read_only_hi_bypass"] is False
    assert store.closed is True

    # Closed store must refuse further roundtrips.
    with pytest.raises(RuntimeError):
        store.roundtrip_inplace(z_store, pm)


def test_de0_host_pair_store_unpadded_tail_and_genuine_host_read() -> None:
    gen = torch.Generator(device="cpu").manual_seed(7702)
    # Non-16-multiple unpadded grid (N=37, matching Boltz-2 tail geometry).
    n = 37
    z_orig = (torch.randn((n, n, g77.C_PAIR), generator=gen) * 0.9).to(torch.bfloat16).contiguous()
    pm = torch.ones((n, n), dtype=torch.float32)

    z_rt = z_orig.clone()
    with g77.De0HostPairStore(n, torch.device("cpu"), chunk_rows=32) as store:
        store.roundtrip_inplace(z_rt, pm)
        expected_host = gate75_de0.compute_trial_b3_bytes("de0_i4_t16_c1", n)["host_bytes"]
        assert store.host_d2h_bytes == expected_host
        assert store.host_h2d_bytes == expected_host

    z_ref = gate73.quantize_storage_arm_slice(z_orig, "de0_i4_t16_c1", row_offset=0, valid_mask=torch.ones((n, n), dtype=torch.bool))
    d_idx = torch.arange(n)
    assert float((z_rt[d_idx, d_idx] - z_orig[d_idx, d_idx]).abs().max().item()) == 0.0
    assert float(_rel_rmse(z_rt, z_ref)) <= 1e-4

    # Prove unpack genuinely traverses HostTensor (no hi-only or pack-buffer bypass):
    # zeroing host_lo.data between pack_band_to_host and load_band_from_host must degrade reconstruction.
    with g77.De0HostPairStore(n, torch.device("cpu"), chunk_rows=32) as store:
        pm_band = torch.ones((32, n), dtype=torch.bool)
        hi_bufs = store.pack_band_to_host(0, z_orig[:32], pm_band)
        out_full = store.load_band_from_host(0, hi_bufs, pm_band)
        assert store.host_lo.data is not None
        store.host_lo.data.zero_()
        out_corrupted_host = store.load_band_from_host(0, hi_bufs, pm_band)
        diff = float((out_full.float() - out_corrupted_host.float()).abs().max().item())
        assert diff > 0.02, "mutating host_lo.data must change unpacked output (proves read_only_hi_bypass=False)"


# ------------------------------------------------------------------ 2. FP8 E4M3 QKVP & Pure-Bulk Compute Parity


def test_fp8_qkvp_flash_attention_parity_masking_and_broken_standin() -> None:
    gen = torch.Generator(device="cpu").manual_seed(7703)
    b, h, n_full, n_valid, d = 4, 4, 37, 30, 32
    q = (torch.randn((b, h, n_full, d), generator=gen) * 0.4 + 0.6).to(torch.bfloat16)
    k = (torch.randn((b, h, n_full, d), generator=gen) * 0.4 + 0.6).to(torch.bfloat16)
    v = (torch.randn((b, h, n_full, d), generator=gen) * 0.4 + 0.8).to(torch.bfloat16)
    bias = (torch.randn((h, n_full, n_full), generator=gen) * 0.4).to(torch.bfloat16)
    km = torch.ones((b, n_full), dtype=torch.bool)
    km[:, n_valid:] = False

    for mode in ("where", "additive"):
        ref = reference_attention(q, k, v, bias=bias[None], key_mask=km, mask_mode=mode)
        out = g77.fp8_qkvp_flash_attention(q, k, v, bias=bias, key_mask=km, mask_mode=mode, backend="torch")
        out_nop = g77.fp8_qkvp_flash_attention(q, k, v, bias=bias, key_mask=km, mask_mode=mode, backend="torch", p_fp8=False)
        rel_l2 = float(_rel_rmse(out[:, :, :n_valid, :], ref[:, :, :n_valid, :]))
        assert rel_l2 < 0.02, f"mode={mode} rel_l2={rel_l2} exceeded 0.02"
        # Prove P constant-scale 256.0 FP8 quantization is genuinely active.
        assert float((out[:, :, :n_valid, :].float() - out_nop[:, :, :n_valid, :].float()).abs().max().item()) > 0.0

    # Verify exact agreement with explicit (exp2(s - m + 8.0) -> e4m3fn) / (l * 256.0) single-tile math.
    km4 = km[:, None, :, None]
    kf = torch.where(km4, k.float(), 0.0)
    vf = torch.where(km4, v.float(), 0.0)
    sq = (q.float().abs().amax(dim=-1) / 448.0).clamp_min(1e-12)
    sk = (kf.abs().amax(dim=(-2, -1)) / 448.0).clamp_min(1e-12)
    sv = (vf.abs().amax(dim=-2) / 448.0).clamp_min(1e-12)
    qq = (q.float() / sq.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sq.unsqueeze(-1)
    kq = (kf / sk[:, :, None, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sk[:, :, None, None]
    vq = (vf / sv.unsqueeze(-2)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sv.unsqueeze(-2)
    logits = torch.einsum("bhqd,bhkd->bhqk", qq, kq) / (d**0.5) + bias[None].float()
    logits = logits.masked_fill(~km[:, None, None, :], g77.FLOAT32_MIN)
    m = logits.amax(dim=-1, keepdim=True)
    u = torch.exp(logits - m).masked_fill(~km[:, None, None, :], 0.0)
    l_sum = u.sum(dim=-1, keepdim=True)
    u_fp8 = (u * 256.0).clamp(max=448.0).to(torch.float8_e4m3fn).float() / 256.0
    exact_manual = (torch.einsum("bhqk,bhkd->bhqd", u_fp8, vq) / l_sum).to(torch.bfloat16)
    out_where = g77.fp8_qkvp_flash_attention(q, k, v, bias=bias, key_mask=km, mask_mode="where", backend="torch")
    assert float(_rel_rmse(out_where[:, :, :n_valid, :], exact_manual[:, :, :n_valid, :])) < 1e-3

    # Giant garbage in masked K, V entries (1e6 > E4M3FN dynamic range 2.3e5) must produce 0.0 change
    # (proves K/V masked before quant).
    k_dirty = k.clone()
    v_dirty = v.clone()
    k_dirty[:, :, n_valid:, :] = 1e6
    v_dirty[:, :, n_valid:, :] = -1e6
    out_dirty = g77.fp8_qkvp_flash_attention(q, k_dirty, v_dirty, bias=bias, key_mask=km, mask_mode="where", backend="torch")
    assert float((out_dirty[:, :, :n_valid, :].float() - out_where[:, :, :n_valid, :].float()).abs().max().item()) == 0.0

    # Broken stand-in guard: forgetting to mask K/V before quantizing inflates scales by 1e6,
    # underflowing real entries to 0 in E4M3FN and failing the < 0.02 parity bar catastrophically.
    sk_broken = (k_dirty.float().abs().amax(dim=(-2, -1)) / 448.0).clamp_min(1e-12)
    sv_broken = (v_dirty.float().abs().amax(dim=-2) / 448.0).clamp_min(1e-12)
    kq_bad = (k_dirty.float() / sk_broken[:, :, None, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sk_broken[:, :, None, None]
    vq_bad = (v_dirty.float() / sv_broken.unsqueeze(-2)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sv_broken.unsqueeze(-2)
    ref_where = reference_attention(q, k, v, bias=bias[None], key_mask=km, mask_mode="where")
    broken_out = reference_attention(qq, kq_bad, vq_bad, bias=bias[None].float(), key_mask=km, mask_mode="where")
    assert float(_rel_rmse(broken_out[:, :, :n_valid, :], ref_where[:, :, :n_valid, :])) > 0.5

    # Multi-K-tile non-64-multiple check + all-masked row produces finite zero output (zero NaN).
    km_all_false = km.clone()
    km_all_false[0, :] = False
    out_multi = g77.fp8_qkvp_flash_attention(
        q, k, v, bias=bias, key_mask=km_all_false, mask_mode="where", backend="torch", block_q=16, block_k=16
    )
    assert bool(torch.isfinite(out_multi).all().item())
    assert float(out_multi[0].abs().max().item()) == 0.0


def test_pure_bulk_trimul_and_triattn_orientations_match_conventions() -> None:
    gen = torch.Generator(device="cpu").manual_seed(7704)
    n, c = 20, 32
    blk = _make_synthetic_pf_block(c_pair=c, c_single=16, heads=2, seed=11)
    act = (torch.randn((n, n, c), generator=gen) * 0.5).to(torch.bfloat16)
    seq_m = torch.zeros(n, dtype=torch.bool)
    seq_m[:17] = True
    pm = (seq_m[:, None] & seq_m[None, :]).to(torch.bfloat16)

    # Per-channel NVFP4 quantizer exact match vs gate60.quant_nvfp4 per channel slice.
    x_ch = (torch.randn((c, 12, 20), generator=gen) * 0.7).to(torch.bfloat16)
    q_vec = g77.quant_nvfp4_per_channel(x_ch, group_size=16, use_triton=False)
    q_loop = torch.stack([gate60.quant_nvfp4(x_ch[i], group_size=16) for i in range(c)], dim=0)
    assert float((q_vec.float() - q_loop.float()).abs().max().item()) == 0.0

    # Pure-bulk NVFP4 TriMul outgoing & incoming vs reference.
    for outgoing, tm_w in ((True, blk.pair.triangle_multiplication_outgoing), (False, blk.pair.triangle_multiplication_incoming)):
        ref_upd = reference_triangle_multiplication(act, pm, tm_w, outgoing=outgoing, fast_variance=True)
        q_upd = g77.pure_bulk_nvfp4_triangle_multiplication(
            act.clone(), pm, tm_w, outgoing=outgoing, band_rows=8, backend="torch", fast_variance=True, residual=False
        )
        assert bool(torch.isfinite(q_upd).all().item())
        assert float(_rel_rmse(q_upd[:17, :17], ref_upd[:17, :17])) < 0.25

    # Pure-bulk FP8 & NVFP4 TriAttn across both orientations & both AF3 and Boltz-2 conventions.
    for conv in (AF3_TRUNK_CONVENTIONS, BOLTZ2_TRUNK_CONVENTIONS):
        for transpose, ta_w in ((False, blk.pair.triangle_attention_starting), (True, blk.pair.triangle_attention_ending)):
            ref_a = ops_triangle_attention(
                act.clone(), pm, ta_w, transpose=transpose, band_rows=8, backend="torch", **conv.triangle_attention()
            )
            fp8_a = g77.pure_bulk_triangle_attention(
                act.clone(), pm, ta_w, transpose=transpose, mode="fp8_qkvp_bulk",
                band_rows=8, backend="torch", **conv.triangle_attention(),
            )
            nv4_a = g77.pure_bulk_triangle_attention(
                act.clone(), pm, ta_w, transpose=transpose, mode="nvfp4_qkvp_bulk",
                band_rows=8, backend="torch", **conv.triangle_attention(),
            )
            assert bool(torch.isfinite(fp8_a).all().item())
            assert bool(torch.isfinite(nv4_a).all().item())
            assert float(_rel_rmse(fp8_a[:17, :17], ref_a[:17, :17])) < 0.05


# ------------------------------------------------------------------ 3. Trunk Hooks, Call Counts & Model Rejection


def test_patch_gate77_trunk_call_counts_all_six_arms_and_exception_restore() -> None:
    gen = torch.Generator(device="cpu").manual_seed(7705)
    n, c_pair, c_single = 16, g77.C_PAIR, 32
    base_blk = _make_synthetic_pf_block(c_pair=c_pair, c_single=c_single, heads=4, seed=21)
    # Reuse the same block weights across 16 main blocks and 4 small blocks (fast & zero extra RAM).
    main_blocks = [base_blk] * 16
    small_blocks = [base_blk] * 4
    policy = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=8, trimul_band_rows=8)

    pair0 = (torch.randn((n, n, c_pair), generator=gen) * 0.3).to(torch.bfloat16)
    single0 = (torch.randn((n, c_single), generator=gen) * 0.3).to(torch.bfloat16)
    seq_m = torch.ones((n,), dtype=torch.float32)
    seq_m[13:] = 0.0
    pm = seq_m[:, None] * seq_m[None, :]

    # Expected call counts for 16 main blocks (1 stack entry + 5*16 = 81 Z calls; late20 k20=round(0.2*16)=3 -> 13 quant, 3 exact).
    expected_counts: dict[str, dict[str, int]] = {
        "ctrl_bf16": {
            "z_de0_roundtrips": 0, "z_4b0b_calls": 0,
            "trimul_nvfp4_calls": 0, "triattn_fp8_calls": 0, "triattn_nvfp4_calls": 0,
        },
        "ctrl_z4b4b_bf16_compute": {
            "pf_calls": 1, "pf_bypassed_small": 1, "z_de0_roundtrips": 81, "z_4b0b_calls": 0,
            "trimul_nvfp4_calls": 0, "trimul_passthrough": 40,  # 32 main + 8 small
            "triattn_fp8_calls": 0, "triattn_nvfp4_calls": 0, "triattn_passthrough": 40,
        },
        "joint_z4b4b_nvfp4_trimul_fp8_triattn": {
            "pf_calls": 1, "pf_bypassed_small": 1, "z_de0_roundtrips": 81, "z_4b0b_calls": 0,
            "trimul_nvfp4_calls": 32, "trimul_passthrough": 8,
            "triattn_fp8_calls": 32, "triattn_nvfp4_calls": 0, "triattn_passthrough": 8,
        },
        "joint_z4b4b_nvfp4_all": {
            "pf_calls": 1, "pf_bypassed_small": 1, "z_de0_roundtrips": 81, "z_4b0b_calls": 0,
            "trimul_nvfp4_calls": 32, "trimul_passthrough": 8,
            "triattn_fp8_calls": 0, "triattn_nvfp4_calls": 32, "triattn_passthrough": 8,
        },
        "joint_z4b4b_nvfp4_late20": {
            "pf_calls": 1, "pf_bypassed_small": 1, "z_de0_roundtrips": 81, "z_4b0b_calls": 0,
            "trimul_nvfp4_calls": 26, "trimul_passthrough": 14,  # 6 late main + 8 small
            "triattn_fp8_calls": 0, "triattn_nvfp4_calls": 26, "triattn_passthrough": 14,
        },
        "pos_ctrl_z_4b0b": {
            "pf_calls": 1, "pf_bypassed_small": 1, "z_de0_roundtrips": 0, "z_4b0b_calls": 81,
            "trimul_nvfp4_calls": 0, "trimul_passthrough": 40,
            "triattn_fp8_calls": 0, "triattn_nvfp4_calls": 0, "triattn_passthrough": 40,
        },
    }

    orig_refs = (
        trunk_gpu.pairformer_stack,
        trunk_gpu._pairformer_iteration,
        trunk_gpu.pair_updates,
        trunk_gpu.triangle_multiplication,
        trunk_gpu.triangle_attention,
    )

    for arm in g77.GATE77_ARMS:
        counts: dict[str, int] = {}
        tel: dict[str, Any] = {}
        with g77.patch_gate77_trunk(arm, counts, telemetry=tel, min_blocks=16, chunk_rows=16):
            # Small stack (4 < 16) must bypass quantization completely.
            trunk_gpu.pairformer_stack(
                small_blocks, pair0, single0, pm, seq_m, policy=policy, conventions=AF3_TRUNK_CONVENTIONS
            )
            # Main stack (16 >= 16) must invoke arm-specific storage & compute hooks.
            p_out, s_out = trunk_gpu.pairformer_stack(
                main_blocks, pair0, single0, pm, seq_m, policy=policy, conventions=AF3_TRUNK_CONVENTIONS
            )
            assert bool(torch.isfinite(p_out).all().item())
            assert bool(torch.isfinite(s_out).all().item())

        for k, exp_v in expected_counts[arm.name].items():
            assert counts[k] == exp_v, f"arm={arm.name} count[{k}]={counts[k]} != {exp_v} (all={counts})"

        if arm.z_storage == "de0_i4_t16_c1":
            st = tel["de0_host_store"]
            assert st is not None
            assert st["roundtrips"] == 81
            assert st["host_d2h_bytes"] == 81 * n * n * 65
            assert st["host_h2d_bytes"] == 81 * n * n * 65
        else:
            assert tel["de0_host_store"] is None

        # Hooks must be restored cleanly after every arm.
        assert (
            trunk_gpu.pairformer_stack,
            trunk_gpu._pairformer_iteration,
            trunk_gpu.pair_updates,
            trunk_gpu.triangle_multiplication,
            trunk_gpu.triangle_attention,
        ) == orig_refs

    # Verify clean hook restoration even when an exception is raised inside the context.
    with pytest.raises(RuntimeError, match="forced_boom"):
        with g77.patch_gate77_trunk(g77.GATE77_ARM_MAP["joint_z4b4b_nvfp4_trimul_fp8_triattn"], {}, min_blocks=16):
            assert trunk_gpu.pairformer_stack is not orig_refs[0]
            raise RuntimeError("forced_boom")
    assert (
        trunk_gpu.pairformer_stack,
        trunk_gpu._pairformer_iteration,
        trunk_gpu.pair_updates,
        trunk_gpu.triangle_multiplication,
        trunk_gpu.triangle_attention,
    ) == orig_refs


def test_unsupported_models_and_arms_rejected() -> None:
    assert g77.SUPPORTED_MODELS == ("af3", "boltz2")
    assert g77.parse_models("af3,boltz2") == ("af3", "boltz2")
    for bad in ("openfold3", "af3,openfold3", "boltz1", "", "af3,af3"):
        with pytest.raises(ValueError):
            g77.parse_models(bad)
    with pytest.raises(ValueError):
        g77.validate_models(("openfold3",))
    with pytest.raises(ValueError):
        g77.build_fold_schedule(("openfold3",), ("ctrl_bf16",), ("2k_30gd",), (1,))
    for bad_arm in ("", "unknown_arm", "ctrl_bf16,ctrl_bf16"):
        with pytest.raises(ValueError):
            g77.parse_arms(bad_arm)


# ------------------------------------------------------------------ 4. Stage 1 & Stage 2 Verdicts


def test_stage1_verdict_full_pass_and_priority_ranking() -> None:
    rows = _make_stage1_passing_rows()
    v = g77.evaluate_gate77_stage1_verdict(rows)
    assert v["verdict"] == "GO_STAGE1"
    assert v["go"] is True
    assert v["control_valid"] is True
    assert v["storage_floor_ok"] is True
    assert v["positive_control_present"] is True
    assert v["positive_control_guard_ok"] is True
    assert v["priority_ranking"] == list(g77.JOINT_CANDIDATE_PRIORITY)
    assert v["recommended_arm"] == "joint_z4b4b_nvfp4_trimul_fp8_triattn"
    for ja in g77.JOINT_CANDIDATE_PRIORITY:
        assert v["arm_summaries"][ja]["arm_status"] == "PASS_STAGE1"
        assert v["cells"]["af3/2k_30gd"]["arms"][ja]["delta_vs_storage_floor"] is not None


def test_stage1_verdict_bimodal_lower_basin_unresolved_and_below_basin_hard_fail() -> None:
    # Put all 3 joint arms into the natural lower bimodal basin on boltz2/4k_10fd (TM 0.642 >= 0.625)
    # and af3/2k_30gd (TM 0.854 >= 0.840, DockQ 0.62 >= 0.40) with intact lDDT & geometry.
    rows = _make_stage1_passing_rows()
    for r in rows:
        if r["arm"] in g77.JOINT_CANDIDATE_PRIORITY:
            if (r["model"], r["case"]) == ("boltz2", "4k_10fd"):
                r["tm_score"] = 0.642
            if (r["model"], r["case"]) == ("af3", "2k_30gd"):
                r["tm_score"] = 0.854
                r["dockq_global"] = 0.620
    v = g77.evaluate_gate77_stage1_verdict(rows)
    # Must be UNRESOLVED_BIMODAL_BASIN: NEVER a false pass (go=False), NEVER a false kill (stage2_eligible!).
    assert v["verdict"] == "UNRESOLVED_BIMODAL_BASIN"
    assert v["go"] is False
    assert v["stage2_eligible_arms"] == list(g77.JOINT_CANDIDATE_PRIORITY)
    for ja in g77.JOINT_CANDIDATE_PRIORITY:
        assert v["arm_summaries"][ja]["arm_status"] == "UNRESOLVED_BIMODAL_BASIN"
        assert v["arm_summaries"][ja]["pass"] is False
        assert v["arm_summaries"][ja]["eligible_stage2"] is True
        assert v["cells"]["boltz2/4k_10fd"]["arms"][ja]["cell_status"] == "UNRESOLVED_BIMODAL_BASIN"
        assert v["cells"]["af3/2k_30gd"]["arms"][ja]["cell_status"] == "UNRESOLVED_BIMODAL_BASIN"

    # Drop TM BELOW lower bimodal basin on af3/2k_30gd (< 0.840) for nvfp4_all -> HARD FAIL.
    rows_below = _make_stage1_passing_rows()
    for r in rows_below:
        if r["arm"] == "joint_z4b4b_nvfp4_all" and (r["model"], r["case"]) == ("af3", "2k_30gd"):
            r["tm_score"] = 0.810
        if r["arm"] == "joint_z4b4b_nvfp4_late20" and (r["model"], r["case"]) == ("boltz2", "4k_10fd"):
            r["tm_score"] = 0.590
    v_below = g77.evaluate_gate77_stage1_verdict(rows_below)
    assert v_below["arm_summaries"]["joint_z4b4b_nvfp4_all"]["arm_status"] == "FAIL"
    assert v_below["arm_summaries"]["joint_z4b4b_nvfp4_all"]["eligible_stage2"] is False
    assert v_below["arm_summaries"]["joint_z4b4b_nvfp4_late20"]["arm_status"] == "FAIL"
    assert v_below["arm_summaries"]["joint_z4b4b_nvfp4_trimul_fp8_triattn"]["arm_status"] == "PASS_STAGE1"
    assert v_below["recommended_arm"] == "joint_z4b4b_nvfp4_trimul_fp8_triattn"

    # Unimodal cell (boltz2/2k_30gd) TM drop is HARD FAIL (not bimodal unresolved).
    rows_uni = _make_stage1_passing_rows()
    for r in rows_uni:
        if r["arm"] == "joint_z4b4b_nvfp4_all" and (r["model"], r["case"]) == ("boltz2", "2k_30gd"):
            r["tm_score"] = 0.640  # ctrl is 0.690
    v_uni = g77.evaluate_gate77_stage1_verdict(rows_uni)
    assert v_uni["cells"]["boltz2/2k_30gd"]["arms"]["joint_z4b4b_nvfp4_all"]["cell_status"] == "FAIL"


def test_stage1_verdict_pos_ctrl_guard_storage_floor_and_ccp4_violations() -> None:
    # 1. pos_ctrl_z_4b0b passing on one cell -> NO-GO guard failure.
    rows_pc = _make_stage1_passing_rows()
    for r in rows_pc:
        if r["arm"] == "pos_ctrl_z_4b0b" and (r["model"], r["case"]) == ("af3", "4k_10fd"):
            r["tm_score"] = 0.938
            r["lddt"] = 0.908
            r["clashes_top"] = 74
            r["bond_outliers_top"] = 2
            r["angle_outliers_top"] = 4
            r["geometry_status"] = "ok"
    v_pc = g77.evaluate_gate77_stage1_verdict(rows_pc)
    assert v_pc["positive_control_guard_ok"] is False
    assert v_pc["verdict"] == "NO-GO"
    assert v_pc["go"] is False
    assert v_pc["stage2_eligible_arms"] == []

    # 2. ctrl_z4b4b_bf16_compute failing on one cell -> NO-GO SR-2 storage floor failure.
    rows_sf = _make_stage1_passing_rows()
    for r in rows_sf:
        if r["arm"] == "ctrl_z4b4b_bf16_compute" and (r["model"], r["case"]) == ("boltz2", "2k_30gd"):
            r["lddt"] = 0.850  # drops 0.042 > 0.015
    v_sf = g77.evaluate_gate77_stage1_verdict(rows_sf)
    assert v_sf["storage_floor_ok"] is False
    assert v_sf["verdict"] == "NO-GO"
    assert v_sf["go"] is False

    # 3. CCP4 bond / clash / angle violations -> FAIL even when TM and lDDT are pristine.
    rows_geom = _make_stage1_passing_rows()
    for r in rows_geom:
        if (r["model"], r["case"]) == ("af3", "2k_30gd"):
            if r["arm"] == "joint_z4b4b_nvfp4_trimul_fp8_triattn":
                r["bond_outliers_top"] = 6  # ctrl=0, cap=5 -> FAIL
            elif r["arm"] == "joint_z4b4b_nvfp4_all":
                r["clashes_top"] = 26  # ctrl=12, cap=12*1.25+10=25 -> FAIL
            elif r["arm"] == "joint_z4b4b_nvfp4_late20":
                r["angle_outliers_top"] = 12  # ctrl=1, cap=11 -> FAIL
    v_geom = g77.evaluate_gate77_stage1_verdict(rows_geom)
    assert v_geom["verdict"] == "NO-GO"
    assert v_geom["go"] is False
    for ja in g77.JOINT_CANDIDATE_PRIORITY:
        assert v_geom["cells"]["af3/2k_30gd"]["arms"][ja]["geom_ok"] is False
        assert v_geom["arm_summaries"][ja]["arm_status"] == "FAIL"


def test_stage2_multiseed_verdict_delegates_to_gate74_and_enforces_angles() -> None:
    rows: list[dict[str, Any]] = []
    for m, base_tm, base_ld, base_cl in (("af3", 0.990, 0.940, 15), ("boltz2", 0.690, 0.895, 65)):
        for s in (1, 2, 3, 4, 5):
            jitter = 0.002 * (s - 3)
            rows.append(
                _make_row(
                    model=m, case="2k_30gd", arm="ctrl_bf16", seed=s,
                    tm=base_tm + jitter, lddt=base_ld + 0.001 * (s - 3), dockq=0.75 + 0.005 * (s - 3),
                    clashes=base_cl + s, bonds=1, angles=2,
                )
            )
            rows.append(
                _make_row(
                    model=m, case="2k_30gd", arm="ctrl_z4b4b_bf16_compute", seed=s,
                    tm=base_tm + jitter - 0.001, lddt=base_ld + 0.001 * (s - 3) - 0.001,
                    dockq=0.75 + 0.005 * (s - 3) - 0.002,
                    clashes=base_cl + s + 2, bonds=1, angles=3,
                )
            )
            rows.append(
                _make_row(
                    model=m, case="2k_30gd", arm="joint_z4b4b_nvfp4_trimul_fp8_triattn", seed=s,
                    tm=base_tm + jitter - 0.001, lddt=base_ld + 0.001 * (s - 3) - 0.001,
                    dockq=0.75 + 0.005 * (s - 3) - 0.002,
                    clashes=base_cl + s + 3, bonds=2, angles=4,
                )
            )
            rows.append(
                _make_row(
                    model=m, case="2k_30gd", arm="joint_z4b4b_nvfp4_all", seed=s,
                    tm=base_tm + jitter - 0.001, lddt=base_ld + 0.001 * (s - 3) - 0.001,
                    dockq=0.75 + 0.005 * (s - 3) - 0.002,
                    clashes=base_cl + s + 3, bonds=2, angles=(20 if (m == "af3" and s == 5) else 4),
                )
            )
        rows.append(
            _make_row(
                model=m, case="2k_30gd", arm="pos_ctrl_z_4b0b", seed=1,
                tm=0.15, lddt=0.22, dockq=0.05, clashes=500, bonds=120, angles=180,
                geometry_status="missing_bond",
            )
        )

    v = g77.evaluate_gate77_stage2_verdict(rows, expected_seeds=(1, 2, 3, 4, 5), pos_ctrl_seeds=(1,))
    assert v["verdict"] == "GO"
    assert v["go"] is True
    assert v["margin_origin"] == "measured_multiseed_floor"
    assert v["promoted_arm"] == "joint_z4b4b_nvfp4_trimul_fp8_triattn"
    assert v["candidate_all_pass"]["joint_z4b4b_nvfp4_trimul_fp8_triattn"] is True
    assert v["candidate_all_pass"]["joint_z4b4b_nvfp4_all"] is False  # failed 5/5 angle cap on af3 seed 5


# ------------------------------------------------------------------ 5. CLI, Slurm Wrapper & Vault Boundary


def test_cli_dry_and_check_cpu_exit_zero(tmp_path: Path) -> None:
    p_dry = subprocess.run(
        [sys.executable, str(GATE_SCRIPT), "--stage", "dry", "--out", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_dry.returncode == 0, f"dry failed: {p_dry.stderr}\n{p_dry.stdout}"
    doc_dry = json.loads(p_dry.stdout)
    assert doc_dry["passed"] is True
    assert (tmp_path / "gate77_dry.json").is_file()

    p_chk = subprocess.run(
        [sys.executable, str(GATE_SCRIPT), "--stage", "check", "--device", "cpu"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_chk.returncode == 0, f"check failed: {p_chk.stderr}\n{p_chk.stdout}"
    doc_chk = json.loads(p_chk.stdout)
    assert doc_chk["passed"] is True
    assert doc_chk["de0_host_store"]["passed"] is True
    assert doc_chk["fp8_qkvp_triattn"]["passed"] is True
    assert doc_chk["nvfp4_trimul_quant"]["passed"] is True


def test_slurm_wrapper_syntax_dry_run_and_refusals() -> None:
    p_syntax = subprocess.run(["bash", "-n", str(JOB_SCRIPT)], capture_output=True, text=True, check=False)
    assert p_syntax.returncode == 0, p_syntax.stderr

    # Dry run fold stage: '+' -> ',', all 6 arms, AF3+Boltz-2 only.
    env_fold = {
        **os.environ,
        "G77_DRY_RUN": "1",
        "G77_STAGE": "fold",
        "G77_MODELS": "af3+boltz2",
        "G77_CASES": "2k_30gd+4k_10fd",
        "G77_OUT": "/tmp/g77_dry_test",
    }
    p_fold = subprocess.run(["bash", str(JOB_SCRIPT)], env=env_fold, capture_output=True, text=True, check=False)
    assert p_fold.returncode == 0, p_fold.stderr
    lines = p_fold.stdout.splitlines()
    assert "--stage" in lines and "fold" in lines
    assert "af3,boltz2" in lines
    assert "2k_30gd,4k_10fd" in lines

    # Dry run score stage: bioir-0.2.2 python, --device cpu, --verdict-out.
    env_score = {
        **os.environ,
        "G77_DRY_RUN": "1",
        "G77_STAGE": "score",
        "G77_VERDICT_STAGE": "stage1",
        "G77_CASES": "2k_30gd",
        "G77_MODELS": "af3+boltz2",
        "G77_VERDICT_OUT": "/tmp/g77_dry_test/gate77_s1_2k_verdict.json",
        "G77_OUT": "/tmp/g77_dry_test",
    }
    p_score = subprocess.run(["bash", str(JOB_SCRIPT)], env=env_score, capture_output=True, text=True, check=False)
    assert p_score.returncode == 0, p_score.stderr
    s_lines = p_score.stdout.splitlines()
    assert "bioir-0.2.2/bin/python" in s_lines[0]
    assert "--verdict-out" in s_lines
    assert "/tmp/g77_dry_test/gate77_s1_2k_verdict.json" in s_lines

    # Refusals: OpenFold3 and check_of3 MUST be rejected cleanly.
    p_of3 = subprocess.run(
        ["bash", str(JOB_SCRIPT)],
        env={**os.environ, "G77_DRY_RUN": "1", "G77_STAGE": "fold", "G77_MODELS": "openfold3"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_of3.returncode == 2
    p_chk_of3 = subprocess.run(
        ["bash", str(JOB_SCRIPT)],
        env={**os.environ, "G77_DRY_RUN": "1", "G77_STAGE": "check_of3"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_chk_of3.returncode == 2


def test_zero_vault_path_leakage() -> None:
    forbidden = ("streamfold-note", "1-experiments/", "update-slide/", "weekly-report")
    for path in (GATE_SCRIPT, JOB_SCRIPT, TEST_FILE):
        text = path.read_text(encoding="utf-8")
        for tok in forbidden:
            if path == TEST_FILE:
                # Ignore the literal tuple definition line inside this guard test itself.
                hits = [ln for ln in text.splitlines() if tok in ln and "forbidden = (" not in ln]
            else:
                hits = [ln for ln in text.splitlines() if tok in ln]
            assert not hits, f"vault path token {tok!r} leaked into {path}: {hits}"
