"""CPU unit tests for Gate 94 (Level-3 Full-Fold Block Drop vs. Bias-LSE Multipole Attention Gate)."""

from __future__ import annotations

import json
import math
import os
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

from benchmarks.accuracy import gate80_2d_outlier_anatomy as gate80
from benchmarks.accuracy import gate93_multipole_attention_l2_probe as gate93
from benchmarks.accuracy import gate94_multipole_attention_l3_gate as gate94
from src.models.af3 import diffusion as af3_diff
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS
from src.models.boltz2 import atom_attention as boltz2_atom
from src.models.boltz2 import diffusion as boltz2_dm
from src.models.boltz2.trunk import BOLTZ2_TRUNK_CONVENTIONS
from src.ops import attention as attention_ops
from src.runtime.packed_logits import compute_3d_contact_tiles
from src.runtime.policy import FastPolicy
from src.stacks import gpu as trunk_gpu

REPO_ROOT = Path(__file__).resolve().parents[2]
JOB_SCRIPT = REPO_ROOT / "benchmarks" / "cluster" / "gate94_multipole_attention_l3_job.sh"


# ------------------------------------------------------------------ 1. Core Reference Attention & SMEM Budget


@pytest.mark.parametrize("bc", [16, 32])
@pytest.mark.parametrize("dim", [32, 48, 64])
def test_gate94_ref_exact_piecewise_constant_tail_and_transposed_bias(bc: int, dim: int) -> None:
    """Verify <1e-5 piecewise-constant exactness, tail N=77 online-softmax parity, drop vs multipole, and transposed bias."""
    gen = torch.Generator(device="cpu").manual_seed(94100 + bc * 100 + dim)

    # A. Piecewise-constant K, V per block with high-variance bias: Multipole is exact (<1e-5), Drop fails.
    b_cnt, heads, n_pc = 2, 3, bc * 4
    m_pc = n_pc // bc
    q = torch.randn((b_cnt, heads, n_pc, dim), generator=gen) * 0.4
    k = (torch.randn((b_cnt, heads, m_pc, dim), generator=gen) * 0.4).repeat_interleave(bc, dim=2).contiguous()
    v = (torch.randn((b_cnt, heads, m_pc, dim), generator=gen) * 0.8).repeat_interleave(bc, dim=2).contiguous()
    b_raw = torch.randn((heads, n_pc, n_pc), generator=gen) * 2.5
    b_trans = b_raw.transpose(-1, -2)  # non-contiguous transposed view (Boltz-2 ending-node layout!)
    km = torch.ones((b_cnt, n_pc), dtype=torch.bool)
    scale = dim**-0.5

    k_bar, v_bar, blk_cnt = gate94.compute_block_kv_means(k, v, km, block_size=bc)
    q_bar = gate94.compute_block_q_means(q, block_size=bc)
    lse_b = gate94.compute_block_lse_fp32(b_trans, valid_k=km[0], block_size=bc)
    lse_qblk = gate94.compute_qblk_lse_fp32(lse_b, block_size=bc)
    fi, fc, cm, ff = gate94.route_triattn_realistic_lse(
        q_bar, k_bar, lse_qblk, blk_cnt, scale=scale, q_len=n_pc, k_len=n_pc, block_size=bc, fine_frac=0.25
    )
    assert abs(ff - 0.25) < 1e-6

    o_mp_view = gate94.multipole_flash_attention_ref(
        q, k, v, b_trans, k_bar, v_bar, lse_b, fi, fc, cm, km, scale=scale, block_size=bc, drop_cold=False
    )
    o_mp_contig = gate94.multipole_flash_attention_ref(
        q,
        k,
        v,
        b_trans.contiguous(),
        k_bar,
        v_bar,
        lse_b,
        fi,
        fc,
        cm,
        km,
        scale=scale,
        block_size=bc,
        drop_cold=False,
    )
    assert torch.equal(o_mp_view, o_mp_contig)

    o_drop = gate94.multipole_flash_attention_ref(
        q, k, v, b_trans, None, None, None, fi, fc, None, km, scale=scale, block_size=bc, drop_cold=True
    )
    s_ex = torch.einsum("bhqd,bhkd->bhqk", q, k) * scale + b_trans[None]
    o_ex = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(s_ex, dim=-1), v)

    mp_rmse = float((o_mp_view - o_ex).norm().item() / max(float(o_ex.norm().item()), 1e-12))
    dr_rmse = float((o_drop - o_ex).norm().item() / max(float(o_ex.norm().item()), 1e-12))
    assert mp_rmse < 1e-5
    assert dr_rmse > 0.05

    # B. General non-constant K, V at tail length N=77 with masked tail, interior masked key, and an all-masked batch row.
    n_t = 77
    q_t = torch.randn((3, heads, n_t, dim), generator=gen) * 0.4
    k_t = torch.randn((3, heads, n_t, dim), generator=gen) * 0.4
    v_t = torch.randn((3, heads, n_t, dim), generator=gen) * 0.8
    b_t = torch.randn((heads, n_t, n_t), generator=gen) * 1.4
    km_t = torch.ones((3, n_t), dtype=torch.bool)
    km_t[:, 71:] = False
    km_t[:, 5] = False
    km_t[2, :] = False  # fully masked row must produce exact finite 0.0

    m_t = math.ceil(n_t / bc)
    m_qt = math.ceil(n_t / bc)
    fine_mask_t = torch.zeros((3, heads, m_qt, m_t), dtype=torch.bool)
    fine_mask_t[:2, :, :, 0] = True
    fine_mask_t[:2, :, :, m_t - 1] = True
    kb_t, vb_t, cnt_t = gate94.compute_block_kv_means(k_t, v_t, km_t, block_size=bc)
    lse_t = gate94.compute_block_lse_fp32(b_t, valid_k=km_t[0], block_size=bc)
    fi_t, fc_t, _ = gate94.compact_fine_mask(fine_mask_t)
    cm_t = ((~fine_mask_t) & (cnt_t[:, None, None, :] > 0)).to(torch.uint8)

    o_ref = gate94.multipole_flash_attention_ref(
        q_t, k_t, v_t, b_t, kb_t, vb_t, lse_t, fi_t, fc_t, cm_t, km_t, scale=scale, block_size=bc, drop_cold=False
    )
    o_concat = gate93.multipole_attention_direct_concat(
        q_t[:2], k_t[:2], v_t[:2], b_t, km_t[0], fine_mask_t[:2], block_size=bc, scale=scale, cold_mode="lse_b"
    )
    rel_err = float((o_ref[:2] - o_concat).norm().item() / max(float(o_concat.norm().item()), 1e-12))
    assert rel_err < 1e-5
    assert bool(o_ref.isfinite().all().item())
    assert bool(torch.all(o_ref[2] == 0.0).item())


def test_gate94_smem_budget_and_triton_cuda_guard() -> None:
    """All launch configs must fit RTX 4090 SMEM (101,376 B) and triton entrypoint must refuse CPU tensors."""
    for bc in (16, 32):
        for dim in (16, 32, 48, 64):
            for dt in (torch.bfloat16, torch.float16, torch.float32):
                for b_dt in (torch.bfloat16, torch.float32):
                    est = gate94.estimate_multipole_smem_bytes(
                        block_size=bc, head_dim=dim, dtype=dt, bias_dtype=b_dt
                    )
                    assert est <= gate94.RTX_4090_SMEM_BYTES, f"SMEM overflow ({est} B) for bc={bc}, d={dim}, dt={dt}"

    q = torch.randn((1, 2, 32, 32))
    b = torch.zeros((2, 32, 32))
    fi = torch.zeros((1, 2, 1, 1), dtype=torch.int32)
    fc = torch.ones((1, 2, 1), dtype=torch.int32)
    with pytest.raises(ValueError, match="CUDA tensors"):
        gate94.multipole_flash_attention_triton(
            q, q, q, b, None, None, None, fi, fc, None, None, scale=0.25, block_size=32, drop_cold=True
        )


# ------------------------------------------------------------------ 2. Anchor Pinning & Zero Double-Counting


@pytest.mark.parametrize("bc", [16, 32])
def test_gate94_anchor_pinning_zero_double_counting_and_fast_compaction_parity(bc: int) -> None:
    """Pinning |k-j|<=16 and |k-i|<=16 blocks must eliminate anchor leakage with zero double-counting."""
    gen = torch.Generator(device="cpu").manual_seed(94200 + bc)
    b_cnt, heads, n_k, dim, w = 2, 2, 256, 32, 16
    m_cnt = n_k // bc
    row_indices = torch.tensor([31, 129], dtype=torch.long)  # straddles block boundaries!

    # Verify build_triattn_anchor_block_mask covers EVERY key with |k - i| <= w or |k - j| <= w.
    anc_blk = gate94.build_triattn_anchor_block_mask(
        row_indices=row_indices, q_len=n_k, k_len=n_k, block_size=bc, anchor_w=w
    )
    anc_tok = anc_blk.repeat_interleave(bc, dim=1)[:, :n_k, :].repeat_interleave(bc, dim=2)[:, :, :n_k]
    idx = torch.arange(n_k, dtype=torch.long)
    need_i = (idx[None, None, :] - row_indices[:, None, None]).abs() <= w
    need_j = (idx[None, None, :] - idx[None, :, None]).abs() <= w
    assert bool((anc_tok | ~(need_i | need_j)).all().item())

    # Test A: Non-double-counting invariant (Q=0, K=0, B=0 -> uniform 1/N weights; V=1 on anchor regions).
    q0 = torch.zeros((b_cnt, heads, n_k, dim))
    k0 = torch.zeros((b_cnt, heads, n_k, dim))
    b0 = torch.zeros((heads, n_k, n_k))
    v_ind = torch.zeros((b_cnt, heads, n_k, dim))
    for bi, iv in enumerate(row_indices.tolist()):
        v_ind[bi, :, max(0, iv - w) : min(n_k, iv + w + 1), :] = 1.0
    v_ind[:, :, 80:110, :] = 1.0
    km = torch.ones((b_cnt, n_k), dtype=torch.bool)

    kb0, vb0, cnt0 = gate94.compute_block_kv_means(k0, v_ind, km, block_size=bc)
    qb0 = gate94.compute_block_q_means(q0, block_size=bc)
    lse0 = gate94.compute_block_lse_fp32(b0, valid_k=km[0], block_size=bc)
    lse0_q = gate94.compute_qblk_lse_fp32(lse0, block_size=bc)
    fi0, fc0, cm0, _ = gate94.route_triattn_realistic_lse(
        qb0,
        kb0,
        lse0_q,
        cnt0,
        scale=dim**-0.5,
        q_len=n_k,
        k_len=n_k,
        block_size=bc,
        fine_frac=0.25,
        row_indices=row_indices,
        anchor_w=w,
    )
    # Fine and cold masks must be strictly disjoint and cover 100% of blocks!
    fine_recon_cnt = torch.zeros((b_cnt, heads, m_cnt, m_cnt), dtype=torch.int32)
    slot = torch.arange(fi0.shape[-1])
    vs = slot < fc0.unsqueeze(-1)
    fine_recon_cnt.scatter_add_(-1, torch.where(vs, fi0.long(), 0), vs.to(torch.int32))
    fine_recon = fine_recon_cnt > 0
    assert bool((fine_recon & (cm0 != 0)).any().item()) is False
    assert bool((fine_recon | (cm0 != 0)).all().item()) is True
    # Confirm fast compaction path matches general compact_fine_mask identically.
    fi_gen, fc_gen, _ = gate94.compact_fine_mask(fine_recon)
    assert torch.equal(fi0, fi_gen) and torch.equal(fc0, fc_gen)

    o0 = gate94.multipole_flash_attention_ref(
        q0, k0, v_ind, b0, kb0, vb0, lse0, fi0, fc0, cm0, km, scale=dim**-0.5, block_size=bc
    )
    o0_ex = v_ind.mean(dim=2, keepdim=True).expand_as(v_ind)
    assert float((o0 - o0_ex).norm().item() / max(float(o0_ex.norm().item()), 1e-12)) < 1e-5

    # Test B: Piecewise-constant blocks + massive anchor spikes on |k-i|<=w: anchor pinning recovers <1e-5!
    q = torch.randn((b_cnt, heads, n_k, dim), generator=gen) * 0.4
    k = (torch.randn((b_cnt, heads, m_cnt, dim), generator=gen) * 0.3).repeat_interleave(bc, dim=2)
    v = (torch.randn((b_cnt, heads, m_cnt, dim), generator=gen) * 0.7).repeat_interleave(bc, dim=2)
    for bi, iv in enumerate(row_indices.tolist()):
        lo_k, hi_k = max(0, iv - w), min(n_k, iv + w + 1)
        k[bi, :, lo_k:hi_k, :] = torch.randn((heads, hi_k - lo_k, dim), generator=gen) * 9.0
        v[bi, :, lo_k:hi_k, :] = torch.randn((heads, hi_k - lo_k, dim), generator=gen) * 15.0
    bias = torch.randn((heads, n_k, n_k), generator=gen) * 2.0

    kb, vb, cnt = gate94.compute_block_kv_means(k, v, km, block_size=bc)
    qb = gate94.compute_block_q_means(q, block_size=bc)
    lse = gate94.compute_block_lse_fp32(bias, valid_k=km[0], block_size=bc)
    lse_q = gate94.compute_qblk_lse_fp32(lse, block_size=bc)
    fi, fc, cm, _ = gate94.route_triattn_realistic_lse(
        qb,
        kb,
        lse_q,
        cnt,
        scale=dim**-0.5,
        q_len=n_k,
        k_len=n_k,
        block_size=bc,
        fine_frac=0.25,
        row_indices=row_indices,
        anchor_w=w,
    )
    o_pin = gate94.multipole_flash_attention_ref(
        q, k, v, bias, kb, vb, lse, fi, fc, cm, km, scale=dim**-0.5, block_size=bc
    )
    s_ex = torch.einsum("bhqd,bhkd->bhqk", q, k) * (dim**-0.5) + bias[None]
    o_ex = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(s_ex, dim=-1), v)
    assert float((o_pin - o_ex).norm().item() / max(float(o_ex.norm().item()), 1e-12)) < 1e-5


# ------------------------------------------------------------------ 3. Static UINT2 LSE_L Cache & 3D Contacts


@pytest.mark.parametrize("n_len", [64, 77])
def test_gate94_static_u2_lse_cache_and_3d_contact_mask_parity(n_len: int) -> None:
    """Verify static UINT2 LSE_L precompute and exact per-sample parity with compute_3d_contact_tiles."""
    gen = torch.Generator(device="cpu").manual_seed(94300 + n_len)
    bc = 16
    nt = math.ceil(n_len / bc)
    valid = torch.ones((n_len,), dtype=torch.bool)
    valid[n_len - 4 :] = False

    # Two samples with distinct 3D conformations: sample 0 extended chain, sample 1 bent hairpin touching ends.
    c0 = torch.arange(n_len, dtype=torch.float32)[:, None] * torch.tensor([[3.8, 0.0, 0.0]])
    c1 = c0.clone()
    c1[n_len - 8 : n_len - 4] = c1[0:4] + torch.tensor([[0.0, 4.0, 0.0]])  # creates long-range 3D contact!
    c_batched = torch.stack([c0, c1], dim=0)

    # Without self-diag override, per-sample masks must match compute_3d_contact_tiles bit-for-bit.
    m_per = gate94.compute_3d_contact_block_mask(c_batched, valid, block_size=bc, r_cut=12.0, include_self_diag=False)
    assert tuple(m_per.shape) == (2, nt, nt)
    for s, c_s in enumerate((c0, c1)):
        ids_ref = compute_3d_contact_tiles(c_s, valid, r_cut=12.0, tile=bc)
        grid_ref = torch.zeros((nt * nt,), dtype=torch.bool)
        if ids_ref.numel() > 0:
            grid_ref[ids_ref] = True
        assert torch.equal(m_per[s], grid_ref.reshape(nt, nt))
    # Union across samples equals batched compute_3d_contact_tiles; sample 1 has strictly more contacts than sample 0.
    ids_union = compute_3d_contact_tiles(c_batched, valid, r_cut=12.0, tile=bc)
    grid_union = torch.zeros((nt * nt,), dtype=torch.bool)
    grid_union[ids_union] = True
    assert torch.equal(m_per.any(dim=0), grid_union.reshape(nt, nt))
    assert int(m_per[1].sum().item()) > int(m_per[0].sum().item())

    # With self-diag override, even far-apart 200 Å random coords keep all valid diagonal blocks jb == kb.
    c_far = torch.arange(n_len, dtype=torch.float32)[:, None] * torch.tensor([[200.0, 0.0, 0.0]])
    m_diag = gate94.compute_3d_contact_block_mask(c_far, valid, block_size=bc, r_cut=12.0, include_self_diag=True)
    assert bool(m_diag[0].diagonal().all().item())
    assert int(m_diag[0].sum().item()) == nt

    # Static UINT2 LSE_L cache precomputes exact LSE from quantize_u2max_1x32 with zero peak error.
    bias = torch.randn((4, n_len, n_len), generator=gen) * 3.0
    cache = gate94.DiffusionStaticU2LseCache(block_size=bc)
    cache.add_block(0, bias, valid_k=valid)
    u2_expected = gate93.quantize_u2max_1x32(bias, valid_k=valid)
    lse_expected = gate94.compute_block_lse_fp32(u2_expected, valid_k=valid, block_size=bc)
    assert torch.equal(cache.lse_l[0], lse_expected)
    assert cache.l_u2[0].dtype == torch.bfloat16
    assert bool(torch.isfinite(cache.lse_l[0]).all().item())


# ------------------------------------------------------------------ 4. Trunk & Diffusion Hook Wiring (AF3 & Boltz-2)


@pytest.mark.parametrize("model_name,conv", [("af3", AF3_TRUNK_CONVENTIONS), ("boltz2", BOLTZ2_TRUNK_CONVENTIONS)])
@pytest.mark.parametrize(
    "arm_name",
    ["ctrl_bf16", "drop_triattn_bc32_20", "multipole_triattn_bc32_20", "multipole_triattn_bc16_20", "multipole_diff_3d_u2"],
)
def test_gate94_trunk_hooks_af3_and_boltz2_and_small_stack_bypass(model_name: str, conv, arm_name: str) -> None:
    """Trunk hooks fire ONLY on main Pairformer (>=min_blocks), never touch small template/conf stacks or diff-only arms."""
    n_pf, c_p, c_s = 40, 32, 32
    gen = torch.Generator(device="cpu").manual_seed(94401)
    pair0 = (torch.randn((n_pf, n_pf, c_p), generator=gen) * 0.25).to(torch.bfloat16)
    single0 = (torch.randn((n_pf, c_s), generator=gen) * 0.25).to(torch.bfloat16)
    m1d = torch.zeros(n_pf, dtype=torch.float32)
    m1d[:36] = 1.0
    pm = m1d[:, None] * m1d[None, :]
    pair0 = pair0 * pm.unsqueeze(-1).to(torch.bfloat16)

    small_blocks = [gate80._make_synthetic_pf_block(c_pair=c_p, c_single=c_s, heads=4, seed=9450 + i) for i in range(2)]
    main_blocks = [gate80._make_synthetic_pf_block(c_pair=c_p, c_single=c_s, heads=4, seed=9460 + i) for i in range(4)]
    policy = FastPolicy(dtype=torch.bfloat16, backend="torch", band_rows=16, trimul_band_rows=16)

    ref_small_p, ref_small_s = trunk_gpu.pairformer_stack(
        small_blocks, pair0.clone(), single0.clone(), pm, m1d, policy=policy, conventions=conv, inplace=False
    )
    ref_main_p, ref_main_s = trunk_gpu.pairformer_stack(
        main_blocks, pair0.clone(), single0.clone(), pm, m1d, policy=policy, conventions=conv, inplace=False
    )

    orig_pf = trunk_gpu.pairformer_stack
    orig_ta = trunk_gpu.triangle_attention
    tel = gate94.new_gate94_telemetry()
    with gate94.patch_gate94_multipole(arm_name, model_name=model_name, telemetry=tel, min_blocks=4):
        got_small_p, got_small_s = trunk_gpu.pairformer_stack(
            small_blocks, pair0.clone(), single0.clone(), pm, m1d, policy=policy, conventions=conv, inplace=False
        )
        got_main_p, got_main_s = trunk_gpu.pairformer_stack(
            main_blocks, pair0.clone(), single0.clone(), pm, m1d, policy=policy, conventions=conv, inplace=False
        )
    assert trunk_gpu.pairformer_stack is orig_pf and trunk_gpu.triangle_attention is orig_ta
    assert got_main_p.isfinite().all() and got_main_s.isfinite().all()
    # Small template/confidence stack (< min_blocks) stays bit-identical across ALL arms!
    assert torch.equal(got_small_p, ref_small_p) and torch.equal(got_small_s, ref_small_s)

    clean_t = gate94.finalize_gate94_telemetry(tel)
    arm_obj = gate94.GATE94_ARM_MAP[arm_name]
    if arm_obj.triattn_mode == "exact":
        assert torch.equal(got_main_p, ref_main_p) and torch.equal(got_main_s, ref_main_s)
        assert clean_t["triattn_drop_calls"] == 0 and clean_t["triattn_multipole_calls"] == 0
    elif arm_obj.triattn_mode == "drop":
        gate94.verify_gate94_telemetry(arm_obj, clean_t)
        assert clean_t["triattn_drop_calls"] == 8  # 4 blocks x 2 orientations
        assert clean_t["triattn_multipole_calls"] == 0
        assert clean_t["triattn_exact_calls"] == 4  # 2 small blocks x 2 orientations
        assert not torch.equal(got_main_p, ref_main_p)
    else:
        gate94.verify_gate94_telemetry(arm_obj, clean_t)
        assert clean_t["triattn_multipole_calls"] == 8
        assert clean_t["triattn_drop_calls"] == 0
        assert clean_t["triattn_exact_calls"] == 4


def test_gate94_diffusion_hooks_af3_and_boltz2_precompute_noise_regime_and_telemetry() -> None:
    """Verify AF3 & Boltz-2 diffusion hooks: static precompute once, t_hat>16 U2 vs t_hat<=16 exact, causal centroids."""
    gen = torch.Generator(device="cpu").manual_seed(94501)
    tokens, heads, dim = 48, 4, 16
    width = heads * dim
    seq_mask = torch.ones((tokens,), dtype=torch.float32)
    seq_mask[44:] = 0.0
    atom_mask = torch.ones((tokens, 2), dtype=torch.float32)
    atom_mask[44:, :] = 0.0
    batch_af3 = {"seq_mask": seq_mask, "pred_dense_atom_mask": atom_mask}

    # Precomputed static logits: 1 super-block of 2 blocks x [H, T, T] BF16.
    sb_logits = [(torch.randn((2, heads, tokens, tokens), generator=gen) * 2.5).to(torch.bfloat16)]

    @dataclass
    class _FakeStatic:
        token_pair_logits: list[torch.Tensor]

    q_a = torch.randn((tokens, heads, dim), generator=gen) * (dim**-0.5)
    k_a = torch.randn((tokens, heads, dim), generator=gen) * 0.4
    v_a = torch.randn((tokens, heads, dim), generator=gen) * 0.8
    seen_fine_biases: list[torch.Tensor] = []

    orig_mfa = gate94.multipole_flash_attention

    def _spy_mfa(q, k, v, b_fine, *args, **kwargs):
        seen_fine_biases.append(b_fine.detach().clone())
        return orig_mfa(q, k, v, b_fine, *args, **kwargs)

    def _stub_af3_static(p, batch, embeddings, *args, **kwargs):
        return _FakeStatic(token_pair_logits=sb_logits)

    def _stub_af3_dt(p, act, mask, single_cond, pair_cond, *args, **kwargs):
        outs = []
        for blk in range(2):
            outs.append(
                attention_ops.flash_self_attention(
                    q_a, k_a, v_a, seq_mask, sb_logits[0][blk], "torch", mask_mode="additive"
                )
            )
        return sum(outs)

    def _stub_af3_dh(p, pos_noisy, noise_level, batch, embeddings, *args, **kwargs):
        _ = af3_diff.diffusion_transformer(p, pos_noisy, seq_mask, None, None)
        # Return tight folded coordinates (~3.8 Å step) so next step gets real 3D contacts.
        base = torch.arange(tokens, dtype=torch.float32)[:, None, None] * torch.tensor([[[3.8, 0.0, 0.0]]])
        return base.expand(tokens, 2, 3).clone()

    with gate94._patched_attrs(
        [
            (af3_diff, "diffusion_static", _stub_af3_static),
            (af3_diff, "diffusion_head", _stub_af3_dh),
            (af3_diff, "diffusion_transformer", _stub_af3_dt),
            (gate94, "multipole_flash_attention", _spy_mfa),
        ]
    ):
        tel_a = gate94.new_gate94_telemetry()
        pos_far = torch.arange(tokens, dtype=torch.float32)[:, None, None] * torch.tensor([[[100.0, 0.0, 0.0]]])
        pos_far = pos_far.expand(tokens, 2, 3).clone()
        with gate94.patch_gate94_multipole("multipole_diff_3d_u2", model_name="af3", telemetry=tel_a, samples_expected=2):
            _ = af3_diff.diffusion_static(None, batch_af3, None)
            # Step 0 (t_hat = 30 > 16): sample 0 and sample 1 -> fine tiles must read UINT2 L_hi!
            _ = af3_diff.diffusion_head(None, pos_far, torch.tensor(30.0), batch_af3, None)
            _ = af3_diff.diffusion_head(None, pos_far, torch.tensor(30.0), batch_af3, None)
            # Step 1 (t_hat = 4 <= 16): sample 0 and sample 1 -> fine tiles must read exact L!
            _ = af3_diff.diffusion_head(None, pos_far, torch.tensor(4.0), batch_af3, None)
            _ = af3_diff.diffusion_head(None, pos_far, torch.tensor(4.0), batch_af3, None)

        clean_a = gate94.finalize_gate94_telemetry(tel_a)
        gate94.verify_gate94_telemetry("multipole_diff_3d_u2", clean_a, require_both_noise_regimes=True)
        assert clean_a["diff_multipole_calls"] == 8  # 2 steps x 2 samples x 2 blocks
        assert clean_a["diff_high_noise_calls"] == 4
        assert clean_a["diff_low_noise_calls"] == 4
        assert clean_a["triattn_multipole_calls"] == 0 and clean_a["triattn_drop_calls"] == 0
        # High-noise calls (indices 0..3) read UINT2 quantized L_hi; low-noise calls (indices 4..7) read exact sb_logits!
        u2_blk0 = gate93.quantize_u2max_1x32(sb_logits[0][0], valid_k=(seq_mask != 0)).to(torch.bfloat16)
        assert torch.equal(seen_fine_biases[0], u2_blk0)
        assert torch.equal(seen_fine_biases[4], sb_logits[0][0])
        assert not torch.equal(seen_fine_biases[0], seen_fine_biases[4])

    # ---- Boltz-2 Diffusion hooks: precompute once, skip cond.layer_bias on t_hat > 16, exact bias on t_hat <= 16 ----
    layer_bias_calls = [0]
    b2_biases = [torch.randn((1, tokens, tokens, heads), generator=gen) * 2.0 for _ in range(2)]

    class _FakeFold:
        num_layers = 2

    class _FakeCond:
        fold = _FakeFold()
        num_heads = heads
        backend = "torch"
        token_logits_packed = None
        q = torch.zeros((1, tokens, 3))

        def layer_bias(self, layer: int) -> torch.Tensor:
            layer_bias_calls[0] += 1
            return b2_biases[layer]

    class _FakeScope:
        def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
            self._t = tensors

        def child(self, _name: str):
            return self

        def get(self, key: str) -> torch.Tensor:
            return self._t[key]

    b2_scope = _FakeScope(
        {
            "proj_q.weight": torch.randn((width, width), generator=gen) * 0.2,
            "proj_q.bias": torch.zeros((width,)),
            "proj_k.weight": torch.randn((width, width), generator=gen) * 0.2,
            "proj_v.weight": torch.randn((width, width), generator=gen) * 0.2,
            "proj_g.weight": torch.randn((width, width), generator=gen) * 0.2,
            "proj_o.weight": torch.randn((width, width), generator=gen) * 0.2,
        }
    )
    feats_b2 = {
        "token_pad_mask": seq_mask[None],
        "atom_pad_mask": seq_mask[None],
        "atom_to_token_idx": torch.arange(tokens, dtype=torch.long)[None],
    }
    s_b2 = torch.randn((2, tokens, width), generator=gen) * 0.3  # multiplicity = 2 samples!
    noised_b2 = torch.arange(tokens, dtype=torch.float32)[None, :, None].expand(2, tokens, 3) * torch.tensor([[[50.0, 0.0, 0.0]]])

    def _stub_b2_dcond(params, s_trunk, z_trunk, rel, feats, *args, **kwargs):
        return _FakeCond()

    def _stub_b2_dtl(p, a, s, bias, mask, *, num_heads, multiplicity=1, attention_backend="torch"):
        return boltz2_atom.attention_pair_bias(
            p, a, bias, mask, a, num_heads=num_heads, multiplicity=multiplicity, attention_backend=attention_backend
        )

    def _stub_b2_denoise(params, noised, sigma, s_inputs, s_trunk, feats, cond, *args, **kwargs):
        _ = boltz2_dm.token_transformer(b2_scope, s_b2, s_b2, cond, seq_mask[None].expand(2, tokens), multiplicity=2)
        return (torch.arange(tokens, dtype=torch.float32)[None, :, None] * torch.tensor([[[3.8, 0.0, 0.0]]])).expand(2, tokens, 3).clone()

    with gate94._patched_attrs(
        [
            (boltz2_dm, "diffusion_conditioning", _stub_b2_dcond),
            (boltz2_dm, "diffusion_transformer_layer", _stub_b2_dtl),
            (boltz2_dm, "denoise", _stub_b2_denoise),
        ]
    ):
        tel_b = gate94.new_gate94_telemetry()
        with gate94.patch_gate94_multipole("multipole_diff_3d_u2", model_name="boltz2", telemetry=tel_b, samples_expected=2):
            cond = boltz2_dm.diffusion_conditioning(None, None, None, None, feats_b2)
            assert layer_bias_calls[0] == 2  # precomputed ONCE across both layers!
            # Step 0 (t_hat = 30 > 16): skips cond.layer_bias completely, reads cached UINT2 L_hi!
            _ = boltz2_dm.denoise(None, noised_b2, 30.0, None, None, feats_b2, cond)
            assert layer_bias_calls[0] == 2  # ZERO recompute calls on high-noise step!
            # Step 1 (t_hat = 4 <= 16): calls cond.layer_bias for exact L fine tiles!
            _ = boltz2_dm.denoise(None, noised_b2, 4.0, None, None, feats_b2, cond)
            assert layer_bias_calls[0] == 4

        clean_b = gate94.finalize_gate94_telemetry(tel_b)
        gate94.verify_gate94_telemetry("multipole_diff_3d_u2", clean_b, require_both_noise_regimes=True)
        assert clean_b["diff_multipole_calls"] == 4
        assert clean_b["diff_high_noise_calls"] == 2
        assert clean_b["diff_low_noise_calls"] == 2

    # Telemetry guard must catch silent zero-firing hooks and unexpected hooks.
    with pytest.raises(RuntimeError, match="triattn_multipole_calls>0"):
        gate94.verify_gate94_telemetry("multipole_triattn_bc32_20", gate94.new_gate94_telemetry())
    with pytest.raises(RuntimeError, match="triattn_drop_calls>0"):
        gate94.verify_gate94_telemetry("drop_triattn_bc32_20", gate94.new_gate94_telemetry())
    with pytest.raises(RuntimeError, match="0 diff_multipole_calls"):
        gate94.verify_gate94_telemetry("multipole_diff_3d_u2", gate94.new_gate94_telemetry())
    with pytest.raises(RuntimeError, match="unexpectedly fired"):
        gate94.verify_gate94_telemetry("ctrl_bf16", {"triattn_multipole_calls": 1, "triattn_drop_calls": 0, "diff_multipole_calls": 0})


# ------------------------------------------------------------------ 5. Verdict Logic, Report, CLI & Job Script


def _make_l3_row(
    *,
    model: str,
    case: str,
    arm: str,
    seed: int,
    tm: float,
    lddt: float,
    dockq: float,
    bonds: int,
    angles: int,
    clashes: int,
) -> dict:
    return {
        "model": model,
        "case": case,
        "arm": "control_bf16" if arm == "ctrl_bf16" else arm,
        "gate79_arm": arm,
        "seed": seed,
        "status": "fit",
        "coords_finite": True,
        "geometry_status": "ok",
        "tm_score": tm,
        "lddt": lddt,
        "dockq_status": "ok",
        "dockq_global": dockq,
        "clashes_top": clashes,
        "bond_outliers_top": bonds,
        "angle_outliers_top": angles,
    }


def test_gate94_diagnosis_outcomes_and_report_rendering() -> None:
    """Verify GO_L4_MULTIPOLE_KERNEL, REFINE_BC16, NO_GO_MULTIPOLE_L3, INCOMPLETE, and report tables."""
    ctrl = [
        _make_l3_row(model="af3", case="4k_10fd", arm="ctrl_bf16", seed=1, tm=0.92, lddt=0.88, dockq=0.78, bonds=2, angles=4, clashes=10),
        _make_l3_row(model="boltz2", case="4k_10fd", arm="ctrl_bf16", seed=1, tm=0.90, lddt=0.86, dockq=0.75, bonds=5, angles=8, clashes=12),
    ]
    drop_fail = [
        _make_l3_row(model="af3", case="4k_10fd", arm="drop_triattn_bc32_20", seed=1, tm=0.78, lddt=0.74, dockq=0.55, bonds=42, angles=35, clashes=60),
        _make_l3_row(model="boltz2", case="4k_10fd", arm="drop_triattn_bc32_20", seed=1, tm=0.76, lddt=0.72, dockq=0.50, bonds=55, angles=40, clashes=65),
    ]
    mp32_pass = [
        _make_l3_row(model="af3", case="4k_10fd", arm="multipole_triattn_bc32_20", seed=1, tm=0.918, lddt=0.878, dockq=0.775, bonds=3, angles=5, clashes=11),
        _make_l3_row(model="boltz2", case="4k_10fd", arm="multipole_triattn_bc32_20", seed=1, tm=0.896, lddt=0.858, dockq=0.745, bonds=6, angles=9, clashes=13),
    ]
    diff_pass = [
        _make_l3_row(model="af3", case="4k_10fd", arm="multipole_diff_3d_u2", seed=1, tm=0.919, lddt=0.879, dockq=0.778, bonds=2, angles=4, clashes=10),
        _make_l3_row(model="boltz2", case="4k_10fd", arm="multipole_diff_3d_u2", seed=1, tm=0.898, lddt=0.859, dockq=0.748, bonds=5, angles=8, clashes=12),
    ]
    e2e_pass = [
        _make_l3_row(model="af3", case="4k_10fd", arm="multipole_e2e_both", seed=1, tm=0.916, lddt=0.875, dockq=0.772, bonds=3, angles=5, clashes=11),
        _make_l3_row(model="boltz2", case="4k_10fd", arm="multipole_e2e_both", seed=1, tm=0.895, lddt=0.855, dockq=0.742, bonds=6, angles=9, clashes=13),
    ]

    # 1. GO_L4_MULTIPOLE_KERNEL when combined arm passes while Block Drop fails!
    agg_go = gate80.aggregate_multiseed_l3(ctrl + drop_fail + mp32_pass + diff_pass + e2e_pass, seeds=[1])
    diag_go = gate94.diagnose_gate94_l3(agg_go)
    assert diag_go["diagnosis"] == "GO_L4_MULTIPOLE_KERNEL"
    assert diag_go["go"] is True and diag_go["winner"] == "multipole_e2e_both"
    assert diag_go["head_to_head_drop_vs_multipole_bc32"]["drop_pass"] is False
    assert diag_go["head_to_head_drop_vs_multipole_bc32"]["multipole_bc32_pass"] is True
    assert diag_go["head_to_head_drop_vs_multipole_bc32"]["multipole_beats_drop"] is True
    assert diag_go["head_to_head_drop_vs_multipole_bc32"]["drop_delta_tm_median"] == pytest.approx(-0.14, abs=1e-4)
    assert diag_go["head_to_head_drop_vs_multipole_bc32"]["multipole_bc32_delta_tm_median"] == pytest.approx(-0.003, abs=1e-4)
    assert diag_go["head_to_head_drop_vs_multipole_bc32"]["drop_delta_bonds_median"] == pytest.approx(45.0, abs=1e-4)
    assert diag_go["head_to_head_drop_vs_multipole_bc32"]["multipole_bc32_delta_bonds_median"] == pytest.approx(1.0, abs=1e-4)

    # 2. REFINE_BC16 when b_c=32 shows mild drift (still beats Drop!) and b_c=16 is not yet tested.
    mp32_mild_drift = [
        _make_l3_row(model="af3", case="4k_10fd", arm="multipole_triattn_bc32_20", seed=1, tm=0.89, lddt=0.85, dockq=0.74, bonds=10, angles=12, clashes=18),
        _make_l3_row(model="boltz2", case="4k_10fd", arm="multipole_triattn_bc32_20", seed=1, tm=0.87, lddt=0.83, dockq=0.71, bonds=12, angles=15, clashes=20),
    ]
    agg_ref = gate80.aggregate_multiseed_l3(ctrl + drop_fail + mp32_mild_drift + diff_pass, seeds=[1])
    diag_ref = gate94.diagnose_gate94_l3(agg_ref)
    assert diag_ref["diagnosis"] == "REFINE_BC16" and diag_ref["go"] is False

    # 3. NO_GO_MULTIPOLE_L3 when both b_c=32 and b_c=16 AND diff fail.
    mp16_fail = [
        _make_l3_row(model="af3", case="4k_10fd", arm="multipole_triattn_bc16_20", seed=1, tm=0.75, lddt=0.70, dockq=0.48, bonds=50, angles=45, clashes=70),
        _make_l3_row(model="boltz2", case="4k_10fd", arm="multipole_triattn_bc16_20", seed=1, tm=0.74, lddt=0.69, dockq=0.45, bonds=58, angles=48, clashes=75),
    ]
    diff_fail = [
        _make_l3_row(model="af3", case="4k_10fd", arm="multipole_diff_3d_u2", seed=1, tm=0.77, lddt=0.71, dockq=0.50, bonds=48, angles=40, clashes=65),
        _make_l3_row(model="boltz2", case="4k_10fd", arm="multipole_diff_3d_u2", seed=1, tm=0.76, lddt=0.70, dockq=0.49, bonds=52, angles=42, clashes=68),
    ]
    agg_nogo = gate80.aggregate_multiseed_l3(ctrl + drop_fail + mp32_mild_drift + mp16_fail + diff_fail, seeds=[1])
    diag_nogo = gate94.diagnose_gate94_l3(agg_nogo)
    assert diag_nogo["diagnosis"] == "NO_GO_MULTIPOLE_L3" and diag_nogo["go"] is False

    # 4. INCOMPLETE when only ctrl_bf16 is present.
    agg_inc = gate80.aggregate_multiseed_l3(ctrl, seeds=[1])
    assert gate94.diagnose_gate94_l3(agg_inc)["diagnosis"] == "INCOMPLETE"

    # 5. Report rendering includes paired summary, Drop vs. Multipole table, telemetry table, and verdict.
    doc = {
        **agg_go,
        "gate94_diagnosis": diag_go,
        "gate94_telemetry": [
            {
                "model": "af3",
                "case": "4k_10fd",
                "seed": 1,
                "arm": "multipole_e2e_both",
                "triattn_drop_calls": 0,
                "triattn_multipole_calls": 1056,
                "triattn_mean_fine_frac": 0.2031,
                "diff_multipole_calls": 24000,
                "diff_high_noise_calls": 10800,
                "diff_low_noise_calls": 13200,
                "diff_mean_fine_frac": 0.0642,
                "diff_lse_precompute_s": 1.45,
            }
        ],
    }
    report = gate94.render_gate94_report(doc)
    assert "Gate 94 Head-to-Head: Block Drop vs. Bias-LSE Multipole" in report
    assert "Gate 94 Attention Hook Telemetry & Mean Fine-Block Fractions" in report
    assert "GO_L4_MULTIPOLE_KERNEL" in report
    assert "1056" in report and "24000" in report and "0.0642" in report


def test_gate94_cli_check_and_rejects_abbreviations(tmp_path: Path) -> None:
    """CLI --stage check exits 0, writes valid JSON, and rejects abbreviated flags."""
    rc = gate94.main(["--stage", "check", "--device", "cpu", "--out-dir", str(tmp_path)])
    assert rc == 0
    out_json = tmp_path / "gate94_check_summary.json"
    assert out_json.is_file()
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["passed"] is True
    assert doc["smem_budget"]["passed"] is True
    assert doc["piecewise_constant"]["passed"] is True
    assert doc["anchor_excision"]["passed"] is True
    assert all(doc["trunk_hooks"].values())

    with pytest.raises(SystemExit) as exc_info:
        gate94.parse_args(["--st", "check"])
    assert exc_info.value.code == 2


def test_gate94_job_script_syntax_executable_stage_guard_and_cluster_rules() -> None:
    """Cluster Slurm wrapper must be executable, pass bash -n, reject invalid stages, and honor fuse rules."""
    assert JOB_SCRIPT.is_file(), f"missing {JOB_SCRIPT}"
    mode = JOB_SCRIPT.stat().st_mode
    assert bool(mode & stat.S_IXUSR), f"{JOB_SCRIPT} must be executable"

    proc = subprocess.run(["bash", "-n", str(JOB_SCRIPT)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"bash -n failed: {proc.stderr}"

    env = dict(os.environ)
    env["G94_STAGE"] = "invalid_stage"
    bad = subprocess.run(["bash", str(JOB_SCRIPT)], capture_output=True, text=True, check=False, env=env)
    assert bad.returncode == 2 and "invalid G94_STAGE" in bad.stderr

    txt = JOB_SCRIPT.read_text(encoding="utf-8")
    assert 'source "$REPO/benchmarks/cluster/gpu_env.sh"' in txt
    assert "SF_CARD_BUS" in txt
    assert "SF_NODE=fuse3,SF_CARD=pro6000-any" in txt
    assert "gate94_multipole_attention_l3_gate.py" in txt
    assert "drop_triattn_bc32_20+multipole_triattn_bc32_20+multipole_diff_3d_u2+multipole_e2e_both" in txt
    for cache_var in ("TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME", "TORCH_HOME", "HF_HOME", "TORCH_EXTENSIONS_DIR"):
        assert f'{cache_var}="${{{cache_var}:-$SF_DATA/' in txt, f"{cache_var} must live under $SF_DATA"
