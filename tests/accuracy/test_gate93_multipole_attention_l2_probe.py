"""CPU unit tests for Gate 93 (Block Drop vs. Bias-LSE Multipole Attention L2 Probe)."""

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
import torch.nn.functional as F

from benchmarks.accuracy import gate80_2d_outlier_anatomy as gate80
from benchmarks.accuracy import gate93_multipole_attention_l2_probe as gate93
from src.kernels.packed_bias_attention import pack_u2max_and_residuals, unpack_u2max_bias
from src.models.af3 import diffusion as af3_diff
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS
from src.models.boltz2 import atom_attention as boltz2_atom
from src.models.boltz2 import diffusion as boltz2_dm
from src.models.boltz2.trunk import BOLTZ2_TRUNK_CONVENTIONS
from src.ops import attention as attention_ops
from src.ops.triangle import TriangleAttentionBands

REPO_ROOT = Path(__file__).resolve().parents[2]
JOB_SCRIPT = REPO_ROOT / "benchmarks" / "cluster" / "gate93_multipole_attention_l2_job.sh"


# ------------------------------------------------------------------ 1. Piecewise-Constant Exactness


@pytest.mark.parametrize("bc", [16, 32, 64])
def test_gate93_piecewise_constant_blocks_exact_lse_vs_drop_and_mean_b(bc: int) -> None:
    """When K and V are constant per block while B varies wildly, Bias-LSE Multipole is exact (< 1e-5)."""
    gen = torch.Generator(device="cpu").manual_seed(93100 + bc)
    r_rows, heads, dim = 2, 2, 16
    n_k = bc * 4
    m_cnt = n_k // bc

    q = torch.randn((r_rows, heads, n_k, dim), generator=gen) * 0.4
    k_blk = torch.randn((r_rows, heads, m_cnt, dim), generator=gen) * 0.4
    v_blk = torch.randn((r_rows, heads, m_cnt, dim), generator=gen) * 0.9
    k = k_blk.repeat_interleave(bc, dim=2).contiguous()
    v = v_blk.repeat_interleave(bc, dim=2).contiguous()
    bias = torch.randn((heads, n_k, n_k), generator=gen) * 2.5
    km = torch.ones((n_k,), dtype=torch.bool)

    res = gate93.evaluate_multipole_vs_drop_fp32(
        q, k, v, bias, km, block_sizes=(bc,), fine_fracs=(0.25,)
    )
    assert res["anatomy"]["k_block_rel_var"][str(bc)] < 1e-6
    assert res["anatomy"]["v_block_rel_var"][str(bc)] < 1e-6

    for router in ("oracle", "realistic_lse"):
        methods = res["results"][router][str(bc)]["0.25"]["methods"]
        assert methods["multipole_lse_b"]["rel_rmse"] < 1e-5
        assert methods["multipole_lse_b"]["cosine"] >= 0.999999
        assert methods["drop"]["rel_rmse"] > 0.05
        assert methods["multipole_mean_b"]["rel_rmse"] > 0.03
        assert methods["multipole_lse_b"]["rmse_ratio_vs_drop"] >= 1000.0


# ------------------------------------------------------------------ 2. Online-Softmax Merge Equivalence


@pytest.mark.parametrize("n_len,bc", [(77, 16), (77, 32), (77, 64), (64, 16)])
def test_gate93_online_softmax_merge_matches_direct_concat_and_edge_cases(n_len: int, bc: int) -> None:
    """Online-softmax merge must match direct concatenation over [fine_keys, coarse_super_keys] to < 1e-5."""
    gen = torch.Generator(device="cpu").manual_seed(93200 + n_len + bc)
    r_rows, heads, dim = 2, 3, 16
    q = torch.randn((r_rows, heads, n_len, dim), generator=gen)
    k = torch.randn((r_rows, heads, n_len, dim), generator=gen)
    v = torch.randn((r_rows, heads, n_len, dim), generator=gen)
    bias = torch.randn((heads, n_len, n_len), generator=gen) * 1.4
    km = torch.ones((n_len,), dtype=torch.bool)
    km[n_len - 5 :] = False
    km[3] = False  # interior masked key

    m_cnt = math.ceil(n_len / bc)
    n_qblk = math.ceil(n_len / bc)
    fine_mask = torch.zeros((r_rows, heads, n_qblk, m_cnt), dtype=torch.bool)
    fine_mask[:, :, :, 0] = True
    if m_cnt > 2:
        fine_mask[:, :, :, -1] = True

    o_concat = gate93.multipole_attention_direct_concat(
        q, k, v, bias, km, fine_mask, block_size=bc, cold_mode="lse_b"
    )

    pad_k = m_cnt * bc - n_len
    vm = km.unsqueeze(0).expand(r_rows, n_len)
    vm_blk = F.pad(vm, (0, pad_k), value=False).view(r_rows, m_cnt, bc)
    cnt = vm_blk.sum(dim=-1)
    k_bar = (F.pad(k, (0, 0, 0, pad_k)).view(r_rows, heads, m_cnt, bc, dim) * vm_blk[:, None, :, :, None]).sum(
        dim=3
    ) / cnt[:, None, :, None].clamp_min(1)
    v_bar = (F.pad(v, (0, 0, 0, pad_k)).view(r_rows, heads, m_cnt, bc, dim) * vm_blk[:, None, :, :, None]).sum(
        dim=3
    ) / cnt[:, None, :, None].clamp_min(1)
    b_blk = F.pad(bias, (0, pad_k)).view(1, heads, n_len, m_cnt, bc).expand(r_rows, heads, n_len, m_cnt, bc)
    lse_b = gate93._safe_logsumexp(b_blk, vm_blk[:, None, None, :, :].expand_as(b_blk), dim=-1)

    fine_q = fine_mask.repeat_interleave(bc, dim=2)[:, :, :n_len, :]
    fine_tok = fine_q.repeat_interleave(bc, dim=3)[:, :, :, :n_len] & vm[:, None, None, :]
    cold_blk = (~fine_q) & (cnt[:, None, None, :] > 0)
    logits = (torch.einsum("rhqd,rhkd->rhqk", q, k) * (dim**-0.5) + bias[None]).masked_fill(
        ~vm[:, None, None, :], float("-inf")
    )
    s_c = torch.einsum("rhqd,rhmd->rhqm", q, k_bar) * (dim**-0.5) + lse_b

    mf, lf, af = gate93._compute_fine_stats_from_logits(logits, fine_tok, v)
    mc, lc, ac = gate93._compute_coarse_stats_from_logits(s_c, cold_blk, v_bar)
    o_online = gate93.online_softmax_merge(mf, lf, af, mc, lc, ac)

    rel_err = float((o_online - o_concat).norm().item() / max(float(o_concat.norm().item()), 1e-12))
    assert rel_err < 1e-5

    # Edge cases: empty fine, empty coarse, both empty -> zero NaNs and exact identities.
    neg_inf = torch.full_like(mf, float("-inf"))
    zeros_l = torch.zeros_like(lf)
    zeros_a = torch.zeros_like(af)
    only_f = gate93.online_softmax_merge(mf, lf, af, neg_inf, zeros_l, zeros_a)
    only_c = gate93.online_softmax_merge(neg_inf, zeros_l, zeros_a, mc, lc, ac)
    both_empty = gate93.online_softmax_merge(neg_inf, zeros_l, zeros_a, neg_inf, zeros_l, zeros_a)
    assert torch.allclose(only_f, af / lf.unsqueeze(-1), atol=1e-6)
    assert torch.allclose(only_c, ac / lc.unsqueeze(-1), atol=1e-6)
    assert torch.all(both_empty == 0.0) and bool(both_empty.isfinite().all().item())


# ------------------------------------------------------------------ 3. Anchor Excision & Non-Double-Counting


def test_gate93_anchor_excision_no_double_counting_and_exact_spike_recovery() -> None:
    """Anchor excision must exclude |k-i|<=w and |k-j|<=w from cold blocks without double-counting any key."""
    gen = torch.Generator(device="cpu").manual_seed(93301)
    r_rows, heads, n_k, dim, bc, w = 2, 2, 128, 16, 16, 4
    m_cnt = n_k // bc

    # Test A: Non-double-counting invariant for BOTH |k - i| <= w AND |k - j| <= w.
    # Set Q=0, K=0, B=0 so every valid key has exact uniform weight 1/N.
    # Set V=1 on |k - i| <= w AND on a separate range [44, 52] overlapped by |k - j| <= w for queries near 48.
    # If ANY excised key (from either i-anchor or j-anchor) were double-counted in fine + coarse, RMSE would jump >> 0.01!
    q0 = torch.zeros((r_rows, heads, n_k, dim))
    k0 = torch.zeros((r_rows, heads, n_k, dim))
    b0 = torch.zeros((heads, n_k, n_k))
    row_indices = torch.tensor([14, 79], dtype=torch.long)  # straddles block boundaries 16 and 80!
    v_ind = torch.zeros((r_rows, heads, n_k, dim))
    for r_i, i_val in enumerate(row_indices.tolist()):
        v_ind[r_i, :, max(0, i_val - w) : min(n_k, i_val + w + 1), :] = 1.0
    v_ind[:, :, 44:53, :] = 1.0
    km = torch.ones((n_k,), dtype=torch.bool)

    ev_ndc = gate93.evaluate_multipole_vs_drop_fp32(
        q0, k0, v_ind, b0, km, row_indices=row_indices, block_sizes=(bc,), fine_fracs=(0.10, 0.25), anchor_w=w
    )
    for fk in ("0.10", "0.25"):
        for router in ("oracle", "realistic_lse"):
            err_exc = ev_ndc["results"][router][str(bc)][fk]["methods"]["multipole_lse_b_excised"]["rel_rmse"]
            assert err_exc < 1e-5, f"double-counting detected ({router}, fk={fk}): rel_rmse={err_exc}"

    # Test B: Piecewise-constant cold blocks + huge arbitrary spikes on |k-i|<=w + non-uniform bias + subsampled query_indices.
    q = torch.randn((r_rows, heads, 64, dim), generator=gen) * 0.4
    q_idx = torch.cat([torch.arange(0, 32), torch.arange(64, 96)], dim=0)  # global query indices!
    k_base = (torch.randn((r_rows, heads, m_cnt, dim), generator=gen) * 0.3).repeat_interleave(bc, dim=2)
    v_base = (torch.randn((r_rows, heads, m_cnt, dim), generator=gen) * 0.7).repeat_interleave(bc, dim=2)
    for r_i, i_val in enumerate(row_indices.tolist()):
        lo_k, hi_k = max(0, i_val - w), min(n_k, i_val + w + 1)
        k_base[r_i, :, lo_k:hi_k, :] = torch.randn((heads, hi_k - lo_k, dim), generator=gen) * 8.0
        v_base[r_i, :, lo_k:hi_k, :] = torch.randn((heads, hi_k - lo_k, dim), generator=gen) * 15.0
    bias = torch.randn((heads, 64, n_k), generator=gen) * 2.0

    # Compute exact expected diag RMS ratios directly from k_base and v_base.
    k_idx_all = torch.arange(n_k)
    diag_m = k_idx_all[None, :] == row_indices[:, None]
    exp_k_ratio = float(
        k_base[diag_m[:, None, :].expand(r_rows, heads, n_k)].pow(2).mean().sqrt().item()
        / k_base[(~diag_m)[:, None, :].expand(r_rows, heads, n_k)].pow(2).mean().sqrt().item()
    )
    exp_v_ratio = float(
        v_base[diag_m[:, None, :].expand(r_rows, heads, n_k)].pow(2).mean().sqrt().item()
        / v_base[(~diag_m)[:, None, :].expand(r_rows, heads, n_k)].pow(2).mean().sqrt().item()
    )

    ev_sp = gate93.evaluate_multipole_vs_drop_fp32(
        q,
        k_base,
        v_base,
        bias,
        km,
        row_indices=row_indices,
        query_indices=q_idx,
        block_sizes=(bc,),
        fine_fracs=(0.20,),
        anchor_w=w,
    )
    anat = ev_sp["anatomy"]
    assert abs(anat["k_diag_rms_ratio"] - exp_k_ratio) < 1e-5
    assert abs(anat["v_diag_rms_ratio"] - exp_v_ratio) < 1e-5
    assert anat["k_diag_rms_ratio"] > 3.0 and anat["v_diag_rms_ratio"] > 3.0
    assert anat["v_block_rel_var"][str(bc)] > 0.5
    assert anat["v_block_rel_var_excised"][str(bc)] < 1e-5
    for router in ("oracle", "realistic_lse"):
        ms = ev_sp["results"][router][str(bc)]["0.20"]["methods"]
        assert ms["multipole_lse_b_excised"]["rel_rmse"] < 1e-5
        assert ms["multipole_lse_b"]["rel_rmse"] > 0.05


# ------------------------------------------------------------------ 4. UINT2 Peak Preservation, LSE_L & Contact Masks


@pytest.mark.parametrize("n_len", [64, 77])
def test_gate93_uint2_peak_preservation_bit_parity_and_contact_blocks(n_len: int) -> None:
    """Peak-anchored UINT2 must preserve 0.0 peak error, match packed_bias_attention, and drive multipole_lse_uint2."""
    gen = torch.Generator(device="cpu").manual_seed(93400 + n_len)
    heads, dim = 4, 16
    bias = torch.randn((heads, n_len, n_len), generator=gen) * 3.0
    km = torch.ones((n_len,), dtype=torch.bool)
    km[n_len - 3 :] = False

    peak_err = gate93.compute_u2max_peak_error(bias, valid_k=km)
    assert peak_err == 0.0

    u2_rec = gate93.quantize_u2max_1x32(bias, valid_k=km, row_chunk=23)
    packed, _, _ = pack_u2max_and_residuals(bias, valid_k=km, backend="torch")
    u2_ref = unpack_u2max_bias(packed)
    assert torch.equal(u2_rec, u2_ref)

    # Synthetic 3D coordinates forming local contacts (adjacent tokens 3.8 Å apart).
    coords = torch.arange(n_len, dtype=torch.float32)[:, None] * torch.tensor([[3.8, 0.0, 0.0]])
    c_masks = gate93.build_contact_block_masks(coords, km, block_sizes=(16, 32, 64), r_cut=12.0)
    assert set(c_masks.keys()) == {16, 32, 64}
    for bc, cm in c_masks.items():
        nt = math.ceil(n_len / bc)
        assert tuple(cm.shape) == (nt, nt) and cm.dtype == torch.bool
        assert bool(cm.diagonal().all().item())  # every valid diagonal block is in contact

    q = torch.randn((1, heads, n_len, dim), generator=gen) * 0.4
    k = torch.randn((1, heads, n_len, dim), generator=gen) * 0.4
    v = torch.randn((1, heads, n_len, dim), generator=gen) * 0.8
    ev = gate93.evaluate_multipole_vs_drop_fp32(
        q,
        k,
        v,
        bias,
        km,
        block_sizes=(16, 32, 64),
        fine_fracs=(0.10, 0.20, 0.30),
        bias_uint2=u2_rec,
        contact_block_mask=c_masks,
    )
    assert set(ev["contact_block_frac"].keys()) == {"16", "32", "64"}
    for bc in (16, 32, 64):
        assert 0.0 < ev["contact_block_frac"][str(bc)] <= 1.0
        for router in ("oracle", "realistic_lse"):
            for fk in ("0.10", "0.20", "0.30"):
                ms = ev["results"][router][str(bc)][fk]["methods"]
                assert "multipole_lse_uint2" in ms
                assert math.isfinite(ms["multipole_lse_uint2"]["rel_rmse"])
                assert -1.0 <= ms["multipole_lse_uint2"]["cosine"] <= 1.0
        c3d_ms = ev["results"]["contact_3d"][str(bc)]["methods"]
        assert set(c3d_ms.keys()) == {"drop", "multipole_mean_b", "multipole_lse_b", "multipole_lse_uint2"}
        assert math.isfinite(c3d_ms["multipole_lse_uint2"]["rel_rmse"])


# ------------------------------------------------------------------ 5. Tail Lengths, Masked Keys & Chunk Invariance


def test_gate93_tail_length_77_masked_keys_and_chunk_invariance() -> None:
    """Non-multiple tail length N=77 with masked keys and small chunks must match unchunked FP32 and never NaN."""
    gen = torch.Generator(device="cpu").manual_seed(93501)
    r_rows, heads, n_len, dim = 3, 2, 77, 16
    q = torch.randn((r_rows, heads, n_len, dim), generator=gen) * 0.5
    k = torch.randn((r_rows, heads, n_len, dim), generator=gen) * 0.5
    v = torch.randn((r_rows, heads, n_len, dim), generator=gen) * 0.5
    bias = torch.randn((heads, n_len, n_len), generator=gen)
    # Row 0 has trailing masked keys; row 1 masks an entire 16-token block [16:32]; row 2 masks all keys!
    km = torch.ones((r_rows, n_len), dtype=torch.bool)
    km[0, 70:] = False
    km[1, 16:32] = False
    km[2, :] = False
    row_indices = torch.tensor([5, 40, 68], dtype=torch.long)

    ev_unchunked = gate93.evaluate_multipole_vs_drop_fp32(
        q,
        k,
        v,
        bias,
        km,
        row_indices=row_indices,
        block_sizes=(16, 32, 64),
        fine_fracs=(0.10, 0.20, 0.30),
        anchor_w=8,
        q_chunk=256,
        r_chunk=8,
    )
    ev_chunked = gate93.evaluate_multipole_vs_drop_fp32(
        q,
        k,
        v,
        bias,
        km,
        row_indices=row_indices,
        block_sizes=(16, 32, 64),
        fine_fracs=(0.10, 0.20, 0.30),
        anchor_w=8,
        q_chunk=64,
        r_chunk=1,
    )

    anat = ev_chunked["anatomy"]
    assert 0.0 <= anat["mass_near_j_w0"] <= anat["mass_near_j_w16"] <= 1.0
    assert 0.0 <= anat["mass_near_i_w0"] <= anat["mass_near_i_w16"] <= 1.0
    for router in ("oracle", "realistic_lse"):
        for bc in ("16", "32", "64"):
            for fk in ("0.10", "0.20", "0.30"):
                for meth, m_c in ev_chunked["results"][router][bc][fk]["methods"].items():
                    m_u = ev_unchunked["results"][router][bc][fk]["methods"][meth]
                    assert math.isfinite(m_c["rel_rmse"])
                    assert abs(m_c["rel_rmse"] - m_u["rel_rmse"]) < 1e-5
                    assert abs(m_c["cosine"] - m_u["cosine"]) < 1e-5


# ------------------------------------------------------------------ 6. Real-Model Hook Parity & Bit-Identity


@pytest.mark.parametrize("model_name,conv", [("af3", AF3_TRUNK_CONVENTIONS), ("boltz2", BOLTZ2_TRUNK_CONVENTIONS)])
@pytest.mark.parametrize("transpose", [False, True])
def test_gate93_triattn_extraction_matches_triangle_attention_bands(model_name: str, conv, transpose: bool) -> None:
    """_extract_valid_triattn_qkvb must match exact TriangleAttentionBands bias orientation for AF3 & Boltz-2."""
    gen = torch.Generator(device="cpu").manual_seed(93601)
    n, c, heads = 32, 32, 4
    act = (torch.randn((n, n, c), generator=gen) * 0.4).to(torch.float32)
    m1d = torch.zeros(n, dtype=torch.float32)
    m1d[:26] = 1.0
    pm = m1d[:, None] * m1d[None, :]
    pf = gate80._make_synthetic_pf_block(c_pair=c, c_single=c, heads=heads, seed=9362)
    w = pf.pair.triangle_attention_ending if transpose else pf.pair.triangle_attention_starting

    # Compute ground-truth bias via TriangleAttentionBands directly.
    bands = TriangleAttentionBands(
        pm,
        w,
        dtype=act.dtype,
        backend="torch",
        fast_variance=conv.triangle_attention_fast_variance,
        key_mask_swapped=conv.key_mask_swapped,
        bias_from_untransposed=conv.bias_from_untransposed,
        mask_mode=conv.triangle_mask_mode,
    )
    bias_full = bands.new_bias(n, act.device)
    bands.bias_rows(act, bias_full, 0)
    bias_expected = bias_full.transpose(-1, -2) if (transpose and not conv.bias_from_untransposed) else bias_full

    extracted = gate93._extract_valid_triattn_qkvb(
        act, pm, w, transpose=transpose, conventions=conv, sample_rows=8, sample_queries=32, block_unit=16
    )
    assert extracted is not None
    q_s, k_s, v_s, b_s, km_s, r_pos, q_pos, n_valid = extracted
    assert n_valid == 26
    assert tuple(b_s.shape) == (heads, 26, 26)
    assert torch.allclose(b_s, bias_expected[:, :26, :26], atol=1e-5)
    assert tuple(q_s.shape) == (8, heads, 26, c // heads)
    assert tuple(k_s.shape) == (8, heads, 26, c // heads)
    assert tuple(v_s.shape) == (8, heads, 26, c // heads)
    assert bool(km_s.all().item())


def test_gate93_diffusion_hooks_af3_and_boltz2_bit_identity_and_capture() -> None:
    """AF3 & Boltz-2 Diffusion TokenAttn observers must keep bit-identity and capture UINT2 + 3D contacts."""
    gen = torch.Generator(device="cpu").manual_seed(93701)
    n, heads, dim = 40, 4, 16
    width = heads * dim

    # ---- AF3 Diffusion Hook (both pair_logits store mode and bias_rows recompute mode) ----
    q_af3 = torch.randn((n, heads, dim), generator=gen) * (dim**-0.5)
    k_af3 = torch.randn((n, heads, dim), generator=gen)
    v_af3 = torch.randn((n, heads, dim), generator=gen)
    mask_af3 = torch.zeros((n,), dtype=torch.float32)
    mask_af3[:36] = 1.0
    logits_af3 = torch.randn((heads, n, n), generator=gen) * 1.2
    pos_af3 = torch.randn((n, 24, 3), generator=gen) * 5.0
    batch_af3 = {
        "pred_dense_atom_mask": torch.ones((n, 24), dtype=torch.float32),
        "seq_mask": mask_af3,
    }
    batch_af3["pred_dense_atom_mask"][36:, :] = 0.0

    def _stub_af3_dt(p, act, mask, single_cond, pair_cond, *, num_blocks=2, use_bias_rows=False):
        out = act
        for b in range(num_blocks):
            if use_bias_rows:
                out = attention_ops.flash_self_attention(
                    q_af3, k_af3, v_af3, mask, None, "torch",
                    mask_mode="additive", bias_rows=lambda rows: logits_af3[:, rows, :], query_band_rows=16,
                )
            else:
                out = attention_ops.flash_self_attention(
                    q_af3, k_af3, v_af3, mask, logits_af3, "torch", mask_mode="additive"
                )
        return out

    def _stub_af3_dh(p, positions_noisy, noise_level, batch, embeddings, *, use_bias_rows=False):
        _ = af3_diff.diffusion_transformer(
            None, positions_noisy[:, 0, :], batch["seq_mask"], None, None, num_blocks=2, use_bias_rows=use_bias_rows
        )
        return positions_noisy * 0.5

    for use_br in (False, True):
        with gate93._patched_attrs([(af3_diff, "diffusion_head", _stub_af3_dh), (af3_diff, "diffusion_transformer", _stub_af3_dt)]):
            ref_0 = af3_diff.diffusion_head(None, pos_af3, torch.tensor(32.0), batch_af3, {}, use_bias_rows=use_br)
            ref_1 = af3_diff.diffusion_head(None, pos_af3, torch.tensor(4.0), batch_af3, {}, use_bias_rows=use_br)

            tri_obs, diff_obs = [], []
            pstate = {"phase": "diffusion"}
            with gate93.patch_gate93_observers(
                model_name="af3",
                total_passes_expected=1,
                num_steps_expected=2,
                sample_rows=4,
                sample_queries=32,
                block_sizes=(16, 32),
                fine_fracs=(0.20,),
                anchor_w=4,
                triattn_observations=tri_obs,
                diff_observations=diff_obs,
                phase_state=pstate,
                diff_sample_steps=(0, 1),
                diff_sample_blocks=(0, 1),
            ):
                got_0 = af3_diff.diffusion_head(None, pos_af3, torch.tensor(32.0), batch_af3, {}, use_bias_rows=use_br)
                got_1 = af3_diff.diffusion_head(None, pos_af3, torch.tensor(4.0), batch_af3, {}, use_bias_rows=use_br)
            assert torch.equal(got_0, ref_0) and torch.equal(got_1, ref_1)
            assert len(diff_obs) == 4
            assert {o["noise_regime"] for o in diff_obs} == {"high_noise", "low_noise"}
            assert all("multipole_lse_uint2" in o["results"]["realistic_lse"]["16"]["0.20"]["methods"] for o in diff_obs)
            assert all("contact_3d" in o["results"] for o in diff_obs)

    # ---- Boltz-2 Diffusion Hook (unscaled Q/K/V and [1, N, N, H] bias layout) ----
    class _FakeScope:
        def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
            self._t = tensors

        def get(self, key: str) -> torch.Tensor:
            return self._t[key]

    @dataclass
    class _FakeFold:
        num_layers: int

    @dataclass
    class _FakeCond:
        fold: _FakeFold

    b2_scope = _FakeScope(
        {
            "proj_q.weight": torch.randn((width, width), generator=gen) * 0.2,
            "proj_q.bias": torch.randn((width,), generator=gen) * 0.1,
            "proj_k.weight": torch.randn((width, width), generator=gen) * 0.2,
            "proj_v.weight": torch.randn((width, width), generator=gen) * 0.2,
            "proj_g.weight": torch.randn((width, width), generator=gen) * 0.2,
            "proj_o.weight": torch.randn((width, width), generator=gen) * 0.2,
        }
    )
    s_b2 = torch.randn((1, n, width), generator=gen)
    bias_b2 = torch.randn((1, n, n, heads), generator=gen) * 1.2
    km_b2 = mask_af3[None, :]
    noised_b2 = torch.randn((1, n, 3), generator=gen) * 4.0
    feats_b2 = {
        "atom_pad_mask": mask_af3[None, :],
        "token_pad_mask": mask_af3[None, :],
        "atom_to_token_idx": torch.arange(n, dtype=torch.long)[None, :],
    }
    cond_b2 = _FakeCond(fold=_FakeFold(num_layers=2))

    def _stub_b2_tt(p, a, s, cond, mask, *, multiplicity=1, packed_logit_blocks=None):
        out = a
        for _ in range(cond.fold.num_layers):
            out = boltz2_atom.attention_pair_bias(
                b2_scope, out, bias_b2, mask, out, num_heads=heads, multiplicity=multiplicity
            )
        return out

    def _stub_b2_denoise(params, noised, sigma, s_inputs, s_trunk, feats, cond):
        _ = boltz2_dm.token_transformer(None, s_b2, s_b2, cond, km_b2, multiplicity=1)
        return noised * 0.5

    with gate93._patched_attrs([(boltz2_dm, "denoise", _stub_b2_denoise), (boltz2_dm, "token_transformer", _stub_b2_tt)]):
        ref_b0 = boltz2_dm.denoise(None, noised_b2, 24.0, None, None, feats_b2, cond_b2)
        ref_b1 = boltz2_dm.denoise(None, noised_b2, 2.0, None, None, feats_b2, cond_b2)

        tri_obs, diff_obs = [], []
        pstate = {"phase": "diffusion"}
        with gate93.patch_gate93_observers(
            model_name="boltz2",
            total_passes_expected=1,
            num_steps_expected=2,
            sample_rows=4,
            sample_queries=32,
            block_sizes=(16, 32),
            fine_fracs=(0.20,),
            anchor_w=4,
            triattn_observations=tri_obs,
            diff_observations=diff_obs,
            phase_state=pstate,
            diff_sample_steps=(0, 1),
            diff_sample_blocks=(0, 1),
        ):
            got_b0 = boltz2_dm.denoise(None, noised_b2, 24.0, None, None, feats_b2, cond_b2)
            got_b1 = boltz2_dm.denoise(None, noised_b2, 2.0, None, None, feats_b2, cond_b2)
        assert torch.equal(got_b0, ref_b0) and torch.equal(got_b1, ref_b1)
        assert len(diff_obs) == 4
        assert {o["model"] for o in diff_obs} == {"boltz2"}
        assert {o["noise_regime"] for o in diff_obs} == {"high_noise", "low_noise"}
        assert all("multipole_lse_uint2" in o["results"]["realistic_lse"]["16"]["0.20"]["methods"] for o in diff_obs)
        assert all("contact_3d" in o["results"] for o in diff_obs)


# ------------------------------------------------------------------ 7. Verdict Logic & Report Rendering


def _synthetic_cell(*, trunk_ratio: float, trunk_cos: float, diff_bf16_ratio: float, diff_bf16_cos: float, diff_u2_ratio: float, diff_u2_cos: float) -> dict:
    def _grid(methods_spec: dict[str, tuple[float, float, float]]) -> dict:
        out = {}
        for router in ("oracle", "realistic_lse"):
            out[router] = {}
            for bc in ("16", "32", "64"):
                out[router][bc] = {
                    "0.20": {
                        "fine_mass_recall_median": 0.72,
                        "methods": {
                            m: {
                                "count": 4,
                                "rel_rmse_median": rmse,
                                "cosine_median": cos,
                                "max_abs_err_median": rmse * 2.0,
                                "rmse_ratio_vs_drop_median": ratio,
                            }
                            for m, (rmse, cos, ratio) in methods_spec.items()
                        },
                    }
                }
        return out

    tri_grid = _grid(
        {
            "drop": (0.20, 0.96, 1.0),
            "multipole_mean_b": (0.14, 0.98, 1.43),
            "multipole_lse_b": (0.20 / max(trunk_ratio, 1e-6), trunk_cos, trunk_ratio),
            "multipole_lse_b_excised": (0.20 / max(trunk_ratio, 1e-6), trunk_cos, trunk_ratio),
        }
    )
    diff_grid = _grid(
        {
            "drop": (0.24, 0.95, 1.0),
            "multipole_mean_b": (0.16, 0.975, 1.50),
            "multipole_lse_b": (0.24 / max(diff_bf16_ratio, 1e-6), diff_bf16_cos, diff_bf16_ratio),
            "multipole_lse_uint2": (0.24 / max(diff_u2_ratio, 1e-6), diff_u2_cos, diff_u2_ratio),
        }
    )
    return {
        "tokens": 3802,
        "recycles": 10,
        "steps": 200,
        "samples": 1,
        "wall_s": 120.5,
        "peak_allocated_gib": 21.3,
        "peak_reserved_gib": 24.0,
        "coords_finite": True,
        "triattn_summary": {
            "num_observations": 32,
            "num_blocks": 48,
            "anatomy_median": {
                "k_diag_rms_ratio": 1.45,
                "v_diag_rms_ratio": 1.62,
                "mass_near_j_w0": 0.08,
                "mass_near_j_w16": 0.34,
                "mass_near_i_w0": 0.06,
                "mass_near_i_w16": 0.22,
                "v_block_rel_var": {"16": 0.62, "32": 0.71, "64": 0.79},
                "v_block_rel_var_excised": {"16": 0.58, "32": 0.68, "64": 0.76},
            },
            "groups": {
                "all": {"count": 32, "metrics": tri_grid},
                "middle_block": {"block_idx": 31, "count": 4, "metrics": tri_grid},
                "late_sparse_blocks": {"block_cutoff": 38, "count": 12, "metrics": tri_grid},
            },
        },
        "diff_summary": {
            "num_observations": 25,
            "regimes": {
                "all": {"count": 25, "metrics": diff_grid, "contact_3d": {}},
                "high_noise_gt16": {"count": 15, "metrics": diff_grid, "contact_3d": {}},
                "low_noise_le16": {"count": 10, "metrics": diff_grid, "contact_3d": {}},
            },
        },
    }


def test_gate93_verdict_four_outcomes_bar_edges_and_report_rendering() -> None:
    """Verify all 4 verdict outcomes, strict >=2.0x AND cosine>=0.99 gates, and Markdown Tables 1-3."""
    c_both = _synthetic_cell(
        trunk_ratio=2.5, trunk_cos=0.994, diff_bf16_ratio=3.1, diff_bf16_cos=0.996, diff_u2_ratio=2.4, diff_u2_cos=0.992
    )
    v_both = gate93.compute_gate93_verdict({"af3/4k_10fd": c_both})
    assert v_both["verdict"] == "GO_MULTIPOLE_BOTH"
    assert v_both["trunk_go"] is True and v_both["diff_go"] is True and v_both["diff_uint2_go"] is True

    c_diff_only = _synthetic_cell(
        trunk_ratio=1.5, trunk_cos=0.995, diff_bf16_ratio=2.6, diff_bf16_cos=0.993, diff_u2_ratio=2.2, diff_u2_cos=0.991
    )
    v_diff = gate93.compute_gate93_verdict({"af3/4k_10fd": c_diff_only})
    assert v_diff["verdict"] == "GO_MULTIPOLE_DIFF_ONLY"
    assert v_diff["trunk_go"] is False and v_diff["diff_go"] is True

    c_trunk_only = _synthetic_cell(
        trunk_ratio=2.3, trunk_cos=0.992, diff_bf16_ratio=2.8, diff_bf16_cos=0.985, diff_u2_ratio=2.4, diff_u2_cos=0.982
    )
    # Cosine < 0.99 must fail diffusion even when ratio >= 2.0x!
    v_trunk = gate93.compute_gate93_verdict({"af3/4k_10fd": c_trunk_only})
    assert v_trunk["verdict"] == "GO_MULTIPOLE_TRUNK_ONLY"
    assert v_trunk["trunk_go"] is True and v_trunk["diff_go"] is False

    c_nogo = _synthetic_cell(
        trunk_ratio=1.99, trunk_cos=0.999, diff_bf16_ratio=1.8, diff_bf16_cos=0.999, diff_u2_ratio=1.4, diff_u2_cos=0.999
    )
    v_nogo = gate93.compute_gate93_verdict({"af3/4k_10fd": c_nogo})
    assert v_nogo["verdict"] == "NO_GO_MULTIPOLE"

    # Mixed 2-model cells: if one model fails trunk, trunk_go must be False.
    v_mixed = gate93.compute_gate93_verdict({"af3/4k_10fd": c_both, "boltz2/4k_10fd": c_diff_only})
    assert v_mixed["verdict"] == "GO_MULTIPOLE_DIFF_ONLY"

    report = gate93.render_gate93_report(
        {
            "commit": "abc1234",
            "hostname": "fuse3",
            "gpu_name": "RTX PRO 6000",
            "sf_card_bus": "38:00.0",
            "backend": "cute",
            "seed": 1,
            "samples": 1,
            "sample_rows": 32,
            "sample_queries": 256,
            "anchor_w": 16,
            "cells": {"af3/4k_10fd": c_both},
            "verdict": v_both,
        }
    )
    assert "Table 1: Post-LayerNorm Trunk `TriAttn` Anatomy" in report
    assert "Table 2: Trunk `TriAttn` Multipole vs. Drop" in report
    assert "Table 3: Diffusion `TokenAttn` Multipole" in report
    assert "GO_MULTIPOLE_BOTH" in report
    assert "dense mid (blk 31)" in report
    assert "`t_hat > 16 Å`" in report and "`t_hat <= 16 Å`" in report


# ------------------------------------------------------------------ 8. CLI Check & Cluster Job Script


def test_gate93_stage_check_cli_and_rejects_abbreviations(tmp_path: Path) -> None:
    """CLI --stage check must exit 0, write valid JSON, and reject abbreviated long flags."""
    rc = gate93.main(["--stage", "check", "--device", "cpu", "--out-dir", str(tmp_path)])
    assert rc == 0
    out_json = tmp_path / "gate93_check_summary.json"
    assert out_json.is_file()
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["passed"] is True
    assert doc["piecewise_constant_exactness"]["passed"] is True
    assert doc["online_softmax_merge_equivalence"]["passed"] is True
    assert doc["anchor_excision"]["passed"] is True
    assert doc["uint2_peak_and_lse"]["passed"] is True
    assert all(doc["trunk_hook_bit_identity"].values())

    with pytest.raises(SystemExit) as exc_info:
        gate93.parse_args(["--st", "check"])
    assert exc_info.value.code == 2


def test_gate93_job_script_syntax_executable_stage_guard_and_cluster_rules() -> None:
    """Cluster Slurm wrapper must be executable, pass bash -n, reject invalid stages, and honor fuse rules."""
    assert JOB_SCRIPT.is_file(), f"missing {JOB_SCRIPT}"
    mode = JOB_SCRIPT.stat().st_mode
    assert bool(mode & stat.S_IXUSR), f"{JOB_SCRIPT} must be executable"

    proc = subprocess.run(["bash", "-n", str(JOB_SCRIPT)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"bash -n failed: {proc.stderr}"

    env = dict(os.environ)
    env["G93_STAGE"] = "invalid_stage"
    bad = subprocess.run(["bash", str(JOB_SCRIPT)], capture_output=True, text=True, check=False, env=env)
    assert bad.returncode == 2 and "invalid G93_STAGE" in bad.stderr

    txt = JOB_SCRIPT.read_text(encoding="utf-8")
    assert 'source "$REPO/benchmarks/cluster/gpu_env.sh"' in txt
    assert "SF_CARD_BUS" in txt
    assert "SF_NODE=fuse3,SF_CARD=pro6000-any" in txt
    assert "gate93_multipole_attention_l2_probe.py" in txt
    assert "G93_SAMPLE_ROWS" in txt and "G93_SAMPLES" in txt
    for cache_var in ("TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME", "TORCH_HOME", "HF_HOME", "TORCH_EXTENSIONS_DIR"):
        assert f'{cache_var}="${{{cache_var}:-$SF_DATA/' in txt, f"{cache_var} must live under $SF_DATA"
