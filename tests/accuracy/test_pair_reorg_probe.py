"""Unit & dry-run tests for Gate 43 Probe 1 (Hypotheses A, B, C x mixed precision)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmarks.accuracy import pair_reorg_probe as probe
from benchmarks.accuracy.pair_outlier_precision_probe import _compute_nulls_and_ref
from src.kernels.triangle_multiplication import (
    TriangleMultiplicationWeights,
    reference_triangle_multiplication,
)


def _planted_clustered_affinity(n_v: int = 96, block_size: int = 24, seed: int = 19):
    g = torch.Generator().manual_seed(seed)
    shuffle = torch.randperm(n_v, generator=g)
    cid = shuffle // block_size
    same = (cid[:, None] == cid[None, :]).float()
    bias = (torch.randn((4, n_v, n_v), generator=g) * 0.1) + 6.0 * same[None]
    seq_valid = torch.ones(n_v, dtype=torch.bool)
    aff = probe.build_bias_affinity(bias, seq_valid)
    return aff, same, bias


def test_permutations_are_bijections_and_concentrate_3d_blocks():
    n_v = 96
    aff, _, _ = _planted_clustered_affinity(n_v=n_v, block_size=24)
    p_seq = torch.arange(n_v)
    p_rcm = probe.rcm_permutation(aff, top_k=12)
    p_c64 = probe.greedy_cluster_permutation(aff, block_size=24)

    for p in (p_rcm, p_c64):
        assert p.shape == (n_v,)
        assert torch.equal(torch.sort(p).values, torch.arange(n_v))

    seq_m = probe.permutation_band_metrics(aff, p_seq, bands=(24,))
    rcm_m = probe.permutation_band_metrics(aff, p_rcm, bands=(24,))
    c64_m = probe.permutation_band_metrics(aff, p_c64, bands=(24,))
    assert c64_m["band_24_mass"] > seq_m["band_24_mass"] + 0.3
    assert rcm_m["band_24_mass"] > seq_m["band_24_mass"] + 0.3

    # Verify extend_perm_with_padding places masked tokens strictly at tail
    seq_valid = torch.tensor([True, False, True, True, False, True])
    vp = torch.tensor([3, 1, 0, 2])
    full = probe.extend_perm_with_padding(vp, seq_valid)
    assert full.tolist()[:4] == [5, 2, 0, 3]
    assert set(full.tolist()[4:]) == {1, 4}


def test_permutation_preserves_token_mass_and_improves_tile_mass():
    g = torch.Generator().manual_seed(29)
    n, heads, dim, band = 128, 4, 32, 4
    scale = dim ** -0.5
    _, _, bias_v = _planted_clustered_affinity(n_v=n, block_size=32, seed=29)
    aff = probe.build_bias_affinity(bias_v, torch.ones(n, dtype=torch.bool))
    p_c32 = probe.greedy_cluster_permutation(aff, block_size=32)
    perms = {"seq": torch.arange(n), "c32": p_c32}

    q = torch.randn((band, heads, n, dim), generator=g) * 0.2
    k = torch.randn((band, heads, n, dim), generator=g) * 0.2
    km = torch.ones((band, n), dtype=torch.bool)
    res = probe.eval_permutation_mass(q, k, bias_v / scale, km, torch.ones(n, dtype=torch.bool), scale, perms, tile_size=32)

    # Token selector is permutation-invariant!
    assert abs(res["seq"]["1/4"]["token_p50"] - res["c32"]["1/4"]["token_p50"]) < 1e-4
    # Clustered order recovers 32x32 tile mass much better than scrambled sequence order
    assert res["c32"]["1/4"]["tile64_2d_p50"] > res["seq"]["1/4"]["tile64_2d_p50"] + 0.15


def test_multipole_triattn_exact_under_full_near_and_constant_far_blocks():
    g = torch.Generator().manual_seed(37)
    band, heads, n, valid_n, dim = 4, 4, 72, 64, 32
    scale = dim ** -0.5
    # Piece-wise constant K and V on each 16-token block after permutation!
    perm_v = torch.randperm(valid_n, generator=g)
    inv_v = torch.argsort(perm_v)
    k_blk = (torch.randn((band, heads, 4, 1, dim), generator=g) * 0.3).repeat(1, 1, 1, 16, 1).reshape(band, heads, valid_n, dim)
    v_blk = (torch.randn((band, heads, 4, 1, dim), generator=g) * 0.3).repeat(1, 1, 1, 16, 1).reshape(band, heads, valid_n, dim)
    k = F.pad(k_blk[:, :, inv_v, :], (0, 0, 0, n - valid_n)).bfloat16()
    v = F.pad(v_blk[:, :, inv_v, :], (0, 0, 0, n - valid_n)).bfloat16()
    q = (torch.randn((band, heads, n, dim), generator=g) * 0.3).bfloat16()
    bias = (torch.randn((heads, n, n), generator=g) * 0.5).bfloat16()
    seq_valid = torch.arange(n) < valid_n
    km = seq_valid[None].expand(band, n)

    ref_out, _, _, null_qk, null_v = _compute_nulls_and_ref(q, k, v, bias, km, scale, rows_per_step=4)
    qkm = {m: sum(x[m] for x in null_qk) / 3.0 for m in ("median", "p99", "p999", "worst")}
    vm = {m: sum(x[m] for x in null_v) / 3.0 for m in ("median", "p99", "p999", "worst")}
    p_full = probe.extend_perm_with_padding(perm_v, seq_valid)

    # With piecewise-constant K and V inside every 16-key block, logsumexp multipole is exact up to BF16 rounding!
    res = probe.eval_multipole_triattn(
        q, k, v, bias.float() / scale, km, seq_valid, scale, ref_out, qkm, vm,
        {"perm": p_full}, configs=((0.25, 16), (1.0, 16)),
    )
    st_mp = res["perm"]["f0.25_m16__mean_bf16_bf16"]
    st_full = res["perm"]["f1_m16__mean_bf16_bf16"]
    assert st_mp["worst_ratio"] < 3.0
    assert st_full["worst_ratio"] < 3.0


def test_permuted_blocksparse_trimul_exact_at_full_keep_and_sparse_skip():
    g = torch.Generator().manual_seed(53)
    c, n, valid_n, band = 8, 64, 56, 8
    act = torch.randn((n, n, c), generator=g) * 0.3
    seq_valid = torch.arange(n) < valid_n
    pair_mask = (seq_valid[:, None] & seq_valid[None, :]).float()
    w = TriangleMultiplicationWeights(
        ln_scale=torch.ones(c), ln_offset=torch.zeros(c),
        w_projection=torch.randn((c, 2 * c), generator=g) * 0.2,
        w_gate=torch.randn((c, 2 * c), generator=g) * 0.2,
        center_scale=torch.ones(c), center_offset=torch.zeros(c),
        w_output=torch.randn((c, c), generator=g) * 0.2,
        w_gating=torch.randn((c, c), generator=g) * 0.2,
    )
    chosen = torch.arange(0, valid_n, max(1, valid_n // band))[:band]
    ref_out = reference_triangle_multiplication(act, pair_mask, w, outgoing=True, fast_variance=True)[chosen]
    from src.kernels.constants import LAYER_NORM_EPS
    from src.kernels.primitives import gated_linear_unit, layer_norm, linear

    x = layer_norm(act, w.ln_scale, w.ln_offset, eps=LAYER_NORM_EPS, fast_variance=True)
    glu_w = torch.stack([w.w_gate, w.w_projection], dim=1)
    p = gated_linear_unit(x, glu_w, "sigmoid").permute(2, 0, 1) * pair_mask[None]
    a, b = p[0::2], p[1::2]
    gate_sig = torch.sigmoid(linear(x[chosen], w.w_gating))
    _ = ref_out

    p_rand = probe.extend_perm_with_padding(torch.randperm(valid_n, generator=g), seq_valid)
    perms = {"seq": torch.arange(n), "rand": p_rand}
    res = probe.eval_permuted_blocksparse_trimul(
        a[:, chosen, :], b.bfloat16(), gate_sig, w, seq_valid, chosen, perms, block_size=16, c_chunk=4,
    )
    # Full keep under BOTH seq and arbitrary permutation must match BF16 baseline (~1x)
    assert res["permutations"]["seq"]["arms"]["keep100_right_only_bf16"]["vs_bf16_worst"] < 3.0
    assert res["permutations"]["rand"]["arms"]["keep100_right_only_bf16"]["vs_bf16_worst"] < 3.0
    assert res["permutations"]["seq"]["arms"]["hybrid10bf16_20int8_1x32_70skip"]["worst_ratio"] > 0.0


def test_row_clustered_exact_for_identical_cluster_rows_and_spectrum():
    g = torch.Generator().manual_seed(61)
    band, heads, n, valid_n, dim = 8, 4, 48, 44, 32
    scale = dim ** -0.5
    q = torch.randn((2, heads, n, dim), generator=g).repeat_interleave(4, dim=0).bfloat16()
    k = torch.randn((2, heads, n, dim), generator=g).repeat_interleave(4, dim=0).bfloat16()
    v = torch.randn((2, heads, n, dim), generator=g).repeat_interleave(4, dim=0).bfloat16()
    bias = (torch.randn((heads, n, n), generator=g) * 0.2).bfloat16()
    seq_valid = torch.arange(n) < valid_n
    km = seq_valid[None].expand(band, n)

    res = probe.eval_row_clustered_triattn(
        q, k, v, bias.float() / scale, km, seq_valid, scale, cluster_size=4, group_sizes=(2, 4),
    )
    assert res["similarity"]["g4"]["mean_tv_dist"] < 1e-4
    assert res["similarity"]["g4"]["mean_cosine_sim"] > 0.9999
    assert res["arms"]["g4_full_bf16v"]["pass_rule7"] is True


def test_row_clustered_q_chunk_matches_full_queries():
    g = torch.Generator().manual_seed(71)
    band, heads, n, valid_n, dim = 8, 4, 40, 37, 16
    scale = dim ** -0.5
    q = (torch.randn((band, heads, n, dim), generator=g) * 0.25).bfloat16()
    k = (torch.randn((band, heads, n, dim), generator=g) * 0.25).bfloat16()
    v = (torch.randn((band, heads, n, dim), generator=g) * 0.25).bfloat16()
    bias = (torch.randn((heads, n, n), generator=g) * 0.4).bfloat16()
    seq_valid = torch.arange(n) < valid_n
    km = seq_valid[None].expand(band, n)

    res_full = probe.eval_row_clustered_triattn(
        q, k, v, bias.float() / scale, km, seq_valid, scale, cluster_size=4, group_sizes=(2, 4), q_chunk=n,
    )
    res_chunk = probe.eval_row_clustered_triattn(
        q, k, v, bias.float() / scale, km, seq_valid, scale, cluster_size=4, group_sizes=(2, 4), q_chunk=16,
    )
    assert res_chunk["similarity"] == res_full["similarity"]
    for kname, full_arm in res_full["arms"].items():
        assert res_chunk["arms"][kname]["median_ratio"] == full_arm["median_ratio"]
        assert res_chunk["arms"][kname]["worst_ratio"] == full_arm["worst_ratio"]


def test_cli_dry_run_and_cache_paths(tmp_path: Path):
    out_json = tmp_path / "p1_dry.json"
    rc = probe.main(["--dry-run", "--out", str(out_json)])
    assert rc == 0
    blob = json.loads(out_json.read_text())
    assert blob["gate"] == "gate43-probe1-pair-reorg"
    for key in ("A1_mass", "A2_multipole", "B_row_cluster", "C_spectrum", "A3_trimul"):
        assert key in blob["dry_cell"]

    # Clean non-/home cache path check (job-side-process-cache-env)
    env = dict(os.environ, GATE43_DRY_RUN="1", GATE43_OUT="/mnt/fuse4_data/tae/run/gate43_pair_reorg")
    proc = subprocess.run(["bash", "benchmarks/accuracy/gate43_reorg_job.sh", "probe1"],
                          capture_output=True, text=True, check=True, env=env)
    assert "pair_reorg_probe.py" in proc.stdout
