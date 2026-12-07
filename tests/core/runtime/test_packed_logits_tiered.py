"""Tests for residual-pruned and head-tiered ``PackedLogitWriter`` / ``PackedLogitSession`` runtime."""

from __future__ import annotations

import importlib.util
import math

import pytest
import torch

from src.kernels.packed_bias_attention import (
    BIAS_TIER_INT4,
    BIAS_TIER_U2_3D,
    BIAS_TIER_U2_ONLY,
    PACKED_BIAS_GROUP,
    PACKED_BIAS_TILE,
    PackedTieredBias,
    SparseResidualTiles,
    pack_int4_bias,
    pack_int4_bias_rows,
    pack_u2max_and_residual_rows,
    pack_u2max_and_residuals,
    packed_bias_attention,
    padded_size,
    unpack_int4_bias,
    unpack_tiered_bias,
    unpack_u2max_bias,
)
from src.runtime.offload_events import Recorder, set_recorder
from src.runtime.packed_logits import (
    DEFAULT_LOCAL_BAND_TILES,
    PackedLogitSession,
    PackedLogitWriter,
    build_sparse_tile_tables,
    prune_active_tiles_by_residual,
    rank_head_tiers,
    score_head_residuals,
)

_TRITON = importlib.util.find_spec("triton") is not None
needs_cuda_triton = pytest.mark.skipif(
    not (_TRITON and torch.cuda.is_available()),
    reason="needs CUDA and Triton",
)


def test_rank_head_tiers_deterministic_and_validated():
    scores = [
        [0.1, 0.9, 0.5, 0.5],
        [0.8, 0.2, 0.5, 0.4],
    ]
    grid, counts = rank_head_tiers(scores, int4_frac=0.25, u2_3d_frac=0.375)
    assert counts == {"int4": 2, "u2_3d": 3, "u2_only": 3, "total": 8}
    # Top 2 scores are (0,1)=0.9 and (1,0)=0.8 -> INT4.
    assert grid[0][1] == BIAS_TIER_INT4 and grid[1][0] == BIAS_TIER_INT4
    # Next 3 are the three 0.5 ties -> (0,2), (0,3), (1,2) deterministically.
    assert grid[0][2] == BIAS_TIER_U2_3D and grid[0][3] == BIAS_TIER_U2_3D and grid[1][2] == BIAS_TIER_U2_3D
    assert grid[0][0] == BIAS_TIER_U2_ONLY and grid[1][1] == BIAS_TIER_U2_ONLY and grid[1][3] == BIAS_TIER_U2_ONLY

    grid0, counts0 = rank_head_tiers(scores, int4_frac=0.0, u2_3d_frac=0.0)
    assert counts0 == {"int4": 0, "u2_3d": 0, "u2_only": 8, "total": 8}
    assert all(cell == BIAS_TIER_U2_ONLY for row in grid0 for cell in row)

    with pytest.raises(ValueError, match="at least 1 block"):
        rank_head_tiers([])
    with pytest.raises(ValueError, match="tier fractions"):
        rank_head_tiers(scores, int4_frac=0.7, u2_3d_frac=0.5)
    with pytest.raises(ValueError, match="non-finite"):
        rank_head_tiers([[1.0, float("nan")]])


def test_prune_active_tiles_by_residual():
    ids = torch.tensor([1, 3, 5, 7, 9], dtype=torch.long)
    res_max = torch.tensor([0.0, 2.0, 0.0, 5.0, 0.0, 5.0, 0.0, 1.0, 0.0, 4.0])
    kept = prune_active_tiles_by_residual(ids, res_max, keep_frac=0.5)  # ceil(2.5) = 3 -> ids {3, 5, 9} sorted
    assert torch.equal(kept, torch.tensor([3, 5, 9], dtype=torch.long))
    assert torch.equal(prune_active_tiles_by_residual(torch.empty(0, dtype=torch.long), res_max, keep_frac=0.3), torch.empty(0, dtype=torch.long))
    assert torch.equal(prune_active_tiles_by_residual(ids, res_max, keep_frac=1.0), ids)
    with pytest.raises(ValueError, match="keep_frac"):
        prune_active_tiles_by_residual(ids, res_max, keep_frac=0.0)


def test_u2max_3d_res_prunes_active_tiles_and_reports_telemetry():
    g = torch.Generator().manual_seed(77)
    num_blocks, h, n = 2, 4, 48
    biases = [(torch.randn((h, n, n), generator=g) * 2.0).to(torch.bfloat16) for _ in range(num_blocks)]
    valid_k = torch.ones(n, dtype=torch.bool)
    coords = torch.arange(n, dtype=torch.float32)[:, None] * torch.tensor([1.0, 0.0, 0.0])

    def _build(fmt: str):
        w = PackedLogitWriter(num_blocks, h, n, fmt, "cpu", band_rows=16)
        for r0 in range(0, n, 16):
            for b in range(num_blocks):
                w.write_band(b, r0, biases[b][:, r0 : r0 + 16, :], valid_k=valid_k)
        return w.finish()

    with _build("u2max-3d") as c_full, _build("u2max-3d-res") as c_pruned:
        with PackedLogitSession(c_full) as s_full, PackedLogitSession(c_pruned, res_keep_frac=0.4) as s_pruned:
            assert s_full.telemetry()["steps_total"] == 0
            s_full.update_centroids(coords, valid_k)
            s_pruned.update_centroids(coords, valid_k)
            blk_full = list(s_full.blocks_for_step(4.0))
            blk_pruned = list(s_pruned.blocks_for_step(4.0))
            assert blk_full[0].sparse_res is not None and blk_pruned[0].sparse_res is not None
            assert blk_pruned[0].sparse_res.k_active < blk_full[0].sparse_res.k_active
            t_full = s_full.telemetry()
            t_pruned = s_pruned.telemetry()
            assert t_full["fmt"] == "u2max-3d" and t_pruned["fmt"] == "u2max-3d-res"
            assert t_pruned["pcie_h2d_bytes"] < t_full["pcie_h2d_bytes"]
            assert t_pruned["mean_active_tile_frac"] < t_full["mean_active_tile_frac"]


def test_u2max_3d_tiered_writer_and_session_cpu():
    g = torch.Generator().manual_seed(88)
    num_blocks, h, n = 3, 4, 45
    biases = []
    # Give heads visibly distinct magnitudes so auto-ranking and custom tensor scores both exercise cleanly.
    for b in range(num_blocks):
        blk = (torch.randn((h, n, n), generator=g) * 0.5).to(torch.bfloat16)
        blk[b % h] *= 8.0
        biases.append(blk)
    valid_k = torch.arange(n) < (n - 3)
    custom_scores = torch.arange(num_blocks * h, dtype=torch.float32).reshape(num_blocks, h)

    w = PackedLogitWriter(
        num_blocks, h, n, "u2max-3d-tiered", "cpu", band_rows=32,
        tier_int4_frac=0.25, tier_u2_3d_frac=0.25, tier_scores=custom_scores,
    )
    for r0 in range(0, n, 32):
        r1 = min(n, r0 + 32)
        for b in range(num_blocks):
            w.write_band(b, r0, biases[b][:, r0:r1, :], valid_k=valid_k)
    with w.finish() as cache:
        assert cache.fmt == "u2max-3d-tiered"
        assert cache.tier_counts == {"int4": 3, "u2_3d": 3, "u2_only": 6, "total": 12}
        # Only u2+3D heads remain in host_res_codes: block 0 has 0, block 1 has 2 (h=2,3), block 2 has 1 (h=0).
        assert cache.host_res_codes[0] is None
        assert cache.host_res_codes[1] is not None and cache.host_res_codes[1].shape[1] == 2
        assert cache.host_res_codes[2] is not None and cache.host_res_codes[2].shape[1] == 1
        # INT4 heads in block 2 match whole-tensor repack bit-for-bit and preserve INT4 SNR.
        u2_b2, rc_b2, rs_b2 = pack_u2max_and_residuals(biases[2][1:], valid_k=valid_k)
        nt_b2 = math.ceil(n / 16)
        all_ids = torch.arange(nt_b2 * nt_b2, dtype=torch.long)
        sm_b2, bh_b2 = build_sparse_tile_tables(all_ids, nt=nt_b2)
        u2_res_b2 = unpack_u2max_bias(
            u2_b2, SparseResidualTiles(rc_b2, rs_b2, sm_b2, bh_b2, int(all_ids.numel()), nt_b2),
        ).to(torch.bfloat16)
        want_i4 = pack_int4_bias(u2_res_b2, valid_k=valid_k)
        assert torch.equal(cache.bases[2].int4_base.codes, want_i4.codes)
        assert torch.equal(cache.bases[2].int4_base.scale, want_i4.scale)

        raw_b2_i4 = biases[2][1:, :, : n - 3].float()
        dense_b2_i4 = unpack_int4_bias(pack_int4_bias(biases[2][1:], valid_k=valid_k))[:, :, : n - 3]
        banded_b2_i4 = unpack_int4_bias(cache.bases[2].int4_base)[:, :, : n - 3]
        rel_dense = float((dense_b2_i4 - raw_b2_i4).norm().item() / raw_b2_i4.norm().clamp_min(1e-12).item())
        rel_banded = float((banded_b2_i4 - raw_b2_i4).norm().item() / raw_b2_i4.norm().clamp_min(1e-12).item())
        assert rel_banded < rel_dense * 1.15

        idx_c = torch.arange(n, dtype=torch.float32)
        coords = torch.minimum(idx_c, (n - 1) - idx_c)[:, None] * torch.tensor([1.5, 0.0, 0.0])
        with PackedLogitSession(cache, res_keep_frac=0.5) as sess:
            sess.update_centroids(coords, valid_mask=valid_k)
            blocks = list(sess.blocks_for_step(4.0))
            assert blocks[0].sparse_res is None  # block 0 has zero u2_3D heads -> skipped completely
            assert blocks[1].sparse_res is not None
            assert blocks[2].sparse_res is not None
            assert torch.isfinite(unpack_tiered_bias(blocks[1].base, blocks[1].sparse_res)).all()
            assert torch.isfinite(unpack_tiered_bias(blocks[2].base, blocks[2].sparse_res)).all()
            tel = sess.telemetry()
            assert tel["tier_counts"] == {"int4": 3, "u2_3d": 3, "u2_only": 6, "total": 12}
            assert tel["local_band_tiles"] == DEFAULT_LOCAL_BAND_TILES
            assert tel["local_band_nbytes"] > 0
            assert tel["steps_with_res"] == 1 and tel["pcie_h2d_bytes"] > 0

    # Auto MSE ranking + zero u2+3D fraction edge case.
    w0 = PackedLogitWriter(
        2, h, 32, "u2max-3d-tiered", "cpu", band_rows=16, tier_int4_frac=0.5, tier_u2_3d_frac=0.0,
    )
    for r0 in range(0, 32, 16):
        for b in range(2):
            w0.write_band(b, r0, biases[b][:, r0 : r0 + 16, :32])
    with w0.finish() as cache0, PackedLogitSession(cache0) as sess0:
        assert cache0.host_nbytes == 0
        sess0.update_centroids(torch.zeros((32, 3)), torch.ones(32, dtype=torch.bool))
        assert all(blk.sparse_res is None for blk in sess0.blocks_for_step(1.0))


@pytest.mark.cuda
@needs_cuda_triton
@pytest.mark.parametrize("fmt", ["u2max-3d-res", "u2max-3d-tiered"])
def test_cuda_tiered_and_pruned_session_match_cpu_and_zero_leak(fmt):
    device = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(1500 + (0 if fmt == "u2max-3d-res" else 1))
    num_blocks, h, n, b_sz, d = 4, 8, 45, 2, 48
    biases_cpu = [(torch.randn((h, n, n), generator=g) * 2.5).to(torch.bfloat16) for _ in range(num_blocks)]
    valid_k_cpu = torch.arange(n) < (n - 4)
    scores = [[float((blk * h + head) % 11) for head in range(h)] for blk in range(num_blocks)] if fmt == "u2max-3d-tiered" else None

    w_cpu = PackedLogitWriter(
        num_blocks, h, n, fmt, "cpu", band_rows=32, tier_int4_frac=0.25, tier_u2_3d_frac=0.25, tier_scores=scores,
    )
    w_gpu = PackedLogitWriter(
        num_blocks, h, n, fmt, device, band_rows=32, tier_int4_frac=0.25, tier_u2_3d_frac=0.25, tier_scores=scores,
    )
    for r0 in range(0, n, 32):
        r1 = min(n, r0 + 32)
        for blk in range(num_blocks):
            w_cpu.write_band(blk, r0, biases_cpu[blk][:, r0:r1, :], valid_k=valid_k_cpu, backend="torch")
            w_gpu.write_band(blk, r0, biases_cpu[blk][:, r0:r1, :].to(device), valid_k=valid_k_cpu.to(device), backend="triton")

    with w_cpu.finish() as cache_cpu, w_gpu.finish() as cache_gpu:
        for blk in range(num_blocks):
            if fmt == "u2max-3d-res":
                assert torch.equal(cache_gpu.bases[blk].codes.cpu(), cache_cpu.bases[blk].codes)
            else:
                assert torch.equal(cache_gpu.bases[blk].head_tier.cpu(), cache_cpu.bases[blk].head_tier)
                assert cache_cpu.bases[blk].u2_base is None or cache_cpu.bases[blk].u2_base.local_res is None
                loc_g = cache_gpu.bases[blk].local_res
                loc_c = cache_cpu.bases[blk].local_res
                if loc_c is not None:
                    assert loc_g is not None
                    assert torch.equal(loc_g.codes.cpu(), loc_c.codes)
                    assert torch.equal(loc_g.scales.cpu(), loc_c.scales)
                if cache_cpu.host_res_codes[blk] is not None:
                    assert torch.equal(cache_gpu.host_res_codes[blk], cache_cpu.host_res_codes[blk])
                    assert torch.equal(cache_gpu.host_res_scales[blk], cache_cpu.host_res_scales[blk])

        q = (torch.randn((b_sz, h, n, d), generator=g) * 0.4).to(device=device, dtype=torch.float32)
        k = (torch.randn((b_sz, h, n, d), generator=g) * 0.4).to(device=device, dtype=torch.float32)
        v = (torch.randn((b_sz, h, n, d), generator=g) * 0.4).to(device=device, dtype=torch.float32)
        key_mask = valid_k_cpu[None].expand(b_sz, n).contiguous().to(device)
        idx_c = torch.arange(n, dtype=torch.float32)
        coords = torch.minimum(idx_c, (n - 1) - idx_c)[:, None] * torch.tensor([1.5, 0.0, 0.0])

        rec = Recorder()
        prev = set_recorder(rec)
        try:
            rec.phase("tiered")
            with PackedLogitSession(cache_cpu, res_keep_frac=0.5) as s_cpu, PackedLogitSession(
                cache_gpu, res_keep_frac=0.5
            ) as s_gpu:
                s_cpu.update_centroids(coords, valid_k_cpu)
                s_gpu.update_centroids(coords.to(device), valid_k_cpu.to(device))
                cpu_blocks = list(s_cpu.blocks_for_step(4.0))
                for blk_idx, gpu_blk in enumerate(s_gpu.blocks_for_step(4.0)):
                    want = packed_bias_attention(
                        q.cpu(), k.cpu(), v.cpu(), cpu_blocks[blk_idx], key_mask=key_mask.cpu(),
                        mask_mode="additive", backend="torch",
                    )
                    got = packed_bias_attention(
                        q, k, v, gpu_blk, key_mask=key_mask, mask_mode="additive",
                        allow_tf32=False, rows=1, backend="triton",
                    )
                    torch.testing.assert_close(got.cpu(), want, atol=5e-5, rtol=5e-5)
            torch.cuda.synchronize(device)
            assert rec.summary()["tiered"]["loads"] > 0
        finally:
            set_recorder(prev)
        assert s_gpu.closed and s_cpu.closed
    assert cache_gpu.closed and cache_cpu.closed


@pytest.mark.parametrize("fmt", ["int4", "u2max-3d", "u2max-3d-tiered"])
def test_compact_band_packing_and_host_bases_session_parity(fmt):
    g = torch.Generator().manual_seed(1701)
    num_blocks, h, n = 2, 4, 37
    r = 16
    row_start = 16
    bias = (torch.randn((h, n, n), generator=g) * 1.5).to(torch.bfloat16)
    valid_k = torch.arange(n) < (n - 3)
    n_pad = padded_size(n, PACKED_BIAS_GROUP)
    ng = n_pad // PACKED_BIAS_GROUP
    nt = math.ceil(n / PACKED_BIAS_TILE)

    # 1. Compact band buffers (row_start=0 into [H, r, ...]) match full-height row packing.
    full_i4_c = torch.zeros((h, n_pad, n_pad // 2), dtype=torch.uint8)
    full_i4_s = torch.zeros((h, n_pad, ng), dtype=torch.float16)
    band_i4_c = torch.zeros((h, r, n_pad // 2), dtype=torch.uint8)
    band_i4_s = torch.zeros((h, r, ng), dtype=torch.float16)
    pack_int4_bias_rows(bias[:, row_start : row_start + r, :], full_i4_c, full_i4_s, row_start, valid_k=valid_k)
    pack_int4_bias_rows(bias[:, row_start : row_start + r, :], band_i4_c, band_i4_s, 0, valid_k=valid_k)
    assert torch.equal(band_i4_c, full_i4_c[:, row_start : row_start + r, :])
    assert torch.equal(band_i4_s, full_i4_s[:, row_start : row_start + r, :])

    full_u2_c = torch.zeros((h, n_pad, n_pad // 4), dtype=torch.uint8)
    full_u2_h = torch.zeros((h, n_pad, ng), dtype=torch.bfloat16)
    full_u2_st = torch.zeros((h, n_pad, ng), dtype=torch.bfloat16)
    full_rc = torch.zeros((nt, h, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2), dtype=torch.uint8)
    full_rs = torch.zeros((nt, h, PACKED_BIAS_TILE), dtype=torch.float16)
    band_u2_c = torch.zeros((h, r, n_pad // 4), dtype=torch.uint8)
    band_u2_h = torch.zeros((h, r, ng), dtype=torch.bfloat16)
    band_u2_st = torch.zeros((h, r, ng), dtype=torch.bfloat16)
    band_rc = torch.zeros_like(full_rc)
    band_rs = torch.zeros_like(full_rs)
    pack_u2max_and_residual_rows(
        bias[:, row_start : row_start + r, :],
        full_u2_c,
        full_u2_h,
        full_u2_st,
        full_rc,
        full_rs,
        row_start,
        valid_k=valid_k,
    )
    pack_u2max_and_residual_rows(
        bias[:, row_start : row_start + r, :],
        band_u2_c,
        band_u2_h,
        band_u2_st,
        band_rc,
        band_rs,
        0,
        valid_k=valid_k,
    )
    assert torch.equal(band_u2_c, full_u2_c[:, row_start : row_start + r, :])
    assert torch.equal(band_u2_h, full_u2_h[:, row_start : row_start + r, :])
    assert torch.equal(band_u2_st, full_u2_st[:, row_start : row_start + r, :])
    assert torch.equal(band_rc, full_rc) and torch.equal(band_rs, full_rs)

    # 2. Writer(host_bases=True) + Session produces identical bases/residuals and tracks telemetry.
    biases = [(torch.randn((h, n, n), generator=g) * 1.5).to(torch.bfloat16) for _ in range(num_blocks)]
    scores = [[float(head) for head in range(h)] for _ in range(num_blocks)]
    w_gpu = PackedLogitWriter(
        num_blocks, h, n, fmt, "cpu", band_rows=16, host_bases=False, tier_int4_frac=0.25, tier_u2_3d_frac=0.25,
        tier_scores=scores if fmt == "u2max-3d-tiered" else None,
    )
    w_host = PackedLogitWriter(
        num_blocks, h, n, fmt, "cpu", band_rows=16, host_bases=True, tier_int4_frac=0.25, tier_u2_3d_frac=0.25,
        tier_scores=scores if fmt == "u2max-3d-tiered" else None,
    )
    for r0 in range(0, n, 16):
        r1 = min(n, r0 + 16)
        for blk in range(num_blocks):
            w_gpu.write_band(blk, r0, biases[blk][:, r0:r1, :], valid_k=valid_k)
            w_host.write_band(blk, r0, biases[blk][:, r0:r1, :], valid_k=valid_k)

    with w_gpu.finish() as c_gpu, w_host.finish() as c_host:
        assert c_host.bases_on_host is True
        assert c_gpu.bases_on_host is False
        assert c_host.gpu_nbytes == 0
        assert c_host.host_base_nbytes == c_gpu.gpu_nbytes > 0
        assert c_host.host_nbytes == c_host.host_base_nbytes + c_host.host_res_nbytes

        if fmt == "u2max-3d-tiered":
            t0 = c_host.bases[0]
            assert isinstance(t0, PackedTieredBias)
            rebuilt = PackedTieredBias.from_validated(
                t0, u2_base=t0.u2_base, int4_base=t0.int4_base, head_tier=t0.head_tier, head_slot=t0.head_slot,
                local_res=t0.local_res,
            )
            assert torch.equal(rebuilt.head_tier, t0.head_tier)
            assert rebuilt.local_res is not None
            with pytest.raises(ValueError, match="local_res"):
                PackedTieredBias.from_validated(
                    t0, u2_base=t0.u2_base, int4_base=t0.int4_base,
                    head_tier=t0.head_tier, head_slot=t0.head_slot, local_res=None,
                )
            with pytest.raises(ValueError, match="head_tier"):
                PackedTieredBias.from_validated(
                    t0, u2_base=t0.u2_base, int4_base=t0.int4_base,
                    head_tier=torch.zeros(1, dtype=torch.uint8), head_slot=t0.head_slot,
                    local_res=t0.local_res,
                )

        idx_c = torch.arange(n, dtype=torch.float32)
        coords = torch.minimum(idx_c, (n - 1) - idx_c)[:, None] * torch.tensor([1.5, 0.0, 0.0])
        with PackedLogitSession(c_gpu) as s_gpu, PackedLogitSession(c_host) as s_host:
            s_gpu.update_centroids(coords, valid_k)
            s_host.update_centroids(coords, valid_k)
            blks_gpu = list(s_gpu.blocks_for_step(1.0))
            blks_host = list(s_host.blocks_for_step(1.0))
            assert len(blks_gpu) == len(blks_host) == num_blocks
            for bg, bh in zip(blks_gpu, blks_host, strict=True):
                if fmt == "int4":
                    assert torch.equal(bh.base.codes, bg.base.codes)
                    assert torch.equal(bh.base.scale, bg.base.scale)
                    assert bh.base.local_res is not None and bg.base.local_res is not None
                    assert torch.equal(bh.base.local_res.codes, bg.base.local_res.codes)
                    assert torch.equal(unpack_int4_bias(bh.base), unpack_int4_bias(bg.base))
                elif fmt == "u2max-3d":
                    assert torch.equal(bh.base.codes, bg.base.codes)
                    assert torch.equal(bh.base.hi, bg.base.hi)
                    assert torch.equal(bh.base.step, bg.base.step)
                else:
                    assert bh.base.local_res is not None and bg.base.local_res is not None
                    assert bh.base.u2_base is None or bh.base.u2_base.local_res is None
                    assert torch.equal(bh.base.local_res.codes, bg.base.local_res.codes)
                    assert torch.equal(unpack_tiered_bias(bh.base, bh.sparse_res), unpack_tiered_bias(bg.base, bg.sparse_res))
            tel = s_host.telemetry()
            assert tel["gpu_base_nbytes"] == 0
            assert tel["host_base_nbytes"] == c_gpu.gpu_nbytes
            assert tel["pcie_h2d_bytes"] >= c_gpu.gpu_nbytes


def test_pack_u2max_allow_tail_and_from_validated_avoids_all_sync(monkeypatch):
    h, r, n = 2, 5, 37
    n_pad = padded_size(n, PACKED_BIAS_GROUP)
    ng = n_pad // PACKED_BIAS_GROUP
    nt = math.ceil(n / PACKED_BIAS_TILE)
    bias_tail = torch.randn((h, r, n), dtype=torch.bfloat16)
    c = torch.zeros((h, r, n_pad // 4), dtype=torch.uint8)
    hi = torch.zeros((h, r, ng), dtype=torch.bfloat16)
    st = torch.zeros((h, r, ng), dtype=torch.bfloat16)
    rc = torch.zeros((1 * nt, h, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2), dtype=torch.uint8)
    rs = torch.zeros((1 * nt, h, PACKED_BIAS_TILE), dtype=torch.float16)
    with pytest.raises(ValueError, match="multiple of"):
        pack_u2max_and_residual_rows(bias_tail, c, hi, st, rc, rs, 0)
    pack_u2max_and_residual_rows(bias_tail, c, hi, st, rc, rs, 0, allow_tail=True)

    called_all = [False]
    orig_all = torch.Tensor.all

    def _no_all(self, *args, **kwargs):
        called_all[0] = True
        return orig_all(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "all", _no_all)
    sp = SparseResidualTiles.from_validated(
        codes=torch.zeros((1, 1, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2), dtype=torch.uint8),
        scales=torch.zeros((1, 1, PACKED_BIAS_TILE), dtype=torch.float16),
        slot_map=torch.full((nt, nt), -1, dtype=torch.int32),
        blk_has_res=torch.zeros((math.ceil(nt / 4), math.ceil(nt / 4)), dtype=torch.uint8),
        k_active=0,
        nt=nt,
        head_to_res_slot=torch.tensor([0, -1], dtype=torch.int32),
    )
    assert not called_all[0] and sp.head_to_res_slot is not None


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_cuda_host_bases_tail_band_writer_non_multiple_of_16():
    h, n = 2, 37
    bias = torch.randn((h, n, n), device="cuda", dtype=torch.bfloat16)
    writer = PackedLogitWriter(1, h, n, "u2max-3d", "cuda", band_rows=16, host_bases=True)
    for r0 in range(0, n, 16):
        r1 = min(n, r0 + 16)
        writer.write_band(0, r0, bias[:, r0:r1, :])
    with writer.finish() as cache:
        assert cache.bases_on_host and cache.n == n


def test_u2max_3d_tiered_local_band_protects_all_heads_and_seams():
    """Default local_band_tiles=1 preserves local covalent pairs across tile seams even for BIAS_TIER_U2_ONLY."""
    g = torch.Generator().manual_seed(5101)
    h, n = 8, 45
    bias = (torch.randn((h, n, n), generator=g) * 1.5).to(torch.bfloat16)
    # Place realistic mid-range peptide pairs along |i - j| == 1 flanked by wide-range anchors so bare u2_max loses resolution.
    diag = torch.arange(n - 1)
    bias[:, diag, diag + 1] = 0.5
    bias[:, diag + 1, diag] = -0.5
    bias[:, :, 0] = -12.0
    bias[:, :, 31] = 12.0
    bias[:, :, n - 1] = -12.0

    def _build(local_band_tiles: int | None):
        w = PackedLogitWriter(
            1, h, n, "u2max-3d-tiered", "cpu", band_rows=32,
            tier_int4_frac=0.25, tier_u2_3d_frac=0.25,
            local_band_tiles=local_band_tiles,
        )
        for r0 in range(0, n, 32):
            w.write_band(0, r0, bias[:, r0 : min(n, r0 + 32), :])
        return w.finish()

    with _build(None) as c_prot, _build(0) as c_bare:
        base_prot = c_prot.bases[0]
        base_bare = c_bare.bases[0]
        assert base_prot.local_res is not None and base_prot.local_res.num_heads == h
        assert base_prot.local_res.band_tiles == 1
        assert base_prot.u2_base is not None and base_prot.u2_base.local_res is None
        assert base_bare.local_res is None and base_bare.u2_base is not None and base_bare.u2_base.local_res is None

        # Even at sigma=80.0 (zero streamed sparse residuals), EVERY head (including INT4 & U2_ONLY) matches local band accurately.
        with PackedLogitSession(c_prot) as s_prot, PackedLogitSession(c_bare) as s_bare:
            blks_prot = list(s_prot.blocks_for_step(80.0))
            blks_bare = list(s_bare.blocks_for_step(80.0))
            assert blks_prot[0].sparse_res is None and blks_bare[0].sparse_res is None
            rec_prot = unpack_tiered_bias(blks_prot[0].base, None)
            rec_bare = unpack_tiered_bias(blks_bare[0].base, None)

        u2_only_heads = [hi for hi, t in enumerate(c_prot.tier_grid[0]) if t == BIAS_TIER_U2_ONLY]
        i4_heads = [hi for hi, t in enumerate(c_prot.tier_grid[0]) if t == BIAS_TIER_INT4]
        assert len(u2_only_heads) == 4 and len(i4_heads) == 2
        # Compare peptide-bond pairs (including seams 15<->16 and 31<->32) across ALL heads.
        raw_f = bias.float()
        err_prot = (rec_prot[:, diag, diag + 1] - raw_f[:, diag, diag + 1]).abs()
        err_bare = (rec_bare[:, diag, diag + 1] - raw_f[:, diag, diag + 1]).abs()
        assert float(err_bare[u2_only_heads].max().item()) > 1.0
        assert float(err_bare[i4_heads].max().item()) >= 0.5
        assert float(err_prot.max().item()) < 0.35
        assert float(err_prot[u2_only_heads].mean().item()) < float(err_bare[u2_only_heads].mean().item()) * 0.2
        assert float(err_prot[i4_heads].mean().item()) < float(err_bare[i4_heads].mean().item()) * 0.35
        for seam in (15, 31):
            assert float((rec_prot[:, seam, seam + 1] - raw_f[:, seam, seam + 1]).abs().max().item()) < 0.35


def test_session_strips_local_band_from_sparse_h2d_without_double_counting():
    """Session skips |tk - tq| <= local_band_tiles from streamed H2D residuals and matches manual non-overlap."""
    g = torch.Generator().manual_seed(5202)
    h, n = 4, 45
    bias = (torch.randn((h, n, n), generator=g) * 2.0).to(torch.bfloat16)
    idx = torch.arange(n, dtype=torch.float32)
    coords = torch.minimum(idx, (n - 1) - idx)[:, None] * torch.tensor([1.5, 0.0, 0.0])
    valid_k = torch.ones(n, dtype=torch.bool)
    scores = [[0.0, 1.0, 2.0, 3.0]]

    def _build(local_band: int):
        w = PackedLogitWriter(
            1, h, n, "u2max-3d-tiered", "cpu", band_rows=32,
            tier_int4_frac=0.25, tier_u2_3d_frac=0.25, tier_scores=scores, local_band_tiles=local_band,
        )
        for r0 in range(0, n, 32):
            w.write_band(0, r0, bias[:, r0 : min(n, r0 + 32), :], valid_k=valid_k)
        return w.finish()

    with _build(1) as c_band, _build(0) as c_noband:
        with PackedLogitSession(c_band, res_keep_frac=1.0) as s_band, PackedLogitSession(
            c_noband, res_keep_frac=1.0
        ) as s_noband:
            s_band.update_centroids(coords, valid_k)
            s_noband.update_centroids(coords, valid_k)
            blk_band = list(s_band.blocks_for_step(4.0))[0]
            blk_noband = list(s_noband.blocks_for_step(4.0))[0]

            assert blk_band.sparse_res is not None and blk_noband.sparse_res is not None
            nt = math.ceil(n / PACKED_BIAS_TILE)
            t_grid = torch.arange(nt)
            is_local = (t_grid[:, None] - t_grid[None, :]).abs() <= 1
            assert not bool((blk_band.sparse_res.slot_map[is_local] >= 0).any())
            assert s_band.telemetry()["pcie_h2d_bytes"] < s_noband.telemetry()["pcie_h2d_bytes"]

            # Off-band tiles and U2_3D heads match bit-for-bit (zero double-counting), while U2_ONLY and INT4 improve locally.
            got_dense = unpack_tiered_bias(blk_band.base, blk_band.sparse_res)
            want_dense = unpack_tiered_bias(blk_noband.base, blk_noband.sparse_res)
            t_tok = torch.arange(n) // PACKED_BIAS_TILE
            off_band = (t_tok[:, None] - t_tok[None, :]).abs() > 1
            local_band = ~off_band
            u2_3d_heads = [hi for hi, tier in enumerate(c_band.tier_grid[0]) if tier == BIAS_TIER_U2_3D]
            u2_only = [hi for hi, tier in enumerate(c_band.tier_grid[0]) if tier == BIAS_TIER_U2_ONLY]
            i4_heads = [hi for hi, tier in enumerate(c_band.tier_grid[0]) if tier == BIAS_TIER_INT4]
            assert torch.equal(got_dense[u2_3d_heads], want_dense[u2_3d_heads])
            assert torch.equal(got_dense[:, off_band], want_dense[:, off_band])
            raw_f = bias.float()
            for grp, ratio in ((u2_only, 0.25), (i4_heads, 0.35)):
                err_got = (got_dense[grp][:, local_band] - raw_f[grp][:, local_band]).abs().mean().item()
                err_want = (want_dense[grp][:, local_band] - raw_f[grp][:, local_band]).abs().mean().item()
                assert err_got < err_want * ratio


def test_score_head_residuals_is_scale_invariant_and_ignores_diagonal():
    """Scale-invariant off-band top-k scoring ignores diagonal-only heads and stays stable across N."""
    def _make_scales(nt: int) -> list[torch.Tensor]:
        sc = torch.zeros((nt, nt, 3, PACKED_BIAS_TILE), dtype=torch.float16)
        t = torch.arange(nt)
        local = (t[:, None] - t[None, :]).abs() <= 1
        # Head 0: huge residual strictly on |tq - tk| <= 1 diagonal band.
        sc[local, 0, :] = 10.0
        # Head 1: sharp 3D contacts on 2 off-band column tiles per row tile (independent of nt).
        for tq in range(nt):
            tk1 = (tq + 3) % nt
            tk2 = (tq + nt - 3) % nt
            if abs(tk1 - tq) > 1:
                sc[tq, tk1, 1, :] = 6.0
            if abs(tk2 - tq) > 1:
                sc[tq, tk2, 1, :] = 6.0
        # Head 2: small uniform diffuse residual everywhere.
        sc[:, :, 2, :] = 0.5
        return [sc.reshape(nt * nt, 3, PACKED_BIAS_TILE)]

    s_320 = score_head_residuals(_make_scales(20), nt=20, local_band_tiles=1)[0]
    s_1024 = score_head_residuals(_make_scales(64), nt=64, local_band_tiles=1)[0]

    assert s_320[0] == 0.0 and s_1024[0] == 0.0
    assert s_320[1] > s_320[2] and s_1024[1] > s_1024[2]
    # Because top-k=16 and contacts/row are constant with N, head 1 and head 2 stay scale-invariant.
    assert math.isclose(s_320[1], s_1024[1], rel_tol=1e-4)
    assert math.isclose(s_320[2], s_1024[2], rel_tol=1e-4)


@pytest.mark.cuda
@needs_cuda_triton
@pytest.mark.parametrize("fmt", ["u2max-3d-tiered", "int4"])
def test_cuda_host_bases_with_local_band_residual_roundtrip(fmt):
    """host_bases=True stages LocalBandResidual cleanly on CUDA for both tiered and int4 and matches GPU-resident bases."""
    device = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(5303)
    num_blocks, h, n, b_sz, d = 3, 8, 45, 2, 32
    biases = [(torch.randn((h, n, n), generator=g) * 2.0).to(torch.bfloat16) for _ in range(num_blocks)]
    valid_k = torch.arange(n) < (n - 3)
    scores = [[float((b * h + hi) % 7) for hi in range(h)] for b in range(num_blocks)] if fmt == "u2max-3d-tiered" else None

    def _build(host_bases: bool):
        w = PackedLogitWriter(
            num_blocks, h, n, fmt, device, band_rows=32, host_bases=host_bases,
            tier_int4_frac=0.25, tier_u2_3d_frac=0.25, tier_scores=scores, local_band_tiles=1,
        )
        for r0 in range(0, n, 32):
            r1 = min(n, r0 + 32)
            for blk in range(num_blocks):
                w.write_band(blk, r0, biases[blk][:, r0:r1, :].to(device), valid_k=valid_k.to(device), backend="triton")
        return w.finish()

    q = (torch.randn((b_sz, h, n, d), generator=g) * 0.4).to(device=device, dtype=torch.float32)
    k = (torch.randn((b_sz, h, n, d), generator=g) * 0.4).to(device=device, dtype=torch.float32)
    v = (torch.randn((b_sz, h, n, d), generator=g) * 0.4).to(device=device, dtype=torch.float32)
    km = valid_k[None].expand(b_sz, n).contiguous().to(device)
    idx = torch.arange(n, dtype=torch.float32)
    coords = (torch.minimum(idx, (n - 1) - idx)[:, None] * torch.tensor([1.5, 0.0, 0.0])).to(device)

    with _build(False) as c_gpu, _build(True) as c_host:
        assert c_host.host_base_nbytes == c_gpu.gpu_nbytes > 0
        with PackedLogitSession(c_gpu, res_keep_frac=1.0) as s_gpu, PackedLogitSession(c_host, res_keep_frac=1.0) as s_host:
            for sigma in (80.0, 4.0):
                if sigma < 16.0:
                    s_gpu.update_centroids(coords, valid_k.to(device))
                    s_host.update_centroids(coords, valid_k.to(device))
                for bg, bh in zip(s_gpu.blocks_for_step(sigma), s_host.blocks_for_step(sigma), strict=True):
                    out_g = packed_bias_attention(q, k, v, bg, key_mask=km, mask_mode="additive", backend="triton")
                    out_h = packed_bias_attention(q, k, v, bh, key_mask=km, mask_mode="additive", backend="triton")
                    assert torch.equal(out_g, out_h)
        assert s_host.closed and s_gpu.closed
    assert c_host.closed and c_gpu.closed
