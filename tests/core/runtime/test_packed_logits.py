"""Tests for ``src/runtime/packed_logits.py`` (Layer 3 packed pair-logit writer, cache, and 3-way session)."""

from __future__ import annotations

import importlib.util
import math

import pytest
import torch

from src.kernels.packed_bias_attention import (
    PackedBlockBias,
    pack_int4_bias,
    pack_u2max_and_residuals,
    packed_bias_attention,
    unpack_int4_bias,
    unpack_u2max_bias,
)
from src.runtime.offload_events import Recorder, set_recorder
from src.runtime.packed_logits import (
    PackedLogitSession,
    PackedLogitWriter,
    build_sparse_tile_tables,
    compute_3d_contact_tiles,
)

_TRITON = importlib.util.find_spec("triton") is not None
needs_cuda_triton = pytest.mark.skipif(
    not (_TRITON and torch.cuda.is_available()),
    reason="needs CUDA and Triton",
)


def _naive_contact_tiles(centroids: torch.Tensor, valid_mask: torch.Tensor, r_cut: float, tile: int = 16) -> torch.Tensor:
    """Unchunked full pairwise reference for 3D-contact tile selection."""
    c = centroids.unsqueeze(0) if centroids.ndim == 2 else centroids
    dist = torch.cdist(c.float(), c.float()).amin(dim=0)
    tv = valid_mask.to(torch.bool)
    dist = dist.masked_fill(~(tv[:, None] & tv[None, :]), float("inf"))
    n = dist.shape[0]
    nt = math.ceil(n / tile)
    pad = nt * tile - n
    if pad:
        dist = torch.nn.functional.pad(dist, (0, pad, 0, pad), value=float("inf"))
    active = dist.reshape(nt, tile, nt, tile).amin(dim=(1, 3)) < r_cut
    return torch.nonzero(active.reshape(-1), as_tuple=False).squeeze(-1).cpu().to(torch.long)


# ------------------------------------------------------------------ CPU Writer / Cache / Session Tests


@pytest.mark.parametrize("n", [16, 45, 70])
@pytest.mark.parametrize("use_valid_k", [False, True])
def test_writer_matches_whole_block_packing_bit_for_bit(n, use_valid_k):
    g = torch.Generator().manual_seed(1100 + n + int(use_valid_k))
    num_blocks, h = 3, 4
    biases = [(torch.randn((h, n, n), generator=g) * 2.5).to(torch.bfloat16) for _ in range(num_blocks)]
    valid_k = (torch.arange(n) < max(1, n - 5)) if use_valid_k else None

    # INT4 multi-band writer (unaligned band_rows allowed for int4).
    w_i4 = PackedLogitWriter(num_blocks, h, n, "int4", "cpu", band_rows=17)
    for r0 in range(0, n, 17):
        r1 = min(n, r0 + 17)
        for b in range(num_blocks):
            w_i4.write_band(b, r0, biases[b][:, r0:r1, :], valid_k=valid_k, backend="torch")
    cache_i4 = w_i4.finish()
    try:
        assert cache_i4.fmt == "int4" and cache_i4.host_nbytes == 0 and cache_i4.gpu_nbytes > 0
        for b in range(num_blocks):
            want = pack_int4_bias(biases[b], valid_k=valid_k, backend="torch")
            assert torch.equal(cache_i4.bases[b].codes, want.codes)
            assert torch.equal(cache_i4.bases[b].scale, want.scale)
    finally:
        cache_i4.close()
    assert cache_i4.closed and cache_i4.gpu_nbytes == 0

    # u2max-3d multi-band writer (16-aligned bands).
    w_u2 = PackedLogitWriter(num_blocks, h, n, "u2max-3d", "cpu", band_rows=32)
    for r0 in range(0, n, 32):
        r1 = min(n, r0 + 32)
        for b in range(num_blocks):
            w_u2.write_band(b, r0, biases[b][:, r0:r1, :], valid_k=valid_k, backend="torch")
    cache_u2 = w_u2.finish()
    try:
        assert cache_u2.fmt == "u2max-3d" and cache_u2.host_nbytes > 0 and cache_u2.gpu_nbytes > 0
        for b in range(num_blocks):
            want_base, want_rc, want_rs = pack_u2max_and_residuals(biases[b], valid_k=valid_k, backend="torch")
            assert torch.equal(cache_u2.bases[b].codes, want_base.codes)
            assert torch.equal(cache_u2.bases[b].hi, want_base.hi)
            assert torch.equal(cache_u2.bases[b].step, want_base.step)
            assert torch.equal(cache_u2.host_res_codes[b], want_rc)
            assert torch.equal(cache_u2.host_res_scales[b], want_rs)
    finally:
        cache_u2.close()
    assert cache_u2.closed and cache_u2.host_nbytes == 0 and cache_u2.gpu_nbytes == 0


def test_writer_rejects_incomplete_blocks_and_bad_args():
    with pytest.raises(ValueError, match="fmt"):
        PackedLogitWriter(2, 4, 32, "bf16", "cpu", band_rows=16)
    with pytest.raises(ValueError, match="multiple of 16"):
        PackedLogitWriter(2, 4, 45, "u2max-3d", "cpu", band_rows=10)

    w = PackedLogitWriter(2, 4, 32, "int4", "cpu", band_rows=16)
    w.write_band(0, 0, torch.randn(4, 32, 32))
    w.write_band(1, 0, torch.randn(4, 16, 32))  # rows 16..32 missing on block 1
    with pytest.raises(ValueError, match="block 1 is incomplete"):
        w.finish()
    # Writer auto-closes on failure; further writes raise RuntimeError.
    with pytest.raises(RuntimeError):
        w.write_band(1, 16, torch.randn(4, 16, 32))


def test_3d_contact_tile_selection_and_session_lifecycle():
    g = torch.Generator().manual_seed(1201)
    num_blocks, h, n = 3, 4, 70
    nt = math.ceil(n / 16)
    biases = [(torch.randn((h, n, n), generator=g) * 2.5).to(torch.bfloat16) for _ in range(num_blocks)]

    with PackedLogitWriter(num_blocks, h, n, "u2max-3d", "cpu", band_rows=32) as w:
        for r0 in range(0, n, 32):
            r1 = min(n, r0 + 32)
            for b in range(num_blocks):
                w.write_band(b, r0, biases[b][:, r0:r1, :], backend="torch")
        cache = w.finish()

    # Build two spatially separated clusters + one close pair across tiles so some 64x64 blocks skip.
    coords = torch.zeros((2, n, 3), dtype=torch.float32)
    coords[0, :32] = torch.linspace(0.0, 10.0, 32)[:, None] * torch.tensor([1.0, 0.0, 0.0])
    coords[0, 32:] = 200.0 + torch.linspace(0.0, 10.0, n - 32)[:, None] * torch.tensor([0.0, 1.0, 0.0])
    # Sample 1 brings token 5 close to token 66 (< 12 A), verifying batched union across samples.
    coords[1] = coords[0].clone()
    coords[1, 66] = coords[1, 5] + torch.tensor([3.0, 4.0, 0.0])
    valid_mask = torch.arange(n) < (n - 3)
    # Put NaN at an invalid token to prove masked tokens never corrupt distances.
    coords[:, n - 1, :] = float("nan")

    active_ids = compute_3d_contact_tiles(coords, valid_mask, r_cut=12.0, tile=16)
    want_ids = _naive_contact_tiles(coords, valid_mask, r_cut=12.0, tile=16)
    assert torch.equal(active_ids, want_ids)

    slot_map, blk_has = build_sparse_tile_tables(active_ids, nt=nt)
    # Contact graph is symmetric.
    assert torch.equal(slot_map >= 0, (slot_map >= 0).T)
    assert blk_has.shape == (math.ceil(n / 64), math.ceil(n / 64))
    assert int(slot_map[0, nt - 1].item()) >= 0  # token 5 (tile 0) <-> token 66 (tile 4) active via sample 1

    # Rigid-body invariance: arbitrary rotation + translation gives identical active tile IDs.
    q_mat, _ = torch.linalg.qr(torch.randn((3, 3), generator=g))
    rotated = coords @ q_mat.T + torch.tensor([42.0, -17.5, 9.25])
    assert torch.equal(compute_3d_contact_tiles(rotated, valid_mask, r_cut=12.0), active_ids)

    with PackedLogitSession(cache, r_cut=12.0, sigma_cut=16.0) as sess:
        # Step 0 (no prior centroids) returns base-only even if sigma <= sigma_cut.
        step0 = list(sess.blocks_for_step(4.0))
        assert len(step0) == num_blocks and all(blk.sparse_res is None for blk in step0)

        # Update slot 0 centroids; slot 1 still has no centroids.
        sess.update_centroids(coords, valid_mask, slot=0)
        assert all(blk.sparse_res is None for blk in sess.blocks_for_step(4.0, slot=1))

        # High-noise step (sigma > 16.0) skips residuals.
        assert all(blk.sparse_res is None for blk in sess.blocks_for_step(16.01, slot=0))
        assert all(blk.sparse_res is None for blk in sess.blocks_for_step(torch.tensor(80.0), slot=0))

        # Low-noise step (sigma <= 16.0) attaches exact sparse residual tiles matching active_ids.
        low_blocks = list(sess.blocks_for_step(torch.tensor(16.0), slot=0))
        assert len(low_blocks) == num_blocks
        for blk_idx, blk in enumerate(low_blocks):
            assert isinstance(blk, PackedBlockBias) and blk.sparse_res is not None
            assert blk.sparse_res.k_active == int(active_ids.numel())
            assert torch.equal(blk.sparse_res.slot_map, slot_map)
            assert torch.equal(blk.sparse_res.blk_has_res, blk_has)
            rec = unpack_u2max_bias(blk.base, blk.sparse_res)
            assert torch.isfinite(rec).all()
            # Residual strictly lowers error on active tile (0, 0).
            base_err = (biases[blk_idx][:, :16, :16].float() - unpack_u2max_bias(blk.base)[:, :16, :16]).abs().mean()
            res_err = (biases[blk_idx][:, :16, :16].float() - rec[:, :16, :16]).abs().mean()
            assert res_err < base_err

        # Zero-valid-centroid edge case produces k_active=0 -> base-only (sparse_res=None).
        sess.update_centroids(coords, torch.zeros(n, dtype=torch.bool), slot=0)
        assert all(blk.sparse_res is None for blk in sess.blocks_for_step(2.0, slot=0))

    # Session & cache close are idempotent, and post-close operations fail clearly.
    assert sess.closed
    sess.close()
    with pytest.raises(RuntimeError):
        sess.blocks_for_step(1.0)
    cache.close()
    cache.close()
    assert cache.closed
    with pytest.raises(RuntimeError):
        PackedLogitSession(cache)


def test_int4_session_yields_fixed_bases_with_zero_host_memory():
    g = torch.Generator(device="cpu").manual_seed(76)
    h, n = 4, 32
    bias = (torch.randn((h, n, n), generator=g) * 1.5).to(torch.bfloat16)
    diag = torch.arange(n - 1)
    bias[:, diag, diag + 1] = 0.5
    bias[:, :, 0] = -8.0

    w = PackedLogitWriter(2, h, n, "int4", "cpu", band_rows=32)
    w.write_band(0, 0, bias)
    w.write_band(1, 0, bias)
    want_bare = pack_int4_bias(bias)
    with w.finish() as cache, PackedLogitSession(cache) as sess:
        assert cache.host_nbytes == 0 and cache.local_band_nbytes > 0
        blocks = list(sess.blocks_for_step(torch.tensor(1.0)))
        assert len(blocks) == 2 and all(b.sparse_res is None for b in blocks)
        assert blocks[0].base.local_res is not None
        assert torch.equal(blocks[0].base.codes, want_bare.codes)
        assert torch.equal(blocks[0].base.scale, want_bare.scale)
        raw_f = bias.float()
        err_prot = (unpack_int4_bias(blocks[0].base) - raw_f).abs().mean().item()
        err_bare = (unpack_int4_bias(want_bare) - raw_f).abs().mean().item()
        assert err_prot * 3.0 < err_bare
    assert sess.closed and cache.closed

    w0 = PackedLogitWriter(1, h, n, "int4", "cpu", band_rows=32, local_band_tiles=0)
    w0.write_band(0, 0, bias)
    with w0.finish() as cache0, PackedLogitSession(cache0) as sess0:
        assert cache0.host_nbytes == 0 and cache0.local_band_nbytes == 0
        blk0 = list(sess0.blocks_for_step(torch.tensor(1.0)))[0]
        assert blk0.base.local_res is None
        assert torch.equal(unpack_int4_bias(blk0.base), unpack_int4_bias(want_bare))


# ------------------------------------------------------------------ GPU 3-Way Pipeline Parity Tests


@pytest.mark.cuda
@needs_cuda_triton
@pytest.mark.parametrize("n", [45, 128])
def test_cuda_writer_and_3way_session_match_cpu_bit_for_bit(n):
    device = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(1400 + n)
    num_blocks, h, b_sz, d = 4, 16, 3, 48
    biases_cpu = [(torch.randn((h, n, n), generator=g) * 2.5).to(torch.bfloat16) for _ in range(num_blocks)]
    valid_k_cpu = torch.arange(n) < (n - 5)

    # Build CPU reference cache and CUDA cache via PackedLogitWriter (double-buffered D2H).
    w_cpu = PackedLogitWriter(num_blocks, h, n, "u2max-3d", "cpu", band_rows=32)
    w_gpu = PackedLogitWriter(num_blocks, h, n, "u2max-3d", device, band_rows=32)
    for r0 in range(0, n, 32):
        r1 = min(n, r0 + 32)
        for blk in range(num_blocks):
            w_cpu.write_band(blk, r0, biases_cpu[blk][:, r0:r1, :], valid_k=valid_k_cpu, backend="torch")
            w_gpu.write_band(
                blk, r0, biases_cpu[blk][:, r0:r1, :].to(device), valid_k=valid_k_cpu.to(device), backend="triton"
            )
    cache_cpu = w_cpu.finish()
    cache_gpu = w_gpu.finish()

    try:
        for blk in range(num_blocks):
            assert torch.equal(cache_gpu.bases[blk].codes.cpu(), cache_cpu.bases[blk].codes)
            assert torch.equal(cache_gpu.bases[blk].hi.cpu(), cache_cpu.bases[blk].hi)
            assert torch.equal(cache_gpu.bases[blk].step.cpu(), cache_cpu.bases[blk].step)
            assert torch.equal(cache_gpu.host_res_codes[blk], cache_cpu.host_res_codes[blk])
            assert torch.equal(cache_gpu.host_res_scales[blk], cache_cpu.host_res_scales[blk])

        q = (torch.randn((b_sz, h, n, d), generator=g) * 0.4).to(device=device, dtype=torch.float32)
        k = (torch.randn((b_sz, h, n, d), generator=g) * 0.4).to(device=device, dtype=torch.float32)
        v = (torch.randn((b_sz, h, n, d), generator=g) * 0.4).to(device=device, dtype=torch.float32)
        key_mask = valid_k_cpu[None].expand(b_sz, n).contiguous().to(device)

        # Two low-sigma steps with growing k_active to exercise slab reallocation + 3-way pipeline.
        coords_sparse = torch.arange(n, dtype=torch.float32)[:, None] * torch.tensor([15.0, 0.0, 0.0])
        coords_dense = torch.arange(n, dtype=torch.float32)[:, None] * torch.tensor([1.5, 0.0, 0.0])

        rec = Recorder()
        prev = set_recorder(rec)
        try:
            rec.phase("packed")
            with PackedLogitSession(cache_cpu) as sess_cpu, PackedLogitSession(cache_gpu) as sess_gpu:
                for step_coords in (coords_sparse, coords_dense):
                    sess_cpu.update_centroids(step_coords, valid_k_cpu)
                    sess_gpu.update_centroids(step_coords.to(device), valid_k_cpu.to(device))
                    cpu_blocks = list(sess_cpu.blocks_for_step(4.0))
                    for blk_idx, gpu_blk in enumerate(sess_gpu.blocks_for_step(4.0)):
                        cpu_blk = cpu_blocks[blk_idx]
                        assert gpu_blk.sparse_res is not None and cpu_blk.sparse_res is not None
                        assert torch.equal(gpu_blk.sparse_res.codes.cpu(), cpu_blk.sparse_res.codes)
                        assert torch.equal(gpu_blk.sparse_res.scales.cpu(), cpu_blk.sparse_res.scales)
                        assert torch.equal(gpu_blk.sparse_res.slot_map.cpu(), cpu_blk.sparse_res.slot_map)
                        assert torch.equal(gpu_blk.sparse_res.blk_has_res.cpu(), cpu_blk.sparse_res.blk_has_res)
                        want = packed_bias_attention(
                            q.cpu(), k.cpu(), v.cpu(), cpu_blk, key_mask=key_mask.cpu(),
                            mask_mode="additive", backend="torch",
                        )
                        got = packed_bias_attention(
                            q, k, v, gpu_blk, key_mask=key_mask,
                            mask_mode="additive", allow_tf32=False, rows=1, backend="triton",
                        )
                        torch.testing.assert_close(got.cpu(), want, atol=5e-5, rtol=5e-5)
            torch.cuda.synchronize(device)
            summary = rec.summary()
            assert summary["packed"]["loads"] > 0
        finally:
            set_recorder(prev)
        assert sess_gpu.closed and sess_cpu.closed
    finally:
        cache_gpu.close()
        cache_cpu.close()
    assert cache_gpu.closed and cache_cpu.closed


def test_packed_logit_session_overlap_false_matches_overlap_true_on_cpu():
    g = torch.Generator(device="cpu").manual_seed(77)
    num_blocks, h, n, b_sz, d = 2, 4, 32, 1, 8
    biases = [(torch.randn((h, n, n), generator=g) * 1.5).to(torch.bfloat16) for _ in range(num_blocks)]
    valid_k = torch.ones(n, dtype=torch.bool)
    coords = torch.randn((b_sz, n, 3), generator=g) * 8.0

    w = PackedLogitWriter(num_blocks, h, n, "u2max-3d", "cpu", band_rows=16)
    for r0 in range(0, n, 16):
        r1 = min(n, r0 + 16)
        for blk in range(num_blocks):
            w.write_band(blk, r0, biases[blk][:, r0:r1, :], valid_k=valid_k, backend="torch")
    cache = w.finish()
    try:
        q = torch.randn((b_sz, h, n, d), generator=g) * 0.4
        k = torch.randn((b_sz, h, n, d), generator=g) * 0.4
        v = torch.randn((b_sz, h, n, d), generator=g) * 0.4
        km = valid_k[None].expand(b_sz, n).contiguous()
        sigma = torch.tensor(0.5)

        with (
            PackedLogitSession(cache, r_cut=12.0, sigma_cut=16.0, overlap=True) as sess_ov,
            PackedLogitSession(cache, r_cut=12.0, sigma_cut=16.0, overlap=False) as sess_ser,
        ):
            assert sess_ov.telemetry()["overlap"] is True
            assert sess_ser.telemetry()["overlap"] is False
            sess_ov.update_centroids(coords, valid_k, slot=0)
            out_ov = [
                packed_bias_attention(q, k, v, b, key_mask=km, mask_mode="additive", backend="torch")
                for b in sess_ov.blocks_for_step(sigma, slot=0)
            ]
            sess_ser.update_centroids(coords, valid_k, slot=0)
            out_ser = [
                packed_bias_attention(q, k, v, b, key_mask=km, mask_mode="additive", backend="torch")
                for b in sess_ser.blocks_for_step(sigma, slot=0)
            ]
            for a, b in zip(out_ov, out_ser, strict=True):
                assert torch.equal(a, b)
            assert sess_ser.telemetry()["steps_total"] == sess_ov.telemetry()["steps_total"] == 1
            assert sess_ser.telemetry()["mean_active_tile_frac"] == sess_ov.telemetry()["mean_active_tile_frac"]
    finally:
        cache.close()
    assert cache.closed


def test_int4_writer_preserves_local_band_with_unaligned_bands_and_host_bases():
    g = torch.Generator(device="cpu").manual_seed(78)
    num_blocks, h, n = 2, 4, 45
    biases = []
    diag = torch.arange(n - 1)
    for b in range(num_blocks):
        blk = (torch.randn((h, n, n), generator=g) * 0.4).to(torch.bfloat16)
        # Positive local covalent diagonal inside a negative-offset group so bare INT4 suffers coarse scale.
        blk[:, diag, diag + 1] = 1.25
        blk[:, diag + 1, diag] = -0.75
        blk[:, :, 0] = -12.0
        blk[:, :, 31] = -10.5
        blk[:, :, n - 2 :] = 9.0
        biases.append(blk)
    valid_k = torch.arange(n) < (n - 3)

    def _build(*, local_band_tiles: int | None, host_bases: bool = False):
        w = PackedLogitWriter(
            num_blocks, h, n, "int4", "cpu", band_rows=17,
            host_bases=host_bases, local_band_tiles=local_band_tiles,
        )
        for r0 in range(0, n, 17):
            r1 = min(n, r0 + 17)
            for b in range(num_blocks):
                w.write_band(b, r0, biases[b][:, r0:r1, :], valid_k=valid_k, backend="torch")
        return w.finish()

    with (
        _build(local_band_tiles=None) as c_prot,
        _build(local_band_tiles=0) as c_bare,
        _build(local_band_tiles=None, host_bases=True) as c_host,
    ):
        assert c_prot.local_band_nbytes > 0 and c_bare.local_band_nbytes == 0
        assert c_host.gpu_nbytes == 0 and c_host.host_base_nbytes == c_prot.gpu_nbytes
        with PackedLogitSession(c_prot) as s_prot:
            tel = s_prot.telemetry()
            assert tel["local_band_tiles"] == 1 and tel["local_band_nbytes"] == c_prot.local_band_nbytes

        raw0 = biases[0][:, :, : n - 3].float()
        rec_prot = unpack_int4_bias(c_prot.bases[0])[:, :, : n - 3]
        rec_bare = unpack_int4_bias(c_bare.bases[0])[:, :, : n - 3]
        assert torch.equal(unpack_int4_bias(c_host.bases[0]), unpack_int4_bias(c_prot.bases[0]))
        d_valid = torch.arange(n - 4)
        err_prot = (rec_prot[:, d_valid, d_valid + 1] - raw0[:, d_valid, d_valid + 1]).abs()
        err_bare = (rec_bare[:, d_valid, d_valid + 1] - raw0[:, d_valid, d_valid + 1]).abs()
        assert float(err_prot.mean().item()) * 5.0 < float(err_bare.mean().item())
        assert float(err_prot.max().item()) < 0.25
        # Verify tile-seam covalent pairs (15, 16) and (31, 32) specifically.
        for seam in (15, 31):
            assert float((rec_prot[:, seam, seam + 1] - raw0[:, seam, seam + 1]).abs().max().item()) < 0.25


@pytest.mark.cuda
@needs_cuda_triton
def test_cuda_packed_logit_session_overlap_false_matches_true_and_records_cpu_pack():
    g = torch.Generator(device="cpu").manual_seed(79)
    num_blocks, h, n, b_sz, d = 3, 8, 45, 2, 48
    biases = [(torch.randn((h, n, n), generator=g) * 2.0).to(torch.bfloat16) for _ in range(num_blocks)]
    valid_k_cpu = torch.ones(n, dtype=torch.bool)
    coords_gpu = (torch.randn((b_sz, n, 3), generator=g) * 8.0).cuda()
    valid_k_gpu = valid_k_cpu.cuda()

    w = PackedLogitWriter(num_blocks, h, n, "u2max-3d", "cuda", band_rows=32)
    for r0 in range(0, n, 32):
        r1 = min(n, r0 + 32)
        for blk in range(num_blocks):
            w.write_band(blk, r0, biases[blk][:, r0:r1, :].cuda(), valid_k=valid_k_gpu, backend="triton")
    cache = w.finish()
    try:
        q = (torch.randn((b_sz, h, n, d), generator=g) * 0.4).cuda()
        k = (torch.randn((b_sz, h, n, d), generator=g) * 0.4).cuda()
        v = (torch.randn((b_sz, h, n, d), generator=g) * 0.4).cuda()
        km = valid_k_gpu[None].expand(b_sz, n).contiguous()
        sigma = torch.tensor(0.5, device="cuda")

        with (
            PackedLogitSession(cache, r_cut=12.0, sigma_cut=16.0, overlap=True) as sess_ov,
            PackedLogitSession(cache, r_cut=12.0, sigma_cut=16.0, overlap=False) as sess_ser,
        ):
            rec = Recorder()
            prev = set_recorder(rec)
            try:
                rec.phase("diff")
                sess_ov.update_centroids(coords_gpu, valid_k_gpu, slot=0)
                out_ov = [
                    packed_bias_attention(q, k, v, b, key_mask=km, mask_mode="additive", backend="triton")
                    for b in sess_ov.blocks_for_step(sigma, slot=0)
                ]
                sess_ser.update_centroids(coords_gpu, valid_k_gpu, slot=0)
                out_ser = [
                    packed_bias_attention(q, k, v, b, key_mask=km, mask_mode="additive", backend="triton")
                    for b in sess_ser.blocks_for_step(sigma, slot=0)
                ]
                torch.cuda.synchronize()
            finally:
                set_recorder(prev)
            for a, b in zip(out_ov, out_ser, strict=True):
                assert torch.equal(a, b)
            assert rec.summary()["diff"]["loads"] > 0
            assert rec.overhead()["diff"]["cpu_pack_s"] > 0.0
    finally:
        cache.close()
    assert cache.closed
