"""Unit, memory-helper, stack, and CUDA tests for ``ResidualPairStream``."""

from __future__ import annotations

import importlib.util

import pytest
import torch

from src.kernels.residual_pair import RESIDUAL_PAIR_FORMATS
from src.kernels.triangle_multiplication import TriangleMultiplicationWeights
from src.ops.weights import (
    MSAAttentionWeights,
    OuterProductMeanWeights,
    PairBiasAttentionWeights,
    PairLogitsWeights,
    TransitionWeights,
    TriangleAttentionWeights,
)
from src.runtime import memory as runtime_memory
from src.runtime.host_grid import HostGrid, band_bounds
from src.runtime.policy import FastPolicy
from src.runtime.residual_pair_stream import ResidualPairStream
from src.stacks import gpu, host
from src.stacks.conventions import TrunkConventions
from src.stacks.weights import MSABlockWeights, PairformerBlockWeights, PairUpdateWeights

FORMATS = ("mxfp8_i4lo", "int4_i8lo")
TIGHT_RMSE = {"mxfp8_i4lo": 1e-2, "int4_i8lo": 5e-3}

needs_cuda = pytest.mark.skipif(
    not (torch.cuda.is_available() and importlib.util.find_spec("triton")),
    reason="needs CUDA and Triton",
)


def _cute_available() -> bool:
    return bool(
        torch.cuda.is_available()
        and importlib.util.find_spec("triton") is not None
        and importlib.util.find_spec("cutlass") is not None
        and torch.cuda.get_device_capability() >= (9, 0)
    )


needs_cute = pytest.mark.skipif(
    not _cute_available(),
    reason="needs SM90+ CUDA, Triton, and CuTe DSL",
)


def _rel_rmse(got: torch.Tensor, want: torch.Tensor) -> float:
    diff = (got.float() - want.float()).pow(2).sum().sqrt()
    denom = want.float().pow(2).sum().sqrt().clamp_min(1e-12)
    return float((diff / denom).item())


def _conventions(msa_block_order: str) -> TrunkConventions:
    return TrunkConventions(
        triangle_multiplication_fast_variance=(msa_block_order == "opm_first"),
        triangle_attention_fast_variance=(msa_block_order == "opm_first"),
        key_mask_swapped=(msa_block_order == "opm_first"),
        bias_from_untransposed=(msa_block_order == "opm_first"),
        triangle_mask_mode="where" if msa_block_order == "opm_first" else "additive",
        transition_fast_variance=(msa_block_order == "opm_first"),
        single_logits_fast_variance=(msa_block_order == "opm_first"),
        single_attention_fast_variance=False,
        single_attention_mask_mode="additive",
        outer_product_mean_fast_variance=(msa_block_order == "opm_first"),
        outer_product_mean_normalization=(
            "bias_then_divide" if msa_block_order == "opm_first" else "divide_then_bias"
        ),
        msa_attention_fast_variance=(msa_block_order == "opm_first"),
        msa_mask_mode="max_additive" if msa_block_order == "opm_first" else "pair_additive",
        msa_transition_masked=False,
        skip_last_msa_update=False,
        msa_block_order=msa_block_order,
    )


def _make_pair_updates(g: torch.Generator, cz: int = 128) -> PairUpdateWeights:
    def t(*shape, scale: float = 0.05):
        return (torch.randn(shape, generator=g) * scale).to(torch.float32)

    def ones(n):
        return torch.ones(n, dtype=torch.float32)

    def zeros(n):
        return torch.zeros(n, dtype=torch.float32)

    def trimul():
        return TriangleMultiplicationWeights(
            ln_scale=ones(cz),
            ln_offset=zeros(cz),
            w_projection=t(cz, 2 * cz),
            w_gate=t(cz, 2 * cz),
            center_scale=ones(cz),
            center_offset=zeros(cz),
            w_output=t(cz, cz),
            w_gating=t(cz, cz),
        )

    def triatt(h: int = 4, d: int = 16):
        return TriangleAttentionWeights(
            norm_scale=ones(cz),
            norm_offset=zeros(cz),
            pair_bias=t(cz, h),
            q=t(cz, h * d),
            k=t(cz, h * d),
            v=t(cz, h * d),
            gate=t(cz, h * d),
            output=t(h * d, cz),
            num_heads=h,
        )

    def transition(c: int, inter: int):
        return TransitionWeights(
            norm_scale=ones(c),
            norm_offset=zeros(c),
            glu=t(c, 2, inter),
            output=t(inter, c),
        )

    return PairUpdateWeights(
        triangle_multiplication_outgoing=trimul(),
        triangle_multiplication_incoming=trimul(),
        triangle_attention_starting=triatt(),
        triangle_attention_ending=triatt(),
        pair_transition=transition(cz, 2 * cz),
    )


def _make_pairformer_blocks(num_blocks: int = 2, cz: int = 128, cs: int = 64, seed: int = 5) -> list[PairformerBlockWeights]:
    g = torch.Generator().manual_seed(seed)

    def t(*shape, scale: float = 0.05):
        return (torch.randn(shape, generator=g) * scale).to(torch.float32)

    blocks = []
    for _ in range(num_blocks):
        hs, ds = 4, 16
        blocks.append(
            PairformerBlockWeights(
                pair=_make_pair_updates(g, cz),
                single_pair_logits=PairLogitsWeights(
                    norm_scale=torch.ones(cz), norm_offset=torch.zeros(cz), projection=t(cz, hs)
                ),
                single_attention=PairBiasAttentionWeights(
                    norm_scale=torch.ones(cs),
                    norm_offset=torch.zeros(cs),
                    q=t(cs, hs * ds),
                    q_bias=t(hs * ds),
                    k=t(cs, hs * ds),
                    v=t(cs, hs * ds),
                    gate=t(cs, hs * ds),
                    output=t(hs * ds, cs),
                    num_heads=hs,
                ),
                single_transition=TransitionWeights(
                    norm_scale=torch.ones(cs),
                    norm_offset=torch.zeros(cs),
                    glu=t(cs, 2, 2 * cs),
                    output=t(2 * cs, cs),
                ),
            )
        )
    return blocks


def _make_msa_blocks(num_blocks: int = 2, cz: int = 128, cm: int = 64, seed: int = 7) -> list[MSABlockWeights]:
    g = torch.Generator().manual_seed(seed)

    def t(*shape, scale: float = 0.05):
        return (torch.randn(shape, generator=g) * scale).to(torch.float32)

    blocks = []
    for _ in range(num_blocks):
        hm, dm, c_opm = 4, 16, 16
        blocks.append(
            MSABlockWeights(
                outer_product_mean=OuterProductMeanWeights(
                    norm_scale=torch.ones(cm),
                    norm_offset=torch.zeros(cm),
                    left=t(cm, c_opm),
                    right=t(cm, c_opm),
                    output=t(c_opm, c_opm, cz),
                    output_bias=t(cz),
                ),
                msa_attention=MSAAttentionWeights(
                    norm_scale=torch.ones(cm),
                    norm_offset=torch.zeros(cm),
                    pair_logits=PairLogitsWeights(
                        norm_scale=torch.ones(cz), norm_offset=torch.zeros(cz), projection=t(cz, hm)
                    ),
                    v=t(cm, hm, dm),
                    gate=t(cm, hm * dm),
                    output=t(hm * dm, cm),
                ),
                msa_transition=TransitionWeights(
                    norm_scale=torch.ones(cm),
                    norm_offset=torch.zeros(cm),
                    glu=t(cm, 2, 2 * cm),
                    output=t(2 * cm, cm),
                ),
                pair=_make_pair_updates(g, cz),
            )
        )
    return blocks


@pytest.mark.parametrize("fmt", FORMATS)
def test_stream_lifecycle_counters_and_exports_on_cpu(fmt, monkeypatch):
    n, band = 13, 4
    hi_bytes, lo_bytes = RESIDUAL_PAIR_FORMATS[fmt]
    num_bands = len(band_bounds(n, band))
    with ResidualPairStream(n, "cpu", band, fmt=fmt, backend="torch") as stream:
        assert stream.n == n
        assert stream.channels == 128
        assert stream.dtype == torch.bfloat16
        assert stream.gpu_z_nbytes == n * n * hi_bytes
        assert stream.host_z_nbytes == n * n * lo_bytes
        assert stream.read_only_hi_bypass is (fmt == "mxfp8_i4lo")

        stream.initialize_from_zeros()
        assert stream.whole().eq(0).all()

        z = torch.randn(n, n, 128, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
        stream.initialize_from_tensor(z)
        h2d_before = stream.pcie_h2d_bands

        read_default = [b.clone() for _, _, b in stream.read()]
        assert len(read_default) == num_bands
        if fmt == "mxfp8_i4lo":
            assert stream.gpu_hi_only_read_bands == num_bands
            assert stream.pcie_h2d_bands == h2d_before
        else:
            assert stream.gpu_hi_only_read_bands == 0
            assert stream.pcie_h2d_bands == h2d_before + num_bands

        exact_bands = torch.cat([b.clone() for _, _, b in stream.read(exact=True)], dim=0)
        assert _rel_rmse(exact_bands, z) < TIGHT_RMSE[fmt]
        assert torch.equal(stream.whole(), exact_bands)

        h2d_before = stream.pcie_h2d_bands
        d2h_before = stream.pcie_d2h_bands
        for start, _, b in stream.update("rows"):
            b.add_(0.25 * (start + 1))
        for start, _, b in stream.update("columns"):
            b.sub_(0.125 * (start + 1))
        assert stream.pcie_h2d_bands == h2d_before + 2 * num_bands
        assert stream.pcie_d2h_bands == d2h_before + 2 * num_bands

        want = z.float().clone()
        for start, stop in band_bounds(n, band):
            want[start:stop] += 0.25 * (start + 1)
        for start, stop in band_bounds(n, band):
            want[:, start:stop] -= 0.125 * (start + 1)
        assert _rel_rmse(stream.whole(), want) < TIGHT_RMSE[fmt]

        row_band = stream.read_band("rows", 4, 8, exact=True)
        col_band = stream.read_band("columns", 4, 8, exact=False)
        assert row_band.shape == (4, n, 128) and row_band.dtype == torch.bfloat16
        assert col_band.shape == (n, 4, 128) and col_band.dtype == torch.bfloat16
        assert torch.equal(row_band, stream.whole()[4:8])

        for export_dtype in (torch.bfloat16, torch.float32):
            grid = stream.export_to_host_grid(dtype=export_dtype)
            try:
                assert grid.dtype == export_dtype and not grid.closed
                assert _rel_rmse(grid.to_dense(), want.to(export_dtype)) < 2e-2
            finally:
                grid.close()

        tiles = [(0, 4, 0, 8), (0, 4, 8, n), (4, 8, 0, n)]
        for k, (r0, r1, c0, c1, blk) in enumerate(stream.blocks(tiles)):
            blk.add_(0.0625 * (k + 1))
            want[r0:r1, c0:c1] += 0.0625 * (k + 1)
        assert _rel_rmse(stream.whole(), want) < TIGHT_RMSE[fmt]
        ro_exact = [b.clone() for _, _, _, _, b in stream.blocks(tiles[:2], write_back=False, include_residual=True)]
        assert len(ro_exact) == 2 and torch.equal(ro_exact[0], stream.whole()[0:4, 0:8])
        ro_default = [b.clone() for _, _, _, _, b in stream.blocks(tiles[:2], write_back=False)]
        read_whole = torch.cat([b.clone() for _, _, b in stream.read()], dim=0)
        assert len(ro_default) == 2 and torch.equal(ro_default[0], read_whole[0:4, 0:8])
        with pytest.raises(RuntimeError, match="already running"):
            for _ in stream.read(exact=True):
                for _ in stream.read(exact=True):
                    pass
        with pytest.raises(ValueError, match="band_rows"):
            list(stream.bands("rows", 0))
        with pytest.raises(ValueError, match="neither loads nor writes back"):
            list(stream.bands("rows", load=False, write_back=False))

    assert stream.closed
    stream.close()  # idempotent
    with pytest.raises(RuntimeError, match="closed"):
        list(stream.read())
    with pytest.raises(RuntimeError, match="closed"):
        stream.read_band("rows", 0, 4)

    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    with pytest.raises(RuntimeError, match="requires a CUDA device"):
        ResidualPairStream(n, "cpu", band, fmt=fmt, backend="triton")


def test_stream_host_hi_placement_and_cute_device_check_on_cpu(monkeypatch):
    n, band = 13, 4
    hi_bytes, lo_bytes = RESIDUAL_PAIR_FORMATS["mxfp8_i4lo"]
    z = torch.randn(n, n, 128, generator=torch.Generator().manual_seed(17)).to(torch.bfloat16)
    with (
        ResidualPairStream(n, "cpu", band, fmt="mxfp8_i4lo", backend="torch", hi_placement="gpu") as gpu_stream,
        ResidualPairStream(n, "cpu", band, fmt="mxfp8_i4lo", backend="torch", hi_placement="host") as host_stream,
    ):
        assert host_stream.gpu_z_nbytes == 0
        assert host_stream.host_z_nbytes == n * n * (hi_bytes + lo_bytes)
        gpu_stream.initialize_from_tensor(z)
        host_stream.initialize_from_tensor(z)
        assert torch.equal(host_stream.whole(), gpu_stream.whole())

        # Read-only hi-only bypass on host hi_placement tracks host_hi_h2d_bands without lo traffic.
        h2d_lo_before = host_stream.pcie_h2d_bands
        h2d_hi_before = host_stream.host_hi_h2d_bands
        hi_bands = [b.clone() for _, _, b in host_stream.read()]
        ref_bands = [b.clone() for _, _, b in gpu_stream.read()]
        assert all(torch.equal(a, b) for a, b in zip(hi_bands, ref_bands, strict=True))
        assert host_stream.pcie_h2d_bands == h2d_lo_before
        assert host_stream.host_hi_h2d_bands == h2d_hi_before + len(band_bounds(n, band))

        for start, _, b in gpu_stream.update("rows"):
            b.add_(0.25 * (start + 1))
        for start, _, b in host_stream.update("rows"):
            b.add_(0.25 * (start + 1))
        assert torch.equal(host_stream.whole(), gpu_stream.whole())
        assert torch.equal(host_stream.read_band("columns", 4, 8, exact=False), gpu_stream.read_band("columns", 4, 8, exact=False))

        tiles = [(0, 4, 0, 8), (0, 4, 8, n), (4, 8, 0, n)]
        for k, (_, _, _, _, blk) in enumerate(gpu_stream.blocks(tiles)):
            blk.sub_(0.125 * (k + 1))
        for k, (_, _, _, _, blk) in enumerate(host_stream.blocks(tiles)):
            blk.sub_(0.125 * (k + 1))
        assert torch.equal(host_stream.whole(), gpu_stream.whole())

    with pytest.raises(RuntimeError, match="SM90"):
        ResidualPairStream(n, "cpu", band, backend="cute")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (8, 9))
    with pytest.raises(RuntimeError, match="SM90"):
        ResidualPairStream(n, "cuda:0", band, backend="cute")


def test_runtime_memory_helpers_support_residual_pair_stream():
    n, band = 13, 4
    z = torch.randn(n, n, 128, generator=torch.Generator().manual_seed(11)).to(torch.bfloat16)

    s1 = ResidualPairStream(n, "cpu", band, fmt="mxfp8_i4lo", backend="torch")
    try:
        s1.initialize_from_tensor(z)
        assert runtime_memory.pair_tokens(s1) == n
        store = {"pair": s1}
        runtime_memory.restore_pair(store, "cpu")
        assert store["pair"] is s1
        bands = list(runtime_memory.pair_bands(s1, band, "cpu"))
        rc_bands = list(runtime_memory.pair_row_and_column_bands(s1, band, "cpu"))
        assert len(bands) == len(band_bounds(n, band)) == len(rc_bands)

        runtime_memory.offload_pair_to_host(store)
        assert s1.closed and isinstance(store["pair"], HostGrid)
        assert _rel_rmse(store["pair"].to_dense(), z) < TIGHT_RMSE["mxfp8_i4lo"]
        runtime_memory.close_pair(store)
        assert store["pair"].closed
    finally:
        s1.close()

    s2 = ResidualPairStream(n, "cpu", band, fmt="int4_i8lo", backend="torch")
    try:
        s2.initialize_from_tensor(z)
        store2 = {"pair": s2}
        runtime_memory.pair_to_host_grid(store2)
        assert s2.closed and isinstance(store2["pair"], HostGrid)
        runtime_memory.close_pair(store2)
        assert store2["pair"].closed
    finally:
        s2.close()


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("msa_block_order", ["opm_first", "opm_after_msa"])
def test_stacks_host_pairformer_and_msa_agree_with_gpu_bf16_controls(fmt, msa_block_order):
    n, band, num_msa = 13, 4, 5
    conv = _conventions(msa_block_order)
    policy = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=band, trimul_band_rows=band)
    g = torch.Generator().manual_seed(17)
    pair0 = (torch.randn(n, n, 128, generator=g) * 0.5).to(torch.bfloat16)
    single0 = torch.randn(n, 64, generator=g).to(torch.float32)
    msa0 = torch.randn(num_msa, n, 64, generator=g).to(torch.bfloat16)
    seq_mask = torch.arange(n) < (n - 2)
    pair_mask = (seq_mask[:, None] & seq_mask[None, :]).float()
    msa_mask = seq_mask[None, :].expand(num_msa, -1).float()

    pf_blocks = _make_pairformer_blocks(num_blocks=2, cz=128, cs=64, seed=5)
    msa_blocks = _make_msa_blocks(num_blocks=2, cz=128, cm=64, seed=7)

    want_pair_pf, want_single = gpu.pairformer_stack(
        pf_blocks, pair0.clone(), single0.clone(), pair_mask, seq_mask.float(), policy=policy, conventions=conv
    )
    want_msa, want_pair_msa = gpu.msa_stack(
        msa_blocks, msa0.clone(), pair0.clone(), msa_mask, pair_mask, policy=policy, conventions=conv
    )

    with ResidualPairStream(n, "cpu", band, fmt=fmt, backend="torch") as pf_stream:
        pf_stream.initialize_from_tensor(pair0)
        got_stream, got_single = host.pairformer_stack(
            pf_blocks, pf_stream, single0.clone(), pair_mask, seq_mask.float(),
            policy=policy, conventions=conv, chained=True,
        )
        assert got_stream is pf_stream
        got_pair_pf = pf_stream.whole()
        assert got_pair_pf.isfinite().all() and got_single.isfinite().all()
        assert _rel_rmse(got_pair_pf, want_pair_pf) < 0.05
        assert _rel_rmse(got_single, want_single) < 0.05
        assert pf_stream.pcie_h2d_bands > 0 and pf_stream.pcie_d2h_bands > 0

        # Non-chained pairformer_iteration with float32 single_dtype projects logits via stream.read().
        policy_f32_single = FastPolicy(
            backend="torch", dtype=torch.bfloat16, single_dtype=torch.float32, band_rows=band, trimul_band_rows=band
        )
        _, step_single = host.pairformer_iteration(
            pf_blocks[0], pf_stream, pair_mask, single0.clone(), seq_mask.float(),
            policy=policy_f32_single, conventions=conv, chained=False,
        )
        assert step_single.isfinite().all()
        if fmt == "mxfp8_i4lo":
            assert pf_stream.gpu_hi_only_read_bands > 0

    with ResidualPairStream(n, "cpu", band, fmt=fmt, backend="torch") as msa_stream:
        msa_stream.initialize_from_tensor(pair0)
        chained_msa = msa_block_order == "opm_first"
        got_msa, got_stream = host.msa_stack(
            msa_blocks, msa0.clone(), msa_stream, msa_mask, pair_mask,
            policy=policy, conventions=conv, chained=chained_msa,
        )
        assert got_stream is msa_stream
        got_pair_msa = msa_stream.whole()
        assert got_msa.isfinite().all() and got_pair_msa.isfinite().all()
        assert _rel_rmse(got_msa, want_msa) < 0.05
        assert _rel_rmse(got_pair_msa, want_pair_msa) < 0.05
        assert msa_stream.pcie_h2d_bands > 0 and msa_stream.pcie_d2h_bands > 0


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize("fmt", FORMATS)
def test_stream_pinned_band_ring_and_triton_export_on_cuda(fmt):
    n, band = 37, 16
    num_bands = len(band_bounds(n, band))
    z = torch.randn(n, n, 128, dtype=torch.bfloat16, device="cuda", generator=torch.Generator("cuda").manual_seed(41))
    with ResidualPairStream(n, "cuda", band, fmt=fmt, backend="triton", prefetch_depth=1) as stream:
        assert stream.lo_grid.pinned
        stream.initialize_from_tensor(z)
        _ = list(stream.read(exact=False))
        if fmt == "mxfp8_i4lo":
            assert stream.gpu_hi_only_read_bands == num_bands and stream.pcie_h2d_bands == 0
        else:
            assert stream.pcie_h2d_bands == num_bands

        for start, _, b in stream.update("rows"):
            b.add_(0.25 + 0.01 * start)
        for start, _, b in stream.update("columns"):
            b.sub_(0.125 + 0.005 * start)
        want = z.float().clone()
        for start, stop in band_bounds(n, band):
            want[start:stop] += 0.25 + 0.01 * start
        for start, stop in band_bounds(n, band):
            want[:, start:stop] -= 0.125 + 0.005 * start
        assert _rel_rmse(stream.whole(), want) < TIGHT_RMSE[fmt]

        exported = stream.export_to_host_grid(pin=True)
        try:
            assert exported.pinned and exported.dtype == torch.bfloat16
            assert _rel_rmse(exported.to_dense(), want.cpu()) < TIGHT_RMSE[fmt]
        finally:
            exported.close()
    assert stream.closed


@pytest.mark.cuda
@needs_cuda
def test_stacks_host_chained_triton_uses_hi_only_reads_on_cuda():
    n, band = 32, 16
    conv = _conventions("opm_first")
    policy = FastPolicy(backend="triton", dtype=torch.bfloat16, band_rows=band, trimul_band_rows=band)
    g = torch.Generator().manual_seed(53)
    pair0 = (torch.randn(n, n, 128, generator=g) * 0.5).to(device="cuda", dtype=torch.bfloat16)
    single0 = torch.randn(n, 64, generator=g).to(device="cuda", dtype=torch.float32)
    seq_mask = torch.ones(n, device="cuda")
    pair_mask = torch.ones(n, n, device="cuda")
    blocks = [
        PairformerBlockWeights(
            pair=PairUpdateWeights(
                triangle_multiplication_outgoing=TriangleMultiplicationWeights(
                    **{
                        k: v.cuda()
                        for k, v in vars(b.pair.triangle_multiplication_outgoing).items()
                    }
                ),
                triangle_multiplication_incoming=TriangleMultiplicationWeights(
                    **{
                        k: v.cuda()
                        for k, v in vars(b.pair.triangle_multiplication_incoming).items()
                    }
                ),
                triangle_attention_starting=TriangleAttentionWeights(
                    **{
                        k: (v.cuda() if isinstance(v, torch.Tensor) else v)
                        for k, v in vars(b.pair.triangle_attention_starting).items()
                    }
                ),
                triangle_attention_ending=TriangleAttentionWeights(
                    **{
                        k: (v.cuda() if isinstance(v, torch.Tensor) else v)
                        for k, v in vars(b.pair.triangle_attention_ending).items()
                    }
                ),
                pair_transition=TransitionWeights(**{k: v.cuda() for k, v in vars(b.pair.pair_transition).items()}),
            ),
            single_pair_logits=PairLogitsWeights(**{k: v.cuda() for k, v in vars(b.single_pair_logits).items()}),
            single_attention=PairBiasAttentionWeights(
                **{
                    k: (v.cuda() if isinstance(v, torch.Tensor) else v)
                    for k, v in vars(b.single_attention).items()
                }
            ),
            single_transition=TransitionWeights(**{k: v.cuda() for k, v in vars(b.single_transition).items()}),
        )
        for b in _make_pairformer_blocks(num_blocks=2, cz=128, cs=64, seed=5)
    ]
    want_pair, want_single = gpu.pairformer_stack(
        blocks, pair0.clone(), single0.clone(), pair_mask, seq_mask, policy=policy, conventions=conv
    )
    with ResidualPairStream(n, "cuda", band, fmt="mxfp8_i4lo", backend="triton") as stream:
        stream.initialize_from_tensor(pair0)
        _, got_single = host.pairformer_stack(
            blocks, stream, single0.clone(), pair_mask, seq_mask, policy=policy, conventions=conv, chained=True
        )
        got_pair = stream.whole()
        assert stream.gpu_hi_only_read_bands > 0
        assert _rel_rmse(got_pair, want_pair) < 0.05 and _rel_rmse(got_single, want_single) < 0.05


@pytest.mark.cuda
@needs_cuda
def test_residual_pair_stream_records_pack_unpack_and_overlap_toggle_on_cuda():
    from src.runtime.offload_events import Recorder, set_recorder

    n, band = 32, 16
    z = torch.randn(n, n, 128, dtype=torch.bfloat16, device="cuda", generator=torch.Generator("cuda").manual_seed(61))
    ov_rec = Recorder()
    prev = set_recorder(ov_rec)
    try:
        ov_rec.phase("trunk")
        with ResidualPairStream(n, "cuda", band, fmt="mxfp8_i4lo", backend="triton", prefetch_depth=1) as stream:
            stream.initialize_from_tensor(z)
            for _, _, band_t in stream.update("rows"):
                band_t.add_(0.125)
            _ = list(stream.read(exact=False))
            out_ov = stream.whole().clone()
        ov_summary = ov_rec.summary()["trunk"]
        ov_overhead = ov_rec.overhead()["trunk"]
        assert ov_summary["loads"] > 0
        assert ov_overhead["pack_calls"] > 0 and ov_overhead["unpack_calls"] > 0 and ov_overhead["unpack_hi_calls"] > 0
        assert ov_overhead["quant_s"] > 0.0

        ser_rec = Recorder()
        set_recorder(ser_rec)
        ser_rec.phase("trunk")
        with ResidualPairStream(n, "cuda", band, fmt="mxfp8_i4lo", backend="triton", prefetch_depth=0) as ser_stream:
            ser_stream.initialize_from_tensor(z)
            for _, _, band_t in ser_stream.update("rows"):
                band_t.add_(0.125)
            out_ser = ser_stream.whole().clone()
        assert ser_rec.summary()["trunk"]["loads"] > 0
        assert _rel_rmse(out_ser, out_ov) < 1e-4
    finally:
        set_recorder(prev)


def test_host_grid_fp32_cast_exports_match_dense_and_support_cuda():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    z = torch.randn(13, 13, 128, dtype=torch.bfloat16, device=dev)
    g1 = runtime_memory.to_host_grid(z, dtype=torch.float32, band_rows=4)
    try:
        torch.testing.assert_close(g1.to_dense(), z.cpu().float())
    finally:
        g1.close()

    with ResidualPairStream(13, dev, 4, fmt="mxfp8_i4lo", backend="triton" if dev == "cuda" else "torch") as stream:
        stream.initialize_from_tensor(z)
        g2 = stream.export_to_host_grid(dtype=torch.float32, band_rows=4)
        try:
            torch.testing.assert_close(g2.to_dense(), stream.whole().cpu().float())
        finally:
            g2.close()


@pytest.mark.cuda
@needs_cute
@pytest.mark.parametrize("fmt", FORMATS)
def test_residual_pair_stream_cute_matches_triton_and_torch_on_cuda(fmt):
    """CuTe residual stream read/update matches Triton and PyTorch reference across tail bands on SM90+ CUDA."""
    n, band = 37, 16
    num_bands = len(band_bounds(n, band))
    z = torch.randn(n, n, 128, dtype=torch.bfloat16, device="cuda", generator=torch.Generator("cuda").manual_seed(73))
    want = z.float().clone()
    for start, stop in band_bounds(n, band):
        want[start:stop] += 0.25 + 0.01 * start
    for start, stop in band_bounds(n, band):
        want[:, start:stop] -= 0.125 + 0.005 * start

    read_outs: dict[str, torch.Tensor] = {}
    wholes: dict[str, torch.Tensor] = {}
    expected_hi_bands = num_bands if fmt == "mxfp8_i4lo" else 0
    for backend in ("cute", "triton", "torch"):
        with ResidualPairStream(n, "cuda", band, fmt=fmt, backend=backend, prefetch_depth=1) as stream:
            stream.initialize_from_tensor(z)
            read_outs[backend] = torch.cat([b.clone() for _, _, b in stream.read(exact=False)], dim=0)
            assert stream.gpu_hi_only_read_bands == expected_hi_bands
            for start, _, b in stream.update("rows"):
                b.add_(0.25 + 0.01 * start)
            for start, _, b in stream.update("columns"):
                b.sub_(0.125 + 0.005 * start)
            wholes[backend] = stream.whole().clone()

    assert _rel_rmse(read_outs["cute"], read_outs["triton"]) < 1e-3
    assert _rel_rmse(wholes["cute"], wholes["triton"]) < 1e-3
    assert _rel_rmse(wholes["cute"], wholes["torch"]) < 1e-3
    assert _rel_rmse(wholes["cute"], want) < TIGHT_RMSE[fmt]
