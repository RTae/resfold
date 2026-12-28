"""Unit tests for Layer 4 Pure-CS VirtualFold shared trunk stacks (``src/stacks/virtual.py``)."""

from __future__ import annotations

import pytest
import torch

from src.kernels import triattn_cute
from src.ops import virtual_pair
from src.ops.weights import (
    MSAAttentionWeights,
    OuterProductMeanWeights,
    PairBiasAttentionWeights,
    PairLogitsWeights,
    TransitionWeights,
    TriangleAttentionWeights,
    TriangleMultiplicationWeights,
)
from src.runtime.block_table import (
    HostOrbitTable,
    VirtualPairTable,
    detect_block_table,
    expand_table_to_dense,
)
from src.runtime.constants import GIB
from src.runtime.host_grid import active_pinned_bytes
from src.runtime.policy import FastPolicy
from src.runtime.virtualfold import VirtualFoldConfig, plan_virtualfold
from src.stacks import gpu, virtual
from src.stacks.conventions import TrunkConventions
from src.stacks.weights import MSABlockWeights, PairformerBlockWeights, PairUpdateWeights

AF3_LIKE = TrunkConventions(
    triangle_multiplication_fast_variance=True,
    triangle_attention_fast_variance=True,
    key_mask_swapped=True,
    bias_from_untransposed=True,
    triangle_mask_mode="where",
    transition_fast_variance=True,
    single_logits_fast_variance=True,
    single_attention_fast_variance=False,
    single_attention_mask_mode="additive",
    outer_product_mean_fast_variance=True,
    outer_product_mean_normalization="bias_then_divide",
    msa_attention_fast_variance=True,
    msa_mask_mode="max_additive",
    msa_transition_masked=False,
    skip_last_msa_update=False,
    msa_block_order="opm_first",
)

BOLTZ2_LIKE = TrunkConventions(
    triangle_multiplication_fast_variance=False,
    triangle_attention_fast_variance=False,
    key_mask_swapped=False,
    bias_from_untransposed=False,
    triangle_mask_mode="additive",
    transition_fast_variance=False,
    single_logits_fast_variance=False,
    single_attention_fast_variance=False,
    single_attention_mask_mode="additive",
    outer_product_mean_fast_variance=False,
    outer_product_mean_normalization="divide_then_bias",
    msa_attention_fast_variance=False,
    msa_mask_mode="pair_additive",
    msa_transition_masked=False,
    skip_last_msa_update=False,
    msa_block_order="opm_after_msa",
)

OPENFOLD3_LIKE = TrunkConventions(
    triangle_multiplication_fast_variance=False,
    triangle_attention_fast_variance=False,
    key_mask_swapped=False,
    bias_from_untransposed=True,
    triangle_mask_mode="additive",
    transition_fast_variance=False,
    single_logits_fast_variance=False,
    single_attention_fast_variance=False,
    single_attention_mask_mode="additive",
    outer_product_mean_fast_variance=False,
    outer_product_mean_normalization="bias_then_divide",
    msa_attention_fast_variance=False,
    msa_mask_mode="pair_additive",
    msa_transition_masked=True,
    skip_last_msa_update=True,
    msa_block_order="opm_first",
)

POLICY = FastPolicy(backend="torch", dtype=torch.float32, band_rows=3)


def _ban_torch_fft(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbidden(*_args, **_kwargs):
        raise AssertionError("torch.fft is strictly forbidden in Pure-CS VirtualFold stacks")

    for name in ("fft", "ifft", "rfft", "irfft", "fftn", "ifftn", "rfftn", "irfftn"):
        if hasattr(torch.fft, name):
            monkeypatch.setattr(torch.fft, name, _forbidden)


def _rel_rmse(got: torch.Tensor, ref: torch.Tensor) -> float:
    diff = got.float() - ref.float()
    return float(torch.linalg.vector_norm(diff).item()) / max(1e-12, float(torch.linalg.vector_norm(ref.float()).item()))


class _RandomWeights:
    def __init__(self, seed: int, *, cz: int = 12, cs: int = 16, cm: int = 8, heads: int = 2, dim: int = 4, opm: int = 4):
        self.g = torch.Generator().manual_seed(seed)
        self.cz, self.cs, self.cm, self.heads, self.dim, self.opm = cz, cs, cm, heads, dim, opm

    def __call__(self, *shape: int, scale: float = 0.25) -> torch.Tensor:
        return torch.randn(*shape, generator=self.g, dtype=torch.float32) * scale

    def norm(self, c: int) -> tuple[torch.Tensor, torch.Tensor]:
        return 1.0 + self(c, scale=0.1), self(c, scale=0.1)

    def transition(self, c: int) -> TransitionWeights:
        hidden = 2 * c
        return TransitionWeights(*self.norm(c), self(c, 2, hidden), self(hidden, c))

    def trimul(self) -> TriangleMultiplicationWeights:
        c = self.cz
        return TriangleMultiplicationWeights(
            *self.norm(c), self(c, 2 * c), self(c, 2 * c), *self.norm(c), self(c, c), self(c, c),
        )

    def triattn(self) -> TriangleAttentionWeights:
        c, h, d = self.cz, self.heads, self.dim
        hd = h * d
        return TriangleAttentionWeights(*self.norm(c), self(c, h), self(c, hd), self(c, hd), self(c, hd), self(c, hd), self(hd, c), h)

    def pair_updates(self) -> PairUpdateWeights:
        return PairUpdateWeights(self.trimul(), self.trimul(), self.triattn(), self.triattn(), self.transition(self.cz))

    def msa_block(self, *, skip_msa: bool = False) -> MSABlockWeights:
        opm = OuterProductMeanWeights(*self.norm(self.cm), self(self.cm, self.opm), self(self.cm, self.opm),
                                      self(self.opm, self.opm, self.cz), self(self.cz, scale=0.1))
        if skip_msa:
            return MSABlockWeights(opm, None, None, self.pair_updates())
        h, d = self.heads, self.dim
        pair_logits = PairLogitsWeights(*self.norm(self.cz), self(self.cz, h))
        msa_attn = MSAAttentionWeights(*self.norm(self.cm), pair_logits, self(self.cm, h, d),
                                       self(self.cm, h * d), self(h * d, self.cm))
        return MSABlockWeights(opm, msa_attn, self.transition(self.cm), self.pair_updates())

    def pairformer_block(self) -> PairformerBlockWeights:
        h, d = self.heads, self.dim
        hd = h * d
        logits = PairLogitsWeights(*self.norm(self.cz), self(self.cz, h))
        attn = PairBiasAttentionWeights(
            *self.norm(self.cs), self(self.cs, hd), self(hd, scale=0.1),
            self(self.cs, hd), self(self.cs, hd), self(self.cs, hd), self(hd, self.cs), h,
        )
        return PairformerBlockWeights(self.pair_updates(), logits, attn, self.transition(self.cs))


def _homomer_layout(m: int, unit_len: int):
    asym = torch.cat([torch.full((unit_len,), u + 1, dtype=torch.long) for u in range(m)])
    ent = torch.ones((m * unit_len,), dtype=torch.long)
    sym = asym.clone()
    return detect_block_table(asym, ent, sym)


@pytest.mark.parametrize("conventions_name,conventions", [
    ("af3", AF3_LIKE),
    ("boltz2", BOLTZ2_LIKE),
    ("openfold3", OPENFOLD3_LIKE),
])
@pytest.mark.parametrize("m", [2, 3])
@pytest.mark.parametrize("stream_ooc", [False, True])
def test_virtual_msa_and_pairformer_stacks_match_dense_gpu_no_fft(
    monkeypatch: pytest.MonkeyPatch,
    conventions_name: str,
    conventions: TrunkConventions,
    m: int,
    stream_ooc: bool,
):
    _ban_torch_fft(monkeypatch)
    assert active_pinned_bytes() == 0

    unit_len, s_rows, cz, cs, cm = 5, 4, 12, 16, 8
    n_tot = m * unit_len
    layout = _homomer_layout(m, unit_len)
    rw = _RandomWeights(seed=100 + 31 * m + len(conventions_name), cz=cz, cs=cs, cm=cm)

    msa_blocks = [
        rw.msa_block(skip_msa=False),
        rw.msa_block(skip_msa=conventions.skip_last_msa_update),
    ]
    pf_blocks = [rw.pairformer_block(), rw.pairformer_block()]

    g = torch.Generator().manual_seed(777 + m)
    z_init = torch.randn((m, unit_len, unit_len, cz), generator=g, dtype=torch.float32) * 0.35
    # Symmetric MSA and single track across copies -> dense stack stays exactly C_M equivariant.
    msa_unit = torch.randn((s_rows, unit_len, cm), generator=g, dtype=torch.float32) * 0.35
    msa_init = msa_unit.repeat(1, m, 1).contiguous()
    msa_mask = torch.ones((s_rows, n_tot), dtype=torch.float32)
    pair_mask = torch.ones((n_tot, n_tot), dtype=torch.float32)
    s_unit_init = torch.randn((unit_len, cs), generator=g, dtype=torch.float32) * 0.35
    single_dense_init = s_unit_init.repeat(m, 1).contiguous()
    seq_mask = torch.ones((n_tot,), dtype=torch.float32)

    # Dense reference via src/stacks/gpu.py.
    dense_pair_init = expand_table_to_dense(z_init, layout)
    ref_msa, ref_pair_after_msa = gpu.msa_stack(
        msa_blocks, msa_init, dense_pair_init, msa_mask, pair_mask, policy=POLICY, conventions=conventions,
    )
    ref_pair_final, ref_single_final = gpu.pairformer_stack(
        pf_blocks, ref_pair_after_msa, single_dense_init, pair_mask, seq_mask, policy=POLICY, conventions=conventions,
    )

    cfg = VirtualFoldConfig(
        pair_dtype=torch.float32,
        channels=cz,
        ring_channel_chunk=5,
        ooc_channel_chunk=5,
        ooc_row_band=2,
        trunk_mode="stream" if stream_ooc else "gpu",
    )
    plan = plan_virtualfold(layout, v_gpu_bytes=80 * GIB, v_host_bytes=250 * GIB, cfg=cfg)
    assert plan.trunk == ("STREAM" if stream_ooc else "GPU_RES")

    if stream_ooc:
        host_tbl = HostOrbitTable(m, unit_len, cz, torch.float32, row_band=2, pin=False)
        host_tbl.copy_from_tensor(z_init)
        vpt_in = VirtualPairTable(host_tbl, layout, device="cpu")
    else:
        vpt_in = VirtualPairTable(z_init.clone(), layout, device="cpu")

    try:
        z_before_snapshot = z_init.clone()
        got_msa, vpt_after_msa = virtual.virtual_msa_stack(
            msa_blocks, msa_init, vpt_in, msa_mask,
            pair_mask=pair_mask, plan=plan, policy=POLICY, conventions=conventions, inplace=False,
        )
        if not stream_ooc:
            # inplace=False must not mutate caller's GPU VirtualPairTable.
            assert torch.equal(vpt_in.z_table, z_before_snapshot)

        assert _rel_rmse(got_msa, ref_msa) <= 1e-5
        assert _rel_rmse(vpt_after_msa.to_dense(), ref_pair_after_msa) <= 1e-5
        z_after_msa_snap = vpt_after_msa.to_tensor().clone()

        # Unit-factored [L, Cs] single track path.
        vpt_final, got_s_unit = virtual.virtual_pairformer_stack(
            pf_blocks, vpt_after_msa, s_unit_init,
            plan=plan, policy=POLICY, conventions=conventions, inplace=False,
        )
        assert got_s_unit is not None and got_s_unit.shape == (unit_len, cs)
        assert _rel_rmse(vpt_final.to_dense(), ref_pair_final) <= 1e-5
        assert _rel_rmse(got_s_unit.repeat(m, 1), ref_single_final) <= 1e-5

        # Full-N [N_pad, Cs] single track path (via VirtualBandReader, zero dense [N, N, C]) with extra_logit_bias.
        # Tested on both GPU_RES and STREAM (host-backed) plans.
        extra_bias = torch.randn((n_tot, n_tot), generator=g, dtype=torch.float32) * 0.2
        ref_pair_eb, ref_single_eb = gpu.pairformer_stack(
            pf_blocks, ref_pair_after_msa, single_dense_init, pair_mask, seq_mask,
            policy=POLICY, conventions=conventions, extra_logit_bias=extra_bias,
        )
        if stream_ooc:
            host_eb = HostOrbitTable(m, unit_len, cz, torch.float32, row_band=2, pin=False)
            host_eb.copy_from_tensor(z_after_msa_snap)
            vpt_eb_in = VirtualPairTable(host_eb, layout, device="cpu")
        else:
            vpt_eb_in = vpt_after_msa
        try:
            vpt_eb, got_single_eb = virtual.virtual_pairformer_stack(
                pf_blocks, vpt_eb_in, single_dense_init, seq_mask=seq_mask,
                plan=plan, policy=POLICY, conventions=conventions, inplace=False, extra_logit_bias=extra_bias,
            )
            assert got_single_eb is not None and got_single_eb.shape == (n_tot, cs)
            assert _rel_rmse(vpt_eb.to_dense(), ref_pair_eb) <= 1e-5
            assert _rel_rmse(got_single_eb, ref_single_eb) <= 1e-5
        finally:
            if stream_ooc:
                vpt_eb_in.close()
    finally:
        vpt_in.close()

    assert active_pinned_bytes() == 0


def test_virtual_stacks_heteromer_padding_pair_only_and_boltz2_mixed_precision(
    monkeypatch: pytest.MonkeyPatch,
):
    _ban_torch_fft(monkeypatch)
    # Heteromer A2 B4 (M_gcd = 2, copies_per_unit = {1: 1, 2: 2}) with trailing padded tokens (n_pad > n_valid).
    chains = [
        (1, 1, 1, 3), (2, 1, 2, 3),
        (3, 2, 1, 2), (4, 2, 2, 2), (5, 2, 3, 2), (6, 2, 4, 2),
    ]
    asym = torch.cat([*(torch.full((n_c,), a, dtype=torch.long) for a, _, _, n_c in chains), torch.zeros(3, dtype=torch.long)])
    ent = torch.cat([*(torch.full((n_c,), e, dtype=torch.long) for _, e, _, n_c in chains), torch.zeros(3, dtype=torch.long)])
    sym = torch.cat([*(torch.full((n_c,), s, dtype=torch.long) for _, _, s, n_c in chains), torch.zeros(3, dtype=torch.long)])
    vmask = torch.zeros((int(asym.numel()),), dtype=torch.bool)
    vmask[:14] = True
    layout = detect_block_table(asym, ent, sym, valid_mask=vmask)
    assert layout.mode == "pure_am" and layout.m == 2 and layout.unit_len == 7 and layout.n_valid == 14 and layout.n_pad == 17

    cz, cs, cm = 12, 16, 8
    rw = _RandomWeights(seed=404, cz=cz, cs=cs, cm=cm)
    pf_blocks = [rw.pairformer_block()]
    g = torch.Generator().manual_seed(405)
    z_init = torch.randn((layout.m, layout.unit_len, layout.unit_len, cz), generator=g, dtype=torch.float32) * 0.3
    vpt = VirtualPairTable(z_init.clone(), layout, device="cpu")

    # 1. Pair-only Pairformer stack (single=None) matches dense on valid tokens.
    dense_in = expand_table_to_dense(z_init, layout)
    pm_pad = torch.zeros((layout.n_pad, layout.n_pad), dtype=torch.float32)
    pm_pad[: layout.n_valid, : layout.n_valid] = 1.0
    ref_pair_only = gpu.pairformer_iteration(
        pf_blocks[0], dense_in, pm_pad, single_act=None, seq_mask=None, policy=POLICY, conventions=AF3_LIKE,
    )
    vpt_only, got_none = virtual.virtual_pairformer_stack(
        pf_blocks, vpt, None, policy=POLICY, conventions=AF3_LIKE,
    )
    assert got_none is None
    assert _rel_rmse(vpt_only.to_dense()[: layout.n_valid, : layout.n_valid], ref_pair_only[: layout.n_valid, : layout.n_valid]) <= 1e-5

    # 2. Boltz-2 mixed precision: BF16 pair + FP32 single track (single_dtype=torch.float32).
    mixed_policy = FastPolicy(backend="torch", dtype=torch.bfloat16, single_dtype=torch.float32, band_rows=3)
    s_unit = torch.randn((layout.unit_len, cs), generator=g, dtype=torch.float32) * 0.3
    s_dense = torch.zeros((layout.n_pad, cs), dtype=torch.float32)
    for u in range(layout.m):
        s_dense[layout.unit_idx[u]] = s_unit
    seq_m_pad = vmask.to(torch.float32)
    ref_pair_mp, ref_single_mp = gpu.pairformer_stack(
        pf_blocks, dense_in.to(torch.bfloat16), s_dense, pm_pad, seq_m_pad,
        policy=mixed_policy, conventions=BOLTZ2_LIKE,
    )
    vpt_mp = VirtualPairTable(z_init.to(torch.bfloat16), layout, device="cpu")
    got_vpt_mp, got_s_mp = virtual.virtual_pairformer_stack(
        pf_blocks, vpt_mp, s_unit, policy=mixed_policy, conventions=BOLTZ2_LIKE,
    )
    assert got_vpt_mp.dtype == torch.bfloat16 and got_s_mp is not None and got_s_mp.dtype == torch.float32
    assert _rel_rmse(got_vpt_mp.to_dense()[: layout.n_valid, : layout.n_valid], ref_pair_mp[: layout.n_valid, : layout.n_valid]) <= 2e-2
    assert _rel_rmse(got_s_mp, ref_single_mp[layout.unit_idx[0]]) <= 2e-2


def test_virtual_stack_rejects_non_cyclic_table_and_missing_or_mismatched_seq_mask():
    asym = torch.cat([torch.full((4,), u + 1, dtype=torch.long) for u in range(2)])
    ent = torch.ones((8,), dtype=torch.long)
    layout_m2 = detect_block_table(asym, ent, asym, group_type="m2_exact")
    z = torch.zeros((3, 4, 4, 12), dtype=torch.float32)
    vpt_non_cyclic = VirtualPairTable(z, layout_m2)
    rw = _RandomWeights(seed=5)
    with pytest.raises(ValueError, match="cyclic"):
        virtual.virtual_pair_updates(rw.pair_updates(), vpt_non_cyclic, policy=POLICY, conventions=AF3_LIKE)

    layout_cyc = layout_m2.as_cyclic()
    vpt_cyc = VirtualPairTable(torch.zeros((2, 4, 4, 12), dtype=torch.float32), layout_cyc)
    with pytest.raises(ValueError, match="seq_mask"):
        virtual.virtual_pairformer_stack(
            [rw.pairformer_block()], vpt_cyc, torch.zeros((8, 16)), policy=POLICY, conventions=AF3_LIKE,
        )
    with pytest.raises(ValueError, match="mismatches seq_mask length"):
        virtual.virtual_pairformer_stack(
            [rw.pairformer_block()], vpt_cyc, torch.zeros((4, 16)), seq_mask=torch.ones(8),
            policy=POLICY, conventions=AF3_LIKE,
        )
    with pytest.raises(ValueError, match="extra_logit_bias requires a full-sequence single track"):
        virtual.virtual_pairformer_stack(
            [rw.pairformer_block()], vpt_cyc, torch.zeros((4, 16)), extra_logit_bias=torch.zeros((8, 8)),
            policy=POLICY, conventions=AF3_LIKE,
        )


def test_lse_single_attention_host_reuses_single_buffer_and_syncs_per_slab(monkeypatch: pytest.MonkeyPatch):
    """Spy test confirming `_lse_single_attention_host` reuses one staging buffer and synchronizes every slab event."""
    m, unit_len, cz, cs = 2, 7, 12, 16
    g = torch.Generator().manual_seed(77)
    z_table = torch.randn((m, unit_len, unit_len, cz), generator=g, dtype=torch.float32) * 0.2
    s_unit = torch.randn((unit_len, cs), generator=g, dtype=torch.float32) * 0.2
    rw = _RandomWeights(seed=78, cz=cz, cs=cs, cm=8)
    pf_blk = rw.pairformer_block()

    host_tbl = HostOrbitTable(m, unit_len, cz, torch.float32, row_band=3, pin=False)
    host_tbl.copy_from_tensor(z_table)
    try:
        assert len(host_tbl.slabs.bounds) == 3  # (0, 3), (3, 6), (6, 7) including tail slab
        orig_load = host_tbl.slabs.load
        seen_ptrs: list[int] = []
        sync_calls: list[tuple[int, int]] = []

        class _FakeEvent:
            def __init__(self, span: tuple[int, int]) -> None:
                self.span = span

            def synchronize(self) -> None:
                sync_calls.append(self.span)

        def _spy_load(start: int, stop: int, out: torch.Tensor, **kwargs):
            assert out.is_contiguous()
            seen_ptrs.append(out.data_ptr())
            orig_load(start, stop, out, **kwargs)
            return _FakeEvent((start, stop))

        monkeypatch.setattr(host_tbl.slabs, "load", _spy_load)

        got = virtual._lse_single_attention_host(
            pf_blk.single_pair_logits,
            pf_blk.single_attention,
            host_tbl,
            s_unit,
            policy=POLICY,
            conventions=AF3_LIKE,
        )
        assert got.shape == s_unit.shape and got.isfinite().all()
        assert len(seen_ptrs) == 3
        assert len(set(seen_ptrs)) == 1, f"expected single reused buffer across slabs, got ptrs={seen_ptrs}"
        assert sync_calls == list(host_tbl.slabs.bounds)
    finally:
        host_tbl.close()
    assert active_pinned_bytes() == 0


@pytest.mark.parametrize("stream_ooc", [False, True])
@pytest.mark.parametrize("conventions,expect_cute", [
    (AF3_LIKE, True),
    (BOLTZ2_LIKE, False),
    (OPENFOLD3_LIKE, False),
    (TrunkConventions(**{**AF3_LIKE.__dict__, "triangle_mask_mode": "additive"}), False),
    (TrunkConventions(**{**AF3_LIKE.__dict__, "bias_from_untransposed": False}), False),
    (TrunkConventions(**{**AF3_LIKE.__dict__, "key_mask_swapped": False}), False),
])
def test_virtual_pair_updates_forwards_cute_fp16_only_for_af3_conventions(
    monkeypatch: pytest.MonkeyPatch,
    stream_ooc: bool,
    conventions: TrunkConventions,
    expect_cute: bool,
):
    m, unit_len, cz = 2, 4, 12
    layout = _homomer_layout(m, unit_len)
    rw = _RandomWeights(seed=301, cz=cz)
    z_init = torch.zeros((m, unit_len, unit_len, cz), dtype=torch.bfloat16)

    policy = FastPolicy(
        backend="cute",
        dtype=torch.bfloat16,
        band_rows=4,
        triangle_attention_cute=triattn_cute.CHAMPION_PRESET,
    )

    seen_row0: list[tuple[bool, str | dict | None]] = []

    def _spy_row0(_w, z, *, transpose, cute_fp16=None, **_kw):
        seen_row0.append((transpose, cute_fp16))
        return z

    monkeypatch.setattr(virtual_pair, "ring_window_trimul", lambda _w, z, **_kw: z)
    monkeypatch.setattr(virtual, "ring_window_trimul_ooc", lambda _w, pair, **_kw: (pair, {}))
    monkeypatch.setattr(virtual_pair, "row0_triattn", _spy_row0)
    monkeypatch.setattr(gpu, "transition", lambda _w, act, *_a, **_kw: act)

    if stream_ooc:
        host_tbl = HostOrbitTable(m, unit_len, cz, torch.bfloat16, row_band=2, pin=False)
        host_tbl.copy_from_tensor(z_init)
        vpt = VirtualPairTable(host_tbl, layout, device="cpu")
    else:
        vpt = VirtualPairTable(z_init.clone(), layout, device="cpu")

    try:
        virtual.virtual_pair_updates(rw.pair_updates(), vpt, policy=policy, conventions=conventions)
    finally:
        vpt.close()

    want = triattn_cute.CHAMPION_PRESET if expect_cute else None
    assert seen_row0 == [(False, want), (True, want)]


def test_virtual_pair_updates_forwards_adaptive_or_explicit_ring_channel_chunk(monkeypatch: pytest.MonkeyPatch):
    m, unit_len, cz = 2, 4, 128
    layout = _homomer_layout(m, unit_len)
    rw = _RandomWeights(seed=302, cz=cz)
    z_init = torch.zeros((m, unit_len, unit_len, cz), dtype=torch.float32)

    seen_chunks: list[int | None] = []

    def _spy_trimul(_w, z, *, channel_chunk=None, **_kw):
        seen_chunks.append(channel_chunk)
        return z

    monkeypatch.setattr(virtual_pair, "ring_window_trimul", _spy_trimul)
    monkeypatch.setattr(virtual_pair, "row0_triattn", lambda _w, z, **_kw: z)
    monkeypatch.setattr(gpu, "transition", lambda _w, act, *_a, **_kw: act)

    vpt = VirtualPairTable(z_init.clone(), layout, device="cpu")

    # 1. No plan and no explicit channel_chunk -> None (lets ring_window_trimul pick adaptive 128/32).
    virtual.virtual_pair_updates(rw.pair_updates(), vpt, policy=POLICY, conventions=AF3_LIKE)
    assert seen_chunks == [None, None]

    # 2. Default plan (ring_channel_chunk=None -> resolved 128) forwards 128 unconditionally.
    seen_chunks.clear()
    default_plan = plan_virtualfold(
        layout, v_gpu_bytes=80 * GIB, v_host_bytes=250 * GIB,
        cfg=VirtualFoldConfig(pair_dtype=torch.float32, channels=cz, trunk_mode="gpu"),
    )
    assert default_plan.ring_channel_chunk == 128
    virtual.virtual_pair_updates(rw.pair_updates(), vpt, plan=default_plan, policy=POLICY, conventions=AF3_LIKE)
    assert seen_chunks == [128, 128]

    # 3. Plan with explicit ring_channel_chunk=32 honors 32 (never rewritten to None).
    seen_chunks.clear()
    explicit_32_plan = plan_virtualfold(
        layout, v_gpu_bytes=80 * GIB, v_host_bytes=250 * GIB,
        cfg=VirtualFoldConfig(pair_dtype=torch.float32, channels=cz, ring_channel_chunk=32, trunk_mode="gpu"),
    )
    assert explicit_32_plan.ring_channel_chunk == 32
    virtual.virtual_pair_updates(rw.pair_updates(), vpt, plan=explicit_32_plan, policy=POLICY, conventions=AF3_LIKE)
    assert seen_chunks == [32, 32]

    # 4. Explicit channel_chunk=8 overrides plan.
    seen_chunks.clear()
    virtual.virtual_pair_updates(
        rw.pair_updates(), vpt, plan=default_plan, policy=POLICY, conventions=AF3_LIKE, channel_chunk=8,
    )
    assert seen_chunks == [8, 8]


@pytest.mark.parametrize(
    "m,unit_len,n_pad,v_gpu_gib,expect_stage",
    [
        (2, 1024, 2048, 80, True),    # 2k on H100
        (2, 1024, 2048, 24, True),    # 2k on 24 GiB GPU
        (2, 1901, 3840, 80, True),    # 4k_10fd on H100 (force_ooc -> 2U fused)
        (2, 1901, 3840, 24, True),    # 4k_10fd on 24 GiB GPU
        (12, 688, 8256, 80, True),    # 8k_8vb4 on H100 (force_ooc -> 2U fused)
        (12, 688, 8256, 24, True),    # 8k_8vb4 on 24 GiB GPU
        (28, 577, 16156, 80, True),   # 16k_8wht on H100
        (60, 548, 32880, 80, True),   # 32k_9e7z on H100
        (60, 548, 32880, 24, False),  # 32k_9e7z on 24 GiB GPU -> fallback OOC
        (2, 8192, 16384, 80, False),  # 16k_m2 (U=32 GiB) -> fallback OOC T_A=1
        (6, 3872, 23232, 80, False),  # 24k_9k09 (U=21.4 GiB) -> fallback OOC T_A=1
        (4, 6144, 24576, 80, False),  # 24k_m4 (U=36 GiB) -> fallback OOC T_A=1
        (1, 16384, 16384, 80, False), # 16k_m1 (U=64 GiB) -> fallback OOC T_A=1
    ],
)
def test_can_stage_block_in_vram_decision_across_regimes_and_force_ooc(
    m: int,
    unit_len: int,
    n_pad: int,
    v_gpu_gib: int,
    expect_stage: bool,
):
    from types import SimpleNamespace

    from src.runtime.block_table import BlockTableLayout

    layout = BlockTableLayout(
        mode="dense_m1" if m == 1 else "pure_am",
        group_type="dense" if m == 1 else "cyclic",
        m=m,
        k_phys=m,
        unit_len=unit_len,
        n_valid=m * unit_len,
        n_pad=n_pad,
        unit_idx=torch.zeros((m, unit_len), dtype=torch.long),
        block_lut=torch.zeros((m, m), dtype=torch.int32),
        rep_pairs=tuple((0, k) for k in range(m)),
        tok_to_copy=torch.zeros((n_pad,), dtype=torch.long),
        tok_to_local=torch.zeros((n_pad,), dtype=torch.long),
        tok_valid=torch.ones((n_pad,), dtype=torch.bool),
        entity_copy_counts={1: m},
        entity_copies_per_unit={1: 1},
        entity_lengths={1: unit_len},
        m_gcd=m,
    )
    cfg = VirtualFoldConfig(pair_dtype=torch.bfloat16, channels=128, force_ooc=True)
    plan = plan_virtualfold(layout, v_gpu_bytes=v_gpu_gib * GIB, v_host_bytes=480 * GIB, cfg=cfg)
    assert plan.trunk == "STREAM"

    fake_pair = SimpleNamespace(
        is_host_backed=True,
        m=m,
        unit_len=unit_len,
        channels=128,
        n=n_pad,
        device=torch.device("cpu"),
        host_table=SimpleNamespace(row_band=256),
    )
    bf16_policy = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=64)
    assert virtual._can_stage_block_in_vram(fake_pair, plan, bf16_policy, None) is expect_stage  # type: ignore[arg-type]

    # Non-host-backed tables always return False.
    fake_gpu_pair = SimpleNamespace(**{**fake_pair.__dict__, "is_host_backed": False})
    assert virtual._can_stage_block_in_vram(fake_gpu_pair, plan, bf16_policy, None) is False  # type: ignore[arg-type]


@pytest.mark.parametrize("conventions", [AF3_LIKE, BOLTZ2_LIKE, OPENFOLD3_LIKE])
@pytest.mark.parametrize("force_fallback", [False, True])
def test_virtual_stacks_host_2u_staged_vs_ooc_fallback_parity_and_pcie_budget(
    monkeypatch: pytest.MonkeyPatch,
    conventions: TrunkConventions,
    force_fallback: bool,
):
    _ban_torch_fft(monkeypatch)
    assert active_pinned_bytes() == 0

    m, unit_len, s_rows, cz, cs, cm = 2, 7, 4, 16, 16, 8
    n_tot = m * unit_len
    layout = _homomer_layout(m, unit_len)
    rw = _RandomWeights(seed=610 + int(force_fallback), cz=cz, cs=cs, cm=cm)
    msa_blocks = [rw.msa_block(skip_msa=False), rw.msa_block(skip_msa=conventions.skip_last_msa_update)]
    pf_blocks = [rw.pairformer_block(), rw.pairformer_block()]

    g = torch.Generator().manual_seed(611)
    z_init = torch.randn((m, unit_len, unit_len, cz), generator=g, dtype=torch.float32) * 0.3
    msa_init = torch.randn((s_rows, unit_len, cm), generator=g, dtype=torch.float32).repeat(1, m, 1).contiguous() * 0.3
    msa_mask = torch.ones((s_rows, n_tot), dtype=torch.float32)
    pair_mask = torch.ones((n_tot, n_tot), dtype=torch.float32)
    s_unit_init = torch.randn((unit_len, cs), generator=g, dtype=torch.float32) * 0.3
    s_full_init = s_unit_init.repeat(m, 1).contiguous()
    seq_mask = torch.ones((n_tot,), dtype=torch.float32)
    extra_bias = torch.randn((n_tot, n_tot), generator=g, dtype=torch.float32) * 0.15

    # GPU-resident reference.
    vpt_ref_in = VirtualPairTable(z_init.clone(), layout, device="cpu")
    ref_msa, vpt_ref_msa = virtual.virtual_msa_stack(
        msa_blocks, msa_init, vpt_ref_in, msa_mask,
        pair_mask=pair_mask, policy=POLICY, conventions=conventions, inplace=False,
    )
    vpt_ref_pf, ref_s_unit = virtual.virtual_pairformer_stack(
        pf_blocks, vpt_ref_msa, s_unit_init, policy=POLICY, conventions=conventions, inplace=False,
    )
    vpt_ref_full, ref_s_full = virtual.virtual_pairformer_stack(
        pf_blocks, vpt_ref_msa, s_full_init, seq_mask=seq_mask,
        policy=POLICY, conventions=conventions, inplace=False, extra_logit_bias=extra_bias,
    )

    # Plan: tight v_gpu_bytes (4 GiB -> 0.75 * 4 = 3 GiB < 4 GiB overhead) triggers fallback naturally;
    # 80 GiB with force_ooc=True triggers 2U block-staged fusion!
    cfg = VirtualFoldConfig(
        pair_dtype=torch.float32,
        channels=cz,
        ooc_channel_chunk=8,
        ooc_row_band=3,
        force_ooc=True,
    )
    plan = plan_virtualfold(
        layout,
        v_gpu_bytes=(4 * GIB if force_fallback else 80 * GIB),
        v_host_bytes=250 * GIB,
        cfg=cfg,
    )
    assert plan.trunk == "STREAM"

    # Instrumentation counters.
    scratch_inits = 0
    ooc_calls = 0
    lse_host_calls = 0
    low_mem_flags: list[bool] = []
    copy_to_calls = 0
    copy_from_calls = 0

    orig_scratch = virtual.HostRingScratchSlabs
    orig_ooc = virtual.ring_window_trimul_ooc
    orig_lse_host = virtual._lse_single_attention_host
    orig_trimul = virtual_pair.ring_window_trimul
    orig_copy_to = HostOrbitTable.copy_to_tensor
    orig_copy_from = HostOrbitTable.copy_from_tensor

    def _spy_scratch(*a, **kw):
        nonlocal scratch_inits
        scratch_inits += 1
        return orig_scratch(*a, **kw)

    def _spy_ooc(*a, **kw):
        nonlocal ooc_calls
        ooc_calls += 1
        return orig_ooc(*a, **kw)

    def _spy_lse_host(*a, **kw):
        nonlocal lse_host_calls
        lse_host_calls += 1
        return orig_lse_host(*a, **kw)

    def _spy_trimul(*a, **kw):
        low_mem_flags.append(bool(kw.get("low_memory", False)))
        return orig_trimul(*a, **kw)

    def _spy_copy_to(self, *a, **kw):
        nonlocal copy_to_calls
        copy_to_calls += 1
        return orig_copy_to(self, *a, **kw)

    def _spy_copy_from(self, *a, **kw):
        nonlocal copy_from_calls
        copy_from_calls += 1
        return orig_copy_from(self, *a, **kw)

    monkeypatch.setattr(virtual, "HostRingScratchSlabs", _spy_scratch)
    monkeypatch.setattr(virtual, "ring_window_trimul_ooc", _spy_ooc)
    monkeypatch.setattr(virtual, "_lse_single_attention_host", _spy_lse_host)
    monkeypatch.setattr(virtual_pair, "ring_window_trimul", _spy_trimul)

    host_tbl = HostOrbitTable(m, unit_len, cz, torch.float32, row_band=3, pin=False)
    host_tbl.copy_from_tensor(z_init)
    vpt_host = VirtualPairTable(host_tbl, layout, device="cpu")
    assert virtual._can_stage_block_in_vram(vpt_host, plan, POLICY, None) is (not force_fallback)

    monkeypatch.setattr(HostOrbitTable, "copy_to_tensor", _spy_copy_to)
    monkeypatch.setattr(HostOrbitTable, "copy_from_tensor", _spy_copy_from)
    try:
        # 1. MSA stack (2 blocks).
        got_msa, vpt_after_msa = virtual.virtual_msa_stack(
            msa_blocks, msa_init, vpt_host, msa_mask,
            pair_mask=pair_mask, plan=plan, policy=POLICY, conventions=conventions, inplace=True,
        )
        assert _rel_rmse(got_msa, ref_msa) <= 1e-5
        if not force_fallback:
            assert scratch_inits == 0 and ooc_calls == 0
            assert low_mem_flags == [True] * (2 * len(msa_blocks))
            assert copy_to_calls == len(msa_blocks) and copy_from_calls == len(msa_blocks)
        else:
            assert scratch_inits == 1 and ooc_calls == 2 * len(msa_blocks)

        z_after_msa_snap = orig_copy_to(host_tbl, torch.empty_like(z_init))
        assert _rel_rmse(z_after_msa_snap, vpt_ref_msa.z_table) <= 1e-5

        # 2. Unit-single Pairformer stack (2 blocks).
        copy_to_calls = copy_from_calls = scratch_inits = ooc_calls = lse_host_calls = 0
        low_mem_flags.clear()
        vpt_pf, got_s_unit = virtual.virtual_pairformer_stack(
            pf_blocks, vpt_after_msa, s_unit_init,
            plan=plan, policy=POLICY, conventions=conventions, inplace=True,
        )
        assert got_s_unit is not None and ref_s_unit is not None
        assert _rel_rmse(orig_copy_to(host_tbl, torch.empty_like(z_init)), vpt_ref_pf.z_table) <= 1e-5
        assert _rel_rmse(got_s_unit, ref_s_unit) <= 1e-5
        if not force_fallback:
            assert scratch_inits == 0 and ooc_calls == 0 and lse_host_calls == 0
            assert low_mem_flags == [True] * (2 * len(pf_blocks))
            assert copy_to_calls == len(pf_blocks) and copy_from_calls == len(pf_blocks)
        else:
            assert scratch_inits == 1 and ooc_calls == 2 * len(pf_blocks)
            assert lse_host_calls == len(pf_blocks)

        # 3. Full-N single Pairformer stack with extra_logit_bias (2 blocks).
        orig_copy_from(host_tbl, z_after_msa_snap)
        copy_to_calls = copy_from_calls = scratch_inits = ooc_calls = 0
        low_mem_flags.clear()
        vpt_full, got_s_full = virtual.virtual_pairformer_stack(
            pf_blocks, vpt_host, s_full_init, seq_mask=seq_mask,
            plan=plan, policy=POLICY, conventions=conventions, inplace=True, extra_logit_bias=extra_bias,
        )
        assert got_s_full is not None and ref_s_full is not None
        assert _rel_rmse(orig_copy_to(host_tbl, torch.empty_like(z_init)), vpt_ref_full.z_table) <= 1e-5
        assert _rel_rmse(got_s_full, ref_s_full) <= 1e-5
        if not force_fallback:
            assert scratch_inits == 0 and ooc_calls == 0
            assert copy_to_calls == len(pf_blocks) and copy_from_calls == len(pf_blocks)
        else:
            assert scratch_inits == 1 and ooc_calls == 2 * len(pf_blocks)
    finally:
        vpt_host.close()

    assert active_pinned_bytes() == 0
