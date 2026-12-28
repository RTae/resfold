"""Unit tests for Layer 3 VirtualFold runtime modules.

Covers:
  - ``src/runtime/block_table.py``: Algorithm 1 Entry Guard, ``BlockTableLayout``, ``HostOrbitTable``,
    ``VirtualPairTable``, and ``VirtualBandReader`` streaming un-sharing.
  - ``src/runtime/host_orbit_logits.py``: Algorithm 3 ``HostOrbitLogits``, ``build_host_orbit_logits``,
    and ``summarize_orbit_logits_events``.
  - ``src/runtime/virtualfold.py``: Algorithm 3 ``plan_virtualfold`` across all 7 Concept 12/VirtualFold
    regimes plus ``M = 1``, ``HostRingScratchSlabs``, and ``ring_window_trimul_ooc`` exact ``9 * S_d / M``
    PCIe accounting and ``active_pinned_bytes() == 0`` cleanup.
"""

from __future__ import annotations

import pytest
import torch

from src.kernels.triangle_multiplication import (
    TriangleMultiplicationWeights,
    reference_triangle_multiplication,
)
from src.ops import virtual_pair as virtual_pair_ops
from src.runtime import virtualfold as virtualfold_mod
from src.runtime.block_table import (
    BlockTableLayout,
    HostOrbitTable,
    VirtualBandReader,
    VirtualPairTable,
    detect_block_table,
    expand_table_to_dense,
    project_dense_to_table,
)
from src.runtime.constants import GIB
from src.runtime.host_grid import HostGrid, active_pinned_bytes
from src.runtime.host_orbit_logits import (
    build_host_orbit_logits,
    estimate_host_stack_bytes,
    estimate_orbit_logits_bytes,
    should_offload_orbit_logits,
    summarize_orbit_logits_events,
)
from src.runtime.offload_events import Recorder
from src.runtime.virtualfold import (
    HostRingScratchSlabs,
    VirtualFoldConfig,
    plan_virtualfold,
    ring_window_trimul_ooc,
)


def _ban_torch_fft(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbidden(*_args, **_kwargs):
        raise AssertionError("torch.fft is strictly forbidden in Pure-CS VirtualFold")

    for name in ("fft", "ifft", "rfft", "irfft", "fftn", "ifftn", "rfftn", "irfftn"):
        if hasattr(torch.fft, name):
            monkeypatch.setattr(torch.fft, name, _forbidden)


def _rel_rmse(got: torch.Tensor, ref: torch.Tensor) -> float:
    diff = got.float() - ref.float()
    return float(torch.linalg.vector_norm(diff).item()) / max(1e-12, float(torch.linalg.vector_norm(ref.float()).item()))


def _make_stoich_features(
    chains: list[tuple[int, int, int, int]],  # (asym_id, entity_id, sym_id, length)
    *,
    pad_tokens: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    asym, ent, sym = [], [], []
    for aid, eid, sid, length in chains:
        asym.append(torch.full((length,), aid, dtype=torch.long))
        ent.append(torch.full((length,), eid, dtype=torch.long))
        sym.append(torch.full((length,), sid, dtype=torch.long))
    if pad_tokens > 0:
        asym.append(torch.zeros((pad_tokens,), dtype=torch.long))
        ent.append(torch.zeros((pad_tokens,), dtype=torch.long))
        sym.append(torch.zeros((pad_tokens,), dtype=torch.long))
    asym_t = torch.cat(asym)
    ent_t = torch.cat(ent)
    sym_t = torch.cat(sym)
    n_val = int(asym_t.numel()) - pad_tokens
    valid_mask = torch.zeros((int(asym_t.numel()),), dtype=torch.bool)
    valid_mask[:n_val] = True
    return asym_t, ent_t, sym_t, valid_mask


def _synthetic_layout(m: int, unit_len: int, n_pad: int | None = None, *, group_type: str | None = None) -> BlockTableLayout:
    n_val = m * unit_len
    eff_n_pad = n_val if n_pad is None else n_pad
    chains = [(u + 1, 1, u + 1, unit_len) for u in range(m)]
    asym, ent, sym, vmask = _make_stoich_features(chains, pad_tokens=eff_n_pad - n_val)
    return detect_block_table(asym, ent, sym, valid_mask=vmask, group_type=group_type)


def _make_trimul_weights(c: int, seed: int) -> TriangleMultiplicationWeights:
    g = torch.Generator().manual_seed(seed)
    r = lambda *s, sc=0.25: torch.randn(*s, generator=g, dtype=torch.float32) * sc  # noqa: E731
    return TriangleMultiplicationWeights(
        ln_scale=1.0 + r(c, sc=0.1),
        ln_offset=r(c, sc=0.1),
        w_projection=r(c, 2 * c),
        w_gate=r(c, 2 * c),
        center_scale=1.0 + r(c, sc=0.1),
        center_offset=r(c, sc=0.1),
        w_output=r(c, c),
        w_gating=r(c, c),
    )


# ------------------------------------------------------------------ 1. Algorithm 1 Entry Guard & BlockTableLayout


def test_detect_block_table_m1_dense_and_nonuniform_fallbacks():
    # Pure M=1 monomer -> dense_m1.
    asym, ent, sym, vmask = _make_stoich_features([(1, 1, 1, 12)], pad_tokens=4)
    layout_m1 = detect_block_table(asym, ent, sym, valid_mask=vmask)
    assert layout_m1.mode == "dense_m1"
    assert layout_m1.group_type == "dense"
    assert layout_m1.is_virtual is False
    assert layout_m1.is_cyclic is True
    assert (layout_m1.m, layout_m1.k_phys, layout_m1.unit_len, layout_m1.n_valid, layout_m1.n_pad) == (1, 1, 12, 12, 16)
    assert layout_m1.block_lut.tolist() == [[0]]
    assert bool(layout_m1.tok_valid[:12].all()) and not bool(layout_m1.tok_valid[12:].any())
    assert bool((layout_m1.tok_to_copy[12:] == -1).all())

    # Coprime heteromer A2 B3 (gcd(2, 3) = 1) -> dense_m1.
    asym, ent, sym, vmask = _make_stoich_features([
        (1, 1, 1, 5), (2, 1, 2, 5), (3, 2, 1, 4), (4, 2, 2, 4), (5, 2, 3, 4),
    ])
    layout_coprime = detect_block_table(asym, ent, sym, valid_mask=vmask)
    assert layout_coprime.mode == "dense_m1"
    assert layout_coprime.m == 1

    # Non-uniform chain lengths within an entity -> dense_m1.
    asym, ent, sym, vmask = _make_stoich_features([(1, 1, 1, 6), (2, 1, 2, 5)])
    layout_asym = detect_block_table(asym, ent, sym, valid_mask=vmask)
    assert layout_asym.mode == "dense_m1"
    assert layout_asym.m == 1


def test_detect_block_table_pure_am_homomer_hetero_and_group_types():
    # Hetero-oligomer A2 B4 -> M_gcd = 2, copies_per_unit = {1: 1, 2: 2}, shuffled chain order + padding.
    asym, ent, sym, vmask = _make_stoich_features(
        [
            (4, 2, 2, 3),  # B copy 2
            (2, 1, 2, 5),  # A copy 2
            (5, 2, 3, 3),  # B copy 3
            (1, 1, 1, 5),  # A copy 1
            (3, 2, 1, 3),  # B copy 1
            (6, 2, 4, 3),  # B copy 4
        ],
        pad_tokens=5,
    )
    layout = detect_block_table(asym, ent, sym, valid_mask=vmask)
    assert layout.mode == "pure_am"
    assert layout.is_virtual is True
    assert layout.group_type == "cyclic"
    assert layout.m == 2
    assert layout.k_phys == 2
    assert layout.unit_len == 5 + 2 * 3
    assert layout.n_valid == 22
    assert layout.n_pad == 27
    assert layout.entity_copy_counts == {1: 2, 2: 4}
    assert layout.entity_copies_per_unit == {1: 1, 2: 2}
    assert layout.block_lut.tolist() == [[0, 1], [1, 0]]
    assert layout.detect_ms >= 0.0
    # Verify exact bijection between unit_idx and (tok_to_copy, tok_to_local).
    for u in range(layout.m):
        for i in range(layout.unit_len):
            tok = int(layout.unit_idx[u, i].item())
            assert int(layout.tok_to_copy[tok].item()) == u
            assert int(layout.tok_to_local[tok].item()) == i
            assert bool(layout.tok_valid[tok].item()) is True
    assert bool((layout.tok_to_copy[22:] == -1).all())

    # Exact Toeplitz / m2_exact / d2 LUTs and rebind_layout.
    layout_m2 = detect_block_table(asym, ent, sym, valid_mask=vmask, group_type="m2_exact")
    assert layout_m2.k_phys == 3
    assert layout_m2.block_lut.tolist() == [[0, 1], [2, 0]]
    assert layout_m2.as_cyclic().k_phys == 2

    layout_d2 = _synthetic_layout(4, 5, group_type="d2")
    assert layout_d2.k_phys == 4
    assert layout_d2.block_lut.tolist() == [[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]]

    z_cyc = torch.randn((2, layout.unit_len, layout.unit_len, 4), dtype=torch.float32)
    vpt = VirtualPairTable(z_cyc, layout)
    rebound = vpt.rebind_layout(layout_m2)
    assert rebound.shape == (3, layout.unit_len, layout.unit_len, 4)
    assert torch.equal(rebound[0], z_cyc[0])
    assert torch.equal(rebound[1], z_cyc[1])
    assert torch.equal(rebound[2], z_cyc[1])


def test_detect_block_table_validates_mismatches_permuted_valid_idx_and_explicit_n_pad():
    # 1. Mismatched asym_id / entity_id / sym_id lengths must fail upfront.
    with pytest.raises(ValueError, match="same shape"):
        detect_block_table(torch.ones(6, dtype=torch.long), torch.ones(5, dtype=torch.long), torch.ones(6, dtype=torch.long))

    # 2. Mismatched valid_mask vs asym_id length must fail instead of silently corrupting.
    asym, ent, sym, vmask = _make_stoich_features([(1, 1, 1, 6), (2, 1, 2, 6)], pad_tokens=4)
    with pytest.raises(ValueError, match="valid_mask length"):
        detect_block_table(asym[:14], ent[:14], sym[:14], valid_mask=vmask)

    # 3. Permuted valid_idx on full [N_pad] arrays maps every chain back to its exact global indices.
    asym_full = torch.tensor([1, 1, 1, 1, 2, 2, 2, 2], dtype=torch.long)
    ent_full = torch.ones(8, dtype=torch.long)
    sym_full = asym_full.clone()
    perm_idx = torch.tensor([4, 5, 6, 7, 0, 1, 2, 3], dtype=torch.long)
    layout_perm = detect_block_table(asym_full, ent_full, sym_full, valid_idx=perm_idx)
    assert layout_perm.mode == "pure_am" and layout_perm.m == 2 and layout_perm.unit_len == 4
    assert layout_perm.unit_idx[0].tolist() == [0, 1, 2, 3]
    assert layout_perm.unit_idx[1].tolist() == [4, 5, 6, 7]

    # 4. valid_idx with explicit n_pad: pre-filtered [n_valid] features succeed, ambiguous lengths fail.
    pre_asym = torch.tensor([1, 1, 1, 2, 2, 2], dtype=torch.long)
    pre_ent = torch.ones(6, dtype=torch.long)
    pre_sym = pre_asym.clone()
    vidx_shifted = torch.tensor([2, 3, 4, 5, 6, 7], dtype=torch.long)
    layout_pre = detect_block_table(pre_asym, pre_ent, pre_sym, valid_idx=vidx_shifted, n_pad=10)
    assert layout_pre.mode == "pure_am" and layout_pre.n_valid == 6 and layout_pre.n_pad == 10
    assert layout_pre.unit_idx[0].tolist() == [2, 3, 4]
    assert layout_pre.unit_idx[1].tolist() == [5, 6, 7]
    assert not bool(layout_pre.tok_valid[:2].any()) and not bool(layout_pre.tok_valid[8:].any())

    # Full padded arrays [16] with valid_idx [0..11] and n_pad=None infers n_pad=16 and slices cleanly.
    layout_inferred = detect_block_table(asym, ent, sym, valid_idx=torch.arange(12, dtype=torch.long))
    assert layout_inferred.n_valid == 12 and layout_inferred.n_pad == 16 and layout_inferred.m == 2

    # Ambiguous mismatch (len=14, valid_idx len=12, explicit n_pad=16) raises ValueError.
    with pytest.raises(ValueError, match="ambiguous"):
        detect_block_table(asym[:14], ent[:14], sym[:14], valid_idx=torch.arange(12, dtype=torch.long), n_pad=16)

    # Duplicate valid_idx entries are rejected.
    with pytest.raises(ValueError, match="unique"):
        detect_block_table(asym_full, ent_full, sym_full, valid_idx=torch.tensor([0, 0, 1, 2], dtype=torch.long))

    # BlockTableLayout enforces m * unit_len + tail_len == n_valid.
    with pytest.raises(ValueError, match="m \\* unit_len \\+ tail_len"):
        BlockTableLayout(
            mode="pure_am",
            group_type="cyclic",
            m=2,
            k_phys=2,
            unit_len=4,
            n_valid=9,  # mismatch: 2 * 4 + 0 != 9
            n_pad=10,
            unit_idx=torch.arange(8).view(2, 4),
            block_lut=torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
            rep_pairs=((0, 0), (0, 1)),
            tok_to_copy=torch.full((10,), -1, dtype=torch.long),
            tok_to_local=torch.zeros((10,), dtype=torch.long),
            tok_valid=torch.zeros((10,), dtype=torch.bool),
            entity_copy_counts={1: 2},
            entity_copies_per_unit={1: 1},
            entity_lengths={1: 4},
            m_gcd=2,
        )


# ------------------------------------------------------------------ 2. Algorithm 3 Auto-Policy (7 Regimes + M=1)


@pytest.mark.parametrize(
    "name,m,unit_len,n_pad,exp_trunk,exp_diff,exp_conf",
    [
        ("4k_10fd", 2, 1901, 3840, "GPU_RES", "GPU_RES", "GPU_RES"),
        ("8k_8vb4", 12, 688, 8256, "GPU_RES", "GPU_RES", "GPU_RES"),
        ("16k_8wht", 28, 577, 16156, "GPU_RES", "GPU_RES", "STREAM"),
        ("16k_m2", 2, 8192, 16384, "STREAM", "STREAM", "STREAM"),
        ("24k_9k09", 6, 3872, 23232, "STREAM", "STREAM", "STREAM"),
        ("24k_m4", 4, 6144, 24576, "STREAM", "STREAM", "STREAM"),
        ("32k_9e7z", 60, 548, 32880, "GPU_RES", "GPU_RES", "STREAM"),
        ("4k_m1", 1, 4096, 4096, "GPU_RES", "GPU_RES", "GPU_RES"),
        ("16k_m1", 1, 16384, 16384, "STREAM", "STREAM", "STREAM"),
    ],
)
def test_plan_virtualfold_all_concept12_regimes_and_m1(
    name: str,
    m: int,
    unit_len: int,
    n_pad: int,
    exp_trunk: str,
    exp_diff: str,
    exp_conf: str,
):
    # Lightweight BlockTableLayout matching exact (m, unit_len, n_pad) without allocating 32k tokens per test.
    # For realistic unit_idx we use a valid layout when small, or direct BlockTableLayout for 24k/32k.
    layout = _synthetic_layout(m, unit_len, n_pad=n_pad)
    cfg = VirtualFoldConfig(pair_dtype=torch.bfloat16, l_orb_dtype=torch.bfloat16)
    plan = plan_virtualfold(layout, v_gpu_bytes=80 * GIB, v_host_bytes=480 * GIB, cfg=cfg)

    assert plan.gpu_budget_bytes == int(0.90 * 80 * GIB)
    assert plan.trunk == exp_trunk, f"{name}: trunk {plan.trunk} != {exp_trunk}"
    assert plan.diffusion == exp_diff, f"{name}: diffusion {plan.diffusion} != {exp_diff}"
    assert plan.confidence == exp_conf, f"{name}: confidence {plan.confidence} != {exp_conf}"
    assert plan.trunk_on_host is (exp_trunk == "STREAM")
    assert plan.diffusion_on_host is (exp_diff == "STREAM")
    assert plan.confidence_on_host is (exp_conf == "STREAM")

    # Verify exact 0.90 * v_gpu decision rule on every phase.
    assert (plan.trunk == "GPU_RES") == (plan.trunk_working_bytes <= plan.gpu_budget_bytes)
    assert (plan.diffusion == "GPU_RES") == (plan.diffusion_working_bytes <= plan.gpu_budget_bytes)
    assert (plan.confidence == "GPU_RES") == (plan.confidence_working_bytes <= plan.gpu_budget_bytes)

    if name == "32k_9e7z":
        # 32k trunk + diffusion need 0 host bytes; dense confidence needs ~515 GiB > 0.90 * 480 GiB.
        assert plan.trunk_host_bytes == 0 and plan.diffusion_host_bytes == 0
        assert plan.trunk_fits_host and plan.diffusion_fits_host
        assert plan.confidence_fits_host is False
        plan_big_host = plan_virtualfold(layout, v_gpu_bytes=80 * GIB, v_host_bytes=640 * GIB, cfg=cfg)
        assert plan_big_host.confidence_fits_host is True
    if name == "8k_8vb4":
        # On 40 GiB A100, 8k_8vb4 trunk & diffusion stay GPU_RES while dense confidence streams!
        plan_a100 = plan_virtualfold(layout, v_gpu_bytes=40 * GIB, v_host_bytes=250 * GIB, cfg=cfg)
        assert (plan_a100.trunk, plan_a100.diffusion, plan_a100.confidence) == ("GPU_RES", "GPU_RES", "STREAM")


def test_plan_virtualfold_overrides_and_validation():
    layout = _synthetic_layout(2, 64, n_pad=128)
    cfg = VirtualFoldConfig(trunk_mode="stream", diffusion_mode="stream", confidence_mode="gpu")
    plan = plan_virtualfold(layout, v_gpu_bytes=80 * GIB, v_host_bytes=250 * GIB, cfg=cfg)
    assert (plan.trunk, plan.diffusion, plan.confidence) == ("STREAM", "STREAM", "GPU_RES")

    with pytest.raises(ValueError, match="gpu_utilization"):
        VirtualFoldConfig(gpu_utilization=1.5)
    with pytest.raises(ValueError, match="trunk_mode"):
        VirtualFoldConfig(trunk_mode="invalid")
    with pytest.raises(ValueError, match="v_gpu_bytes"):
        plan_virtualfold(layout, v_gpu_bytes=0, v_host_bytes=250 * GIB)


def test_virtualfold_config_step2b_fields_and_validation():
    default_cfg = VirtualFoldConfig()
    assert default_cfg.use_cuda_graph is True
    assert default_cfg.diffusion_allow_tf32 is None
    assert default_cfg.ring_channel_chunk is None

    explicit_cfg = VirtualFoldConfig(use_cuda_graph=False, diffusion_allow_tf32=True, ring_channel_chunk=64)
    assert explicit_cfg.use_cuda_graph is False
    assert explicit_cfg.diffusion_allow_tf32 is True
    assert explicit_cfg.ring_channel_chunk == 64
    assert VirtualFoldConfig(diffusion_allow_tf32=False).diffusion_allow_tf32 is False

    for bad_graph in (1, 0, "true", None):
        with pytest.raises(TypeError, match="use_cuda_graph"):
            VirtualFoldConfig(use_cuda_graph=bad_graph)  # type: ignore[arg-type]
    for bad_tf32 in (1, 0, "true", 0.5):
        with pytest.raises(TypeError, match="diffusion_allow_tf32"):
            VirtualFoldConfig(diffusion_allow_tf32=bad_tf32)  # type: ignore[arg-type]
    for bad_chunk in (0, -8, True):
        with pytest.raises(ValueError, match="ring_channel_chunk"):
            VirtualFoldConfig(ring_channel_chunk=bad_chunk)  # type: ignore[arg-type]


def test_plan_virtualfold_ring_channel_chunk_auto_regimes_and_override():
    cfg = VirtualFoldConfig(pair_dtype=torch.bfloat16, l_orb_dtype=torch.bfloat16, channels=128)

    # Regimes where 4 * m * L^2 * C * 2 <= 8 GiB -> auto ring_channel_chunk == 128.
    for m, unit_len, n_pad in ((2, 1901, 3840), (12, 688, 8256), (2, 2048, 4096)):
        layout = _synthetic_layout(m, unit_len, n_pad=n_pad)
        assert 4 * m * unit_len * unit_len * 128 * 2 <= 8 * GIB
        plan = plan_virtualfold(layout, v_gpu_bytes=80 * GIB, v_host_bytes=480 * GIB, cfg=cfg)
        assert plan.ring_channel_chunk == 128

    # Exact threshold crossing: 4 * 2 * 2049^2 * 128 * 2 > 8 GiB -> falls back to 32.
    layout_over = _synthetic_layout(2, 2049, n_pad=4098)
    assert 4 * 2 * 2049 * 2049 * 128 * 2 > 8 * GIB
    plan_over = plan_virtualfold(layout_over, v_gpu_bytes=80 * GIB, v_host_bytes=480 * GIB, cfg=cfg)
    assert plan_over.ring_channel_chunk == 32

    # Larger regimes (16k_8wht, 32k_9e7z) stay at ring_channel_chunk == 32.
    for m, unit_len, n_pad in ((28, 577, 16156), (60, 548, 32880)):
        layout = _synthetic_layout(m, unit_len, n_pad=n_pad)
        plan = plan_virtualfold(layout, v_gpu_bytes=80 * GIB, v_host_bytes=480 * GIB, cfg=cfg)
        assert plan.ring_channel_chunk == 32

    # Explicit override wins in both small and large regimes and updates working bytes.
    layout_4k = _synthetic_layout(2, 1901, n_pad=3840)
    plan_auto = plan_virtualfold(layout_4k, v_gpu_bytes=80 * GIB, v_host_bytes=480 * GIB, cfg=cfg)
    plan_32 = plan_virtualfold(
        layout_4k,
        v_gpu_bytes=80 * GIB,
        v_host_bytes=480 * GIB,
        cfg=VirtualFoldConfig(pair_dtype=torch.bfloat16, l_orb_dtype=torch.bfloat16, ring_channel_chunk=32),
    )
    assert plan_auto.ring_channel_chunk == 128
    assert plan_32.ring_channel_chunk == 32
    assert plan_auto.trunk_working_bytes > plan_32.trunk_working_bytes

    plan_big_override = plan_virtualfold(
        layout_over,
        v_gpu_bytes=80 * GIB,
        v_host_bytes=480 * GIB,
        cfg=VirtualFoldConfig(ring_channel_chunk=16),
    )
    assert plan_big_override.ring_channel_chunk == 16


# ------------------------------------------------------------------ 3. HostOrbitLogits Bit-Exactness & Lifecycle


class _FakeEvent:
    _clock = 0.0

    def __init__(self, enable_timing: bool = True):
        self.t_ms = 0.0

    def record(self, stream=None):
        _FakeEvent._clock += 1.0
        self.t_ms = _FakeEvent._clock

    def elapsed_time(self, other: _FakeEvent) -> float:
        return other.t_ms - self.t_ms


def test_host_orbit_logits_bit_exact_padding_reuse_and_exception_cleanup():
    assert active_pinned_bytes() == 0
    num_layers, num_heads, k_orb, unit_len, l_stride = 3, 4, 3, 19, 24
    g = torch.Generator().manual_seed(77)
    ref = torch.randn((num_layers, num_heads, k_orb, unit_len, unit_len), generator=g, dtype=torch.bfloat16)

    def _project_band(layer: int, k: int, r0: int, r1: int) -> torch.Tensor:
        return ref[layer, :, k, r0:r1, :].contiguous()

    with build_host_orbit_logits(
        num_layers=num_layers,
        num_heads=num_heads,
        k_orb=k_orb,
        unit_len=unit_len,
        l_stride=l_stride,
        dtype=torch.bfloat16,
        device="cpu",
        project_layer_k_band=_project_band,
        write_band_rows=7,  # non-divisible tail band
        pin=False,
        allocate_buffers=True,
    ) as holder:
        assert holder.logical_nbytes == estimate_orbit_logits_bytes(
            num_layers, num_heads, k_orb, unit_len, l_stride, torch.bfloat16,
        )
        assert holder.host_nbytes == estimate_host_stack_bytes(
            num_layers, num_heads, k_orb, l_stride, torch.bfloat16,
        )
        # Verify pad rows and pad columns are zeroed in HostStack.
        raw_vals = holder.stack.values().view(num_layers, num_heads, k_orb, l_stride, l_stride)
        assert bool((raw_vals[:, :, :, :, unit_len:] == 0).all())
        assert bool((raw_vals[:, :, :, unit_len:, :] == 0).all())

        # Verify bit-exact readback across 2 denoising steps reusing identical GPU/CPU buffer pointers.
        ptrs_step0 = [b.data_ptr() for b in holder.ensure_buffers("cpu")]
        for step in range(2):
            seen_layers = []
            for layer_idx, blk in holder.iter_layers("cpu"):
                seen_layers.append(layer_idx)
                assert tuple(blk.shape) == (num_heads, k_orb, unit_len, l_stride)
                assert torch.equal(blk[:, :, :, :unit_len], ref[layer_idx])
                assert bool((blk[:, :, :, unit_len:] == 0).all())
            assert seen_layers == [0, 1, 2]
            if step == 1:
                assert [b.data_ptr() for b in holder.ensure_buffers("cpu")] == ptrs_step0

    assert holder.closed is True
    assert active_pinned_bytes() == 0

    # Exception safety during build: stack closes cleanly and active_pinned_bytes() == 0.
    def _boom(layer: int, k: int, r0: int, r1: int) -> torch.Tensor:
        if layer == 1:
            raise RuntimeError("injected projection failure")
        return ref[layer, :, k, r0:r1, :].contiguous()

    with pytest.raises(RuntimeError, match="injected projection failure"):
        build_host_orbit_logits(
            num_layers=num_layers,
            num_heads=num_heads,
            k_orb=k_orb,
            unit_len=unit_len,
            l_stride=l_stride,
            dtype=torch.bfloat16,
            device="cpu",
            project_layer_k_band=_boom,
            write_band_rows=8,
            pin=False,
        )
    assert active_pinned_bytes() == 0

    # Routing helper and Recorder summary smoke test.
    assert should_offload_orbit_logits(24, 16, 2, 1901, 1904, torch.bfloat16) is False
    assert should_offload_orbit_logits(24, 16, 2, 8192, 8192, torch.bfloat16) is True

    rec = Recorder(event_factory=_FakeEvent)
    rec.phase("diff")
    s0, e0 = rec.event(), rec.event()
    rec.copy("load", s0, e0, 4 * GIB, item="slice")
    c0, c1 = rec.event(), rec.event()
    rec.compute("slice", c0, c1)
    rep = summarize_orbit_logits_events(rec, phase="diff")
    assert rep["loads"] == 1
    assert rep["gib_loaded"] == pytest.approx(4.0)
    assert rep["load_ms"] > 0.0 and rep["compute_ms"] > 0.0


# ------------------------------------------------------------------ 4. OOC T_A = 1 Ring-Window TriMul


@pytest.mark.parametrize("m", [1, 2, 3, 4])
@pytest.mark.parametrize("outgoing", [True, False])
@pytest.mark.parametrize("fast_variance", [True, False])
@pytest.mark.parametrize("store_gate,residual,exp_mult", [
    (False, True, 9.0),
    (True, True, 11.0),
    (True, False, 10.0),
])
def test_ring_window_trimul_ooc_exact_pcie_bytes_parity_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    m: int,
    outgoing: bool,
    fast_variance: bool,
    store_gate: bool,
    residual: bool,
    exp_mult: float,
):
    _ban_torch_fft(monkeypatch)
    assert active_pinned_bytes() == 0
    unit_len, c = 7, 12
    g = torch.Generator().manual_seed(900 + 17 * m + int(outgoing) + 2 * int(fast_variance))
    z_init = torch.randn((m, unit_len, unit_len, c), generator=g, dtype=torch.float32) * 0.4
    w = _make_trimul_weights(c, seed=220 + m)
    layout = _synthetic_layout(m, unit_len)

    dense_in = expand_table_to_dense(z_init, layout)
    mask = torch.ones((m * unit_len, m * unit_len), dtype=torch.float32)
    upd_dense = reference_triangle_multiplication(dense_in, mask, w, outgoing=outgoing, fast_variance=fast_variance)
    ref_dense = (dense_in + upd_dense) if residual else upd_dense
    ref_table = project_dense_to_table(ref_dense, layout)

    # Test with pre-allocated HostOrbitTable + HostRingScratchSlabs wrapped in VirtualPairTable.
    with (
        HostOrbitTable(m, unit_len, c, torch.float32, row_band=3, pin=False) as host_tbl,
        HostRingScratchSlabs(m, unit_len, c, torch.float32, channel_chunk=5, row_band=3, store_gate=store_gate, pin=False) as scratch,
    ):
        host_tbl.copy_from_tensor(z_init)
        vpt = VirtualPairTable(host_tbl, layout, device="cpu")
        ret, tel = ring_window_trimul_ooc(
            w, vpt, outgoing=outgoing, fast_variance=fast_variance, device="cpu",
            channel_chunk=5, row_band=3, backend="torch", residual=residual,
            store_gate=store_gate, pin=False, scratch_slabs=scratch,
        )
        assert ret is vpt
        got = host_tbl.to_tensor()

    assert active_pinned_bytes() == 0
    assert _rel_rmse(got, ref_table) <= 1e-5
    unit_bytes = m * unit_len * unit_len * c * 4
    assert tel["t_a_sweeps"] == 1
    assert tel["unit_bytes"] == unit_bytes
    assert tel["dense_s_d_bytes"] == m * unit_bytes
    assert tel["total_pcie_bytes"] == int(exp_mult) * unit_bytes
    assert tel["pcie_multiple_of_unit"] == pytest.approx(exp_mult)
    if not store_gate:
        assert tel["total_h2d_bytes"] == 5 * unit_bytes
        assert tel["total_d2h_bytes"] == 4 * unit_bytes
        assert tel["peak_slab_multiple_of_unit"] == pytest.approx(2.0)
    else:
        assert tel["peak_slab_multiple_of_unit"] == pytest.approx(3.0)
    assert tel["active_pinned_bytes_after"] == 0


def test_ring_window_trimul_ooc_raw_tensor_and_host_orbit_table_slab_copy(monkeypatch: pytest.MonkeyPatch):
    _ban_torch_fft(monkeypatch)
    m, unit_len, c = 3, 7, 8
    g = torch.Generator().manual_seed(950)
    z_init = torch.randn((m, unit_len, unit_len, c), generator=g, dtype=torch.float32) * 0.4
    w = _make_trimul_weights(c, seed=250)
    layout = _synthetic_layout(m, unit_len)

    # Raw tensor input (owned HostOrbitTable + HostRingScratchSlabs created and closed internally).
    z_raw = z_init.clone()
    ret, tel = ring_window_trimul_ooc(
        w, z_raw, outgoing=True, fast_variance=False, channel_chunk=3, row_band=2, backend="torch", pin=False,
    )
    assert ret is z_raw
    assert tel["total_pcie_bytes"] == 9 * m * unit_len * unit_len * c * 4
    assert active_pinned_bytes() == 0

    dense_in = expand_table_to_dense(z_init, layout)
    ref_dense = dense_in + reference_triangle_multiplication(
        dense_in, torch.ones((m * unit_len, m * unit_len)), w, outgoing=True, fast_variance=False,
    )
    assert _rel_rmse(z_raw, project_dense_to_table(ref_dense, layout)) <= 1e-5

    # Verify HostOrbitTable.copy_from_tensor never invokes whole-table .cpu() (slab-by-slab only).
    orig_cpu = torch.Tensor.cpu
    cpu_shapes: list[tuple[int, ...]] = []

    def _spy_cpu(self, *args, **kwargs):
        cpu_shapes.append(tuple(self.shape))
        return orig_cpu(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", _spy_cpu)
    with HostOrbitTable(m, unit_len, c, torch.float32, row_band=2, pin=False) as host_tbl:
        host_tbl.copy_from_tensor(z_init)
        assert all(s != tuple(z_init.shape) for s in cpu_shapes)
        assert torch.equal(host_tbl.to_tensor(), z_init)


# ------------------------------------------------------------------ 5. VirtualBandReader Streaming Un-sharing


@pytest.mark.parametrize("group_type", ["cyclic", "toeplitz_exact", "m2_exact", "dense"])
@pytest.mark.parametrize("host_backed", [False, True])
def test_virtual_band_reader_exact_dense_and_host_grid_unsharing(
    group_type: str,
    host_backed: bool,
):
    assert active_pinned_bytes() == 0
    if group_type == "dense":
        asym, ent, sym, vmask = _make_stoich_features([(1, 1, 1, 10)], pad_tokens=3)
        layout = detect_block_table(asym, ent, sym, valid_mask=vmask)
    else:
        m = 2 if group_type == "m2_exact" else 3
        # Shuffled chain order with trailing padded tokens.
        chains = [(u + 1, 1, m - u, 5) for u in range(m)]
        asym, ent, sym, vmask = _make_stoich_features(chains, pad_tokens=4)
        layout = detect_block_table(asym, ent, sym, valid_mask=vmask, group_type=group_type)

    c = 6
    g = torch.Generator().manual_seed(1100 + layout.k_phys)
    z_table = torch.randn((layout.k_phys, layout.unit_len, layout.unit_len, c), generator=g, dtype=torch.float32)
    ref_dense = expand_table_to_dense(z_table, layout)

    if host_backed:
        host_tbl = HostOrbitTable(layout.k_phys, layout.unit_len, c, torch.float32, row_band=2, pin=False)
        host_tbl.copy_from_tensor(z_table)
        vpt = VirtualPairTable(host_tbl, layout, device="cpu")
    else:
        vpt = VirtualPairTable(z_table, layout, device="cpu")

    try:
        reader = VirtualBandReader(vpt)
        # Check row bands and col bands with non-divisible band_rows=3.
        rows_rebuilt = torch.empty_like(ref_dense)
        cols_rebuilt = torch.empty_like(ref_dense)
        for start, stop, rb, cb in reader.read_row_and_col_bands(band_rows=3):
            rows_rebuilt[start:stop] = rb
            cols_rebuilt[:, start:stop] = cb
        assert torch.equal(rows_rebuilt, ref_dense)
        assert torch.equal(cols_rebuilt, ref_dense)

        # Streaming un-sharing straight into HostGrid (both row and tiled layouts).
        with reader.materialize_host_grid(band_rows=3, layout="rows", pin=False) as grid_rows:
            assert torch.equal(grid_rows.to_dense(), ref_dense)
        with HostGrid(layout.n_pad, c, torch.float32, layout="tiles", tile=4, pin=False) as grid_tiles:
            reader.unshare_to_host_grid(grid_tiles, band_rows=3)
            assert torch.equal(grid_tiles.to_dense(), ref_dense)
    finally:
        vpt.close()

    assert active_pinned_bytes() == 0


def test_virtual_band_reader_band_sized_intermediates_per_band_sync_and_no_host_bounce(
    monkeypatch: pytest.MonkeyPatch,
):
    m, unit_len, c, band_rows = 3, 8, 6, 3
    layout = _synthetic_layout(m, unit_len)
    g = torch.Generator().manual_seed(1200)
    z_table = torch.randn((m, unit_len, unit_len, c), generator=g, dtype=torch.float32)

    # 1. Spy on Tensor.index_select in row_band / col_band: never materialize a full [M, L, L, C] temp.
    vpt_gpu = VirtualPairTable(z_table, layout, device="cpu")
    reader_gpu = VirtualBandReader(vpt_gpu)
    orig_index_select = torch.Tensor.index_select
    selected_shapes: list[tuple[int, ...]] = []

    def _spy_index_select(self, dim, index):
        out = orig_index_select(self, dim, index)
        selected_shapes.append(tuple(out.shape))
        return out

    monkeypatch.setattr(torch.Tensor, "index_select", _spy_index_select)
    _ = reader_gpu.row_band(0, band_rows)
    _ = reader_gpu.col_band(0, band_rows)
    monkeypatch.undo()

    assert selected_shapes
    full_elems = m * unit_len * unit_len * c
    assert all(
        not (len(s) == 4 and s[1] == unit_len and s[2] == unit_len)
        for s in selected_shapes
    ), f"unexpected full-table intermediate in index_select: {selected_shapes}"
    assert all(
        (s[0] * s[1] * s[2] * s[3]) < full_elems for s in selected_shapes if len(s) == 4
    )

    # 2. Verify unshare_to_host_grid synchronizes per band (strict store -> sync interleaving).
    events_log: list[tuple[str, int, int]] = []
    with HostGrid(layout.n_pad, c, torch.float32, layout="rows", pin=False) as grid:
        orig_store_rows = grid.store_rows

        class _SpyEvent:
            def __init__(self, s0: int, s1: int):
                self.s0, self.s1 = s0, s1

            def synchronize(self) -> None:
                events_log.append(("sync", self.s0, self.s1))

        def _spy_store_rows(start: int, stop: int, band: torch.Tensor, **kw):
            events_log.append(("store", start, stop))
            orig_store_rows(start, stop, band, **kw)
            return _SpyEvent(start, stop)

        monkeypatch.setattr(grid, "store_rows", _spy_store_rows)
        reader_gpu.unshare_to_host_grid(grid, band_rows=band_rows)

    assert len(events_log) == 2 * ((layout.n_pad + band_rows - 1) // band_rows)
    for idx in range(0, len(events_log), 2):
        assert events_log[idx][0] == "store"
        assert events_log[idx + 1] == ("sync", events_log[idx][1], events_log[idx][2])

    # 3. Host-backed VirtualPairTable defaults unshare_to_host_grid to CPU (zero host->GPU->host bounce).
    with (
        HostOrbitTable(m, unit_len, c, torch.float32, row_band=3, pin=False) as host_tbl,
        HostGrid(layout.n_pad, c, torch.float32, layout="rows", pin=False) as grid2,
    ):
        host_tbl.copy_from_tensor(z_table)
        vpt_host = VirtualPairTable(host_tbl, layout, device="cpu")
        # Simulate a CUDA-associated host-backed table; device=None must still expand on CPU.
        vpt_host._device = torch.device("cuda", 0)
        reader_host = VirtualBandReader(vpt_host)
        seen_devs: list[torch.device] = []
        orig_row_band = reader_host.row_band

        def _spy_row_band(start: int, stop: int, *, device=None, dtype=None):
            seen_devs.append(torch.device(device))
            return orig_row_band(start, stop, device=device, dtype=dtype)

        monkeypatch.setattr(reader_host, "row_band", _spy_row_band)
        reader_host.unshare_to_host_grid(grid2, band_rows=band_rows)
        assert seen_devs and all(d.type == "cpu" for d in seen_devs)
        assert torch.equal(grid2.to_dense(), expand_table_to_dense(z_table, layout))


@pytest.mark.parametrize("m", [1, 2, 3, 4])
@pytest.mark.parametrize("unit_len", [7, 13, 16])
@pytest.mark.parametrize("outgoing", [True, False])
@pytest.mark.parametrize("store_gate", [False, True])
@pytest.mark.parametrize("channel_chunk", [4, 8, 16])
def test_ring_window_trimul_ooc_matches_ring_window_trimul_across_shapes_and_chunks(
    monkeypatch: pytest.MonkeyPatch,
    m: int,
    unit_len: int,
    outgoing: bool,
    store_gate: bool,
    channel_chunk: int,
):
    _ban_torch_fft(monkeypatch)
    assert active_pinned_bytes() == 0
    c = 16
    g = torch.Generator().manual_seed(1700 + 29 * m + 5 * unit_len + int(outgoing) + 2 * int(store_gate))
    z_init = torch.randn((m, unit_len, unit_len, c), generator=g, dtype=torch.float32) * 0.35
    w = _make_trimul_weights(c, seed=410 + m + unit_len)

    ref = z_init.clone()
    virtual_pair_ops.ring_window_trimul(
        w, ref, outgoing=outgoing, fast_variance=True, backend="torch", channel_chunk=channel_chunk,
    )

    got = z_init.clone()
    ret, tel = ring_window_trimul_ooc(
        w, got, outgoing=outgoing, fast_variance=True,
        channel_chunk=channel_chunk, row_band=5, backend="torch",
        store_gate=store_gate, pin=False,
    )
    assert ret is got
    assert _rel_rmse(got, ref) <= 1e-5
    assert tel["t_a_sweeps"] == 1
    assert tel["pcie_multiple_of_unit"] == pytest.approx(11.0 if store_gate else 9.0)
    assert tel["active_pinned_bytes_after"] == 0
    assert active_pinned_bytes() == 0


@pytest.mark.parametrize("m", [1, 2, 3, 4])
@pytest.mark.parametrize("unit_len", [7, 13])
@pytest.mark.parametrize("outgoing", [True, False])
def test_ring_window_trimul_ooc_stage2_16byte_padding_matches_unpadded(
    monkeypatch: pytest.MonkeyPatch,
    m: int,
    unit_len: int,
    outgoing: bool,
):
    _ban_torch_fft(monkeypatch)
    c = 16
    g = torch.Generator().manual_seed(1800 + 19 * m + 7 * unit_len + int(outgoing))
    z_bf16 = (torch.randn((m, unit_len, unit_len, c), generator=g, dtype=torch.float32) * 0.3).to(torch.bfloat16)
    w = _make_trimul_weights(c, seed=450 + m)

    ref = z_bf16.clone()
    virtual_pair_ops.ring_window_trimul(
        w, ref, outgoing=outgoing, fast_variance=True, backend="torch", bmm_dtype=torch.bfloat16, channel_chunk=8,
    )

    seen_bmm_dims: list[tuple[int, int, int]] = []
    orig_bmm = torch.bmm

    def _spy_bmm(a: torch.Tensor, b: torch.Tensor, *args, **kwargs):
        seen_bmm_dims.append((int(a.shape[1]), int(a.shape[2]), int(b.shape[2])))
        return orig_bmm(a, b, *args, **kwargs)

    monkeypatch.setattr(virtual_pair_ops, "_ring_window_pad_len", lambda n, _d, _dt: ((n + 7) // 8) * 8 - n)
    monkeypatch.setattr(torch, "bmm", _spy_bmm)

    got = z_bf16.clone()
    _, tel = ring_window_trimul_ooc(
        w, got, outgoing=outgoing, fast_variance=True,
        bmm_dtype=torch.bfloat16, channel_chunk=8, row_band=4, backend="torch", pin=False,
    )
    assert seen_bmm_dims
    assert all(d % 8 == 0 for triple in seen_bmm_dims for d in triple), f"unaligned GEMM dims: {seen_bmm_dims}"
    assert _rel_rmse(got, ref) <= 2e-2
    assert tel["t_a_sweeps"] == 1
    assert tel["pcie_multiple_of_unit"] == pytest.approx(9.0)
    assert active_pinned_bytes() == 0


def test_ring_window_trimul_ooc_double_buffered_prefetch_error_cleanup_and_recorder(
    monkeypatch: pytest.MonkeyPatch,
):
    _ban_torch_fft(monkeypatch)
    m, unit_len, c = 2, 10, 16
    g = torch.Generator().manual_seed(1900)
    z_init = torch.randn((m, unit_len, unit_len, c), generator=g, dtype=torch.float32) * 0.3
    w = _make_trimul_weights(c, seed=480)

    # 1. Verify Stage 1, 2, 3 double-buffering (2 distinct slot buffers) and prefetch ordering before bmm.
    events_trace: list[tuple[str, int]] = []
    orig_bmm = torch.bmm

    with (
        HostOrbitTable(m, unit_len, c, torch.float32, row_band=3, pin=False) as host_tbl,
        HostRingScratchSlabs(m, unit_len, c, torch.float32, channel_chunk=4, row_band=3, pin=False) as scratch,
    ):
        host_tbl.copy_from_tensor(z_init)
        z_load_ptrs: list[int] = []
        orig_z_load = host_tbl.slabs.load

        def _spy_z_load(r0: int, r1: int, out: torch.Tensor, **kw):
            z_load_ptrs.append(out.data_ptr())
            return orig_z_load(r0, r1, out, **kw)

        monkeypatch.setattr(host_tbl.slabs, "load", _spy_z_load)

        a_load_ptrs: list[int] = []
        for ci, sl in enumerate(scratch.a_chunk_slabs):
            orig_a_load = sl.load

            def _make_spy(orig_fn, chunk_i: int):
                def _spy(r0: int, r1: int, out: torch.Tensor, **kw):
                    if r0 == 0:
                        a_load_ptrs.append(out.data_ptr())
                        events_trace.append(("load_a", chunk_i))
                    return orig_fn(r0, r1, out, **kw)
                return _spy

            monkeypatch.setattr(sl, "load", _make_spy(orig_a_load, ci))

        def _spy_bmm(a: torch.Tensor, b: torch.Tensor, *args, **kwargs):
            events_trace.append(("bmm", int(a.shape[0])))
            return orig_bmm(a, b, *args, **kwargs)

        monkeypatch.setattr(torch, "bmm", _spy_bmm)
        _, tel = ring_window_trimul_ooc(
            w, host_tbl, outgoing=True, fast_variance=True,
            channel_chunk=4, row_band=3, backend="torch", pin=False, scratch_slabs=scratch,
        )
        assert tel["pcie_multiple_of_unit"] == pytest.approx(9.0)
        # Stage 1 (4 bands) + Stage 3 (4 bands): 2 distinct alternating z_band slots per stage.
        assert len(set(z_load_ptrs[:4])) == 2
        assert len(set(z_load_ptrs[4:])) == 2
        # Stage 2 prefetches chunk 0 AND chunk 1 before the first bmm runs.
        assert events_trace[0] == ("load_a", 0)
        assert events_trace[1] == ("load_a", 1)
        assert events_trace[2][0] == "bmm"
        assert len(set(a_load_ptrs[:4])) == 2

    assert active_pinned_bytes() == 0

    # 2. Error cleanup: exception raised mid-Stage-2 still closes owned HostOrbitTable & HostRingScratchSlabs.
    def _boom_bmm(*_a, **_kw):
        raise RuntimeError("injected stage2 bmm failure")

    monkeypatch.setattr(torch, "bmm", _boom_bmm)
    with pytest.raises(RuntimeError, match="injected stage2 bmm failure"):
        ring_window_trimul_ooc(
            w, z_init.clone(), outgoing=True, fast_variance=True,
            channel_chunk=4, row_band=3, backend="torch", pin=False,
        )
    assert active_pinned_bytes() == 0
    monkeypatch.setattr(torch, "bmm", orig_bmm)

    # 3. GPU-only wait helpers record Recorder stalls without calling host-blocking ev.synchronize().
    waited_events: list[object] = []
    waited_streams: list[object] = []

    class _FakeStream:
        def wait_event(self, ev) -> None:
            waited_events.append(ev)

        def wait_stream(self, s) -> None:
            waited_streams.append(s)

    class _NoHostSyncEvent:
        def synchronize(self) -> None:
            raise AssertionError("GPU wait helper must never call host-blocking ev.synchronize()")

    fake_cur = _FakeStream()
    fake_load = _FakeStream()
    fake_store = _FakeStream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev=None: fake_cur)
    rec = Recorder(event_factory=_FakeEvent)
    rec.phase("trunk")

    cuda_dev = torch.device("cuda", 0)
    ev1 = _NoHostSyncEvent()
    after_ev = virtualfold_mod._wait_events_gpu(cuda_dev, (ev1,), rec=rec, ring_kind="update", band_pos="first")
    assert after_ev is not None
    assert waited_events == [ev1]
    virtualfold_mod._join_streams_gpu(cuda_dev, (fake_load, fake_store), rec=rec, ring_kind="update")
    assert waited_streams == [fake_load, fake_store]

    summary = rec.summary()["trunk"]
    assert summary["stall_s"] > 0.0
    assert summary["ring_end_wait_s"] > 0.0
