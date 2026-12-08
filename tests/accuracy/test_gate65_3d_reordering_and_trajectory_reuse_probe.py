"""CPU unit tests for Gate 65 (3D token reordering and O(N) trajectory working-set reuse)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from benchmarks.accuracy import gate65_3d_reordering_and_trajectory_reuse_probe as g65
from src.models.af3 import diffusion as af3_diffusion
from src.models.boltz2 import diffusion as boltz2_dm
from src.models.boltz2 import model as boltz2_model


@pytest.mark.parametrize("n", [32, 45, 64])
def test_orderings_are_exact_bijections(n: int) -> None:
    gen = torch.Generator().manual_seed(13)
    coords = torch.randn((n, 3), generator=gen, dtype=torch.float32) * 15.0
    adj = g65.contact_adjacency_from_coords(coords, r_cut=8.0)
    # Force an isolated disconnected node and two components to exercise multi-component RCM.
    adj[0, :] = False
    adj[:, 0] = False
    expected = torch.arange(n, dtype=torch.long)
    for perm in (
        g65.morton_3d_order(coords),
        g65.hilbert_3d_order(coords),
        g65.rcm_order_from_adjacency(adj),
    ):
        assert perm.shape == (n,)
        assert torch.equal(torch.sort(perm).values, expected)


def test_hilbert_3d_exact_lattice_continuity() -> None:
    pts = torch.cartesian_prod(torch.arange(4), torch.arange(4), torch.arange(4))
    idx = g65.hilbert_3d_index_from_int(pts, bits=2)
    assert torch.unique(idx).numel() == 64
    order = torch.argsort(idx)
    steps = (pts[order[1:]] - pts[order[:-1]]).abs().sum(dim=-1)
    assert bool((steps == 1).all())


def test_folded_bundle_3d_orderings_compact_tiles_and_preserve_contacts() -> None:
    # Build a 4-strand hairpin bundle where residues adjacent in 3D sit ~48 sequence indices apart.
    centroids, _, dgram = g65.make_synthetic_folded_trajectory(64, num_steps=4, low_noise_steps=2, seed=3)
    c = centroids[-1]
    seq_stats = g65.evaluate_ordering_tiles(c, torch.arange(64), r_cut=12.0)
    for perm in (
        g65.morton_3d_order(c),
        g65.hilbert_3d_order(c),
        g65.rcm_order_from_adjacency(g65.contact_adjacency_from_coords(c, 12.0)),
        g65.rcm_order_from_adjacency(g65.contact_adjacency_from_distogram(dgram)),
    ):
        re_stats = g65.evaluate_ordering_tiles(c, perm, r_cut=12.0)
        assert re_stats["n_contact_pairs"] == seq_stats["n_contact_pairs"]
        assert re_stats["n_active_tiles"] <= seq_stats["n_active_tiles"]
        assert re_stats["tile_fill_factor"] >= seq_stats["tile_fill_factor"]
    # Hilbert/Morton strictly reduce active 16x16 tiles on this 4-strand folded hairpin.
    hil_stats = g65.evaluate_ordering_tiles(c, g65.hilbert_3d_order(c), r_cut=12.0)
    assert hil_stats["n_active_tiles"] < seq_stats["n_active_tiles"]


def test_lru_tile_cache_reuse_and_monotonic_bytes() -> None:
    # Identical trajectory across 12 steps: miss rate after step 0 must be 0 -> 12x PCIe cut for all caches.
    static_step = torch.tensor([0, 1, 5, 16, 17, 22], dtype=torch.long)
    sim_static = g65.simulate_lru_tile_cache([static_step] * 12, total_heads=384)
    assert sim_static["jaccard_mean"] == 1.0
    assert sim_static["policies"]["lru_1.0x"]["total_fetched_tiles"] == 6
    assert sim_static["policies"]["lru_1.0x"]["pcie_cut_vs_no_cache"] == pytest.approx(12.0)

    # Slowly drifting synthetic bundle trajectory: monotonic bytes and strong PCIe cut.
    centroids, _, _ = g65.make_synthetic_folded_trajectory(64, num_steps=20, low_noise_steps=15, drift_std=0.08, seed=5)
    low_c = centroids[5:]
    perm = g65.hilbert_3d_order(low_c[0])
    step_ids = [g65.evaluate_ordering_tiles(c, perm, r_cut=12.0)["active_ids"] for c in low_c]
    sim_drift = g65.simulate_lru_tile_cache(step_ids, total_heads=384)
    p = sim_drift["policies"]
    assert sim_drift["jaccard_mean"] > 0.80
    assert (
        p["union_pinned"]["pcie_h2d_mib"]
        <= p["lru_1.5x"]["pcie_h2d_mib"]
        <= p["lru_1.25x"]["pcie_h2d_mib"]
        <= p["lru_1.0x"]["pcie_h2d_mib"]
        < p["no_cache"]["pcie_h2d_mib"]
    )
    assert p["lru_1.25x"]["pcie_cut_vs_no_cache"] > 5.0


def test_reordering_quant_equivariance_and_residual_recovery() -> None:
    gen = torch.Generator().manual_seed(21)
    n, h, d = 64, 4, 16
    centroids, _, dgram = g65.make_synthetic_folded_trajectory(n, num_steps=6, low_noise_steps=4, seed=21)
    c_ref = centroids[-1]
    dist_ref = torch.cdist(c_ref, c_ref)
    bias = (8.0 * torch.exp(-dist_ref / 6.0))[None].expand(h, n, n) + torch.randn((h, n, n), generator=gen) * 1.2
    cap = {
        "layer": 0,
        "step": 4,
        "t_hat": 5.0,
        "n_valid": n,
        "q": torch.randn((1, h, n, d), generator=gen) * 0.3,
        "k": torch.randn((1, h, n, d), generator=gen) * 0.3,
        "v": torch.randn((1, h, n, d), generator=gen) * 0.3,
        "bias": bias,
    }
    orderings = {
        "seq": torch.arange(n, dtype=torch.long),
        "distogram_rcm": g65.rcm_order_from_adjacency(g65.contact_adjacency_from_distogram(dgram)),
        "morton_entry": g65.morton_3d_order(c_ref),
        "hilbert_entry": g65.hilbert_3d_order(c_ref),
        "rcm_entry": g65.rcm_order_from_adjacency(g65.contact_adjacency_from_coords(c_ref, 12.0)),
    }
    q3 = g65.evaluate_reordering_quant_accuracy([cap], c_ref, orderings, r_cut=12.0, seed=4)
    for oname, odata in q3["orderings"].items():
        # Exact Level-1 permutation equivariance across all orderings.
        assert odata["arms"]["exact_perm"]["max_abs_err"] < 1e-5, oname
        u2_err = odata["arms"]["u2_max_g32"]["bias_worst_ratio_max"]
        res_err = odata["arms"]["u2_max_plus_int4_3d"]["bias_worst_ratio_max"]
        assert res_err < u2_err


def test_dry_cli_and_capture_hooks_patch_and_restore(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out_dir = tmp_path / "g65_dry"
    rc = g65.main(["--dry", "--out-dir", str(out_dir), "--seed", "7"])
    assert rc == 0
    out_file = out_dir / "gate65_results.json"
    assert out_file.is_file()
    data = json.loads(out_file.read_text())
    assert data["gate"] == "gate65"
    assert data["mode"] == "dry"
    assert data["passed"] is True
    dry_m = data["models"]["synthetic_dry"]
    assert "r_12" in dry_m["q1_tile_compaction"]
    assert "hilbert_entry" in dry_m["q2_trajectory_cache"]
    assert dry_m["q3_reordered_quant"]["orderings"]["hilbert_entry"]["arms"]["exact_perm"]["max_abs_err"] < 1e-5
    assert len(dry_m["q4_scaling_projection"]["entries"]) == 4

    # Verify _capture_af3_trajectory and _capture_boltz2_trajectory patch and restore cleanly.
    orig_dh = af3_diffusion.diffusion_head
    orig_sa = af3_diffusion.self_attention
    orig_b2_dgram = boltz2_model._distogram
    orig_b2_dn = boltz2_dm.denoise
    orig_b2_ly = boltz2_dm.diffusion_transformer_layer
    seen: dict[str, bool] = {}

    class _DummyAF3:
        def __init__(self, *args, **kwargs) -> None:
            _ = args, kwargs

        def atom_gathers(self, batch):
            _ = batch
            return None

        def run_trunk(self, batch, **kwargs):
            _ = batch, kwargs
            return {"pair": torch.zeros((8, 8, 16))}

        def distogram_head(self, batch, emb):
            _ = batch, emb
            return {"contact_probs": torch.eye(8)}

        def sample_diffusion(self, batch, emb, **kwargs):
            _ = batch, emb, kwargs
            seen["af3_dh_patched"] = af3_diffusion.diffusion_head is not orig_dh
            seen["af3_sa_patched"] = af3_diffusion.self_attention is not orig_sa

    monkeypatch.setattr(g65, "AF3Model", _DummyAF3)
    c_af3, t_af3, dg_af3, lc_af3, nv_af3 = g65._capture_af3_trajectory(
        params=None,
        config=None,
        batch={"seq_mask": torch.ones((8,), dtype=torch.float32), "pred_dense_atom_mask": torch.ones((8, 24))},
        backend="torch",
        device=torch.device("cpu"),
        seed=1,
        af3_recycles=0,
        sampling_steps=2,
        sigma_q3=12.0,
        target_diff_layers=(0,),
    )
    assert (c_af3, t_af3, lc_af3, nv_af3) == ([], [], [], 8)
    assert dg_af3.shape == (8, 8)
    assert seen["af3_dh_patched"] is True and seen["af3_sa_patched"] is True
    assert af3_diffusion.diffusion_head is orig_dh and af3_diffusion.self_attention is orig_sa

    class _DummyB2Config:
        token_transformer_depth = 24

    def _dummy_fold(params, batch, *, phase_hook=None, **kwargs):
        _ = params, batch, kwargs
        seen["b2_dg_patched"] = boltz2_model._distogram is not orig_b2_dgram
        seen["b2_dn_patched"] = boltz2_dm.denoise is not orig_b2_dn
        seen["b2_ly_patched"] = boltz2_dm.diffusion_transformer_layer is not orig_b2_ly
        if phase_hook is not None:
            phase_hook("diffusion")

    monkeypatch.setattr(g65, "parse_offload", lambda *a, **kw: None)
    monkeypatch.setattr(g65.boltz2_model, "fold", _dummy_fold)
    c_b2, t_b2, dg_b2, lc_b2, nv_b2 = g65._capture_boltz2_trajectory(
        params=None,
        config=_DummyB2Config(),
        batch={"token_pad_mask": torch.ones((1, 8), dtype=torch.float32)},
        backend="torch",
        device=torch.device("cpu"),
        seed=1,
        boltz2_recycles=0,
        sampling_steps=2,
        sigma_q3=12.0,
        target_diff_layers=(0,),
    )
    assert (c_b2, t_b2, lc_b2, nv_b2) == ([], [], [], 8)
    assert dg_b2.shape == (8, 8)
    assert seen["b2_dg_patched"] is True and seen["b2_dn_patched"] is True and seen["b2_ly_patched"] is True
    assert boltz2_model._distogram is orig_b2_dgram
    assert boltz2_dm.denoise is orig_b2_dn
    assert boltz2_dm.diffusion_transformer_layer is orig_b2_ly
