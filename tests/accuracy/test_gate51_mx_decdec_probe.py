"""Unit tests for Gate 51 3D-Geometry & Noise-Scale MX-DecDEC Diffusion L probe."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from benchmarks.accuracy import gate51_mx_decdec_diff_probe as g51
from src.models.af3.diffusion import DiffusionStatic, noise_levels


def test_quant_block_decdec_split_reduces_error_and_respects_padding():
    g = torch.Generator().manual_seed(5101)
    # Non-multiple-of-32 tail length with huge garbage in masked rows/cols
    h, n, n_valid = 4, 70, 58
    logits = torch.randn((h, n, n), generator=g, dtype=torch.bfloat16) * 2.5
    seq_mask = torch.arange(n) < n_valid
    valid_2d = seq_mask[:, None] & seq_mask[None, :]
    logits_dirty = logits.clone()
    logits_dirty[:, ~valid_2d] = 5000.0  # must never distort valid-token group scales

    ref_valid = logits.float()[:, valid_2d]
    denom = float(ref_valid.norm().item())

    for base_fmt, res_fmt in (
        ("nvfp4_1x16", "int4_1x32"),
        ("mxfp4_1x32", "int4_1x32"),
        ("int4_1x32", "int4_1x32"),
        ("sym_s8_a0", "anti_int8_1x32"),
        ("sym_s8_a0", "anti_int4_1x32"),
    ):
        b_clean, r_clean = g51.quant_block_decdec_split(logits, valid_2d, base_fmt=base_fmt, res_fmt=res_fmt)
        b_dirty, r_dirty = g51.quant_block_decdec_split(logits_dirty, valid_2d, base_fmt=base_fmt, res_fmt=res_fmt)
        assert r_clean is not None and r_dirty is not None
        assert b_clean.dtype == torch.bfloat16 and r_clean.dtype == torch.bfloat16
        assert torch.isfinite(b_clean).all() and torch.isfinite(r_clean).all()

        # Padding garbage must not affect valid-token base or restored logits
        assert torch.equal(b_clean[:, valid_2d], b_dirty[:, valid_2d]), f"padding leaked into {base_fmt} base"
        assert torch.equal(r_clean[:, valid_2d], r_dirty[:, valid_2d]), f"padding leaked into {base_fmt}+{res_fmt}"

        err_base = float((b_clean.float()[:, valid_2d] - ref_valid).norm().item()) / denom
        err_rest = float((r_clean.float()[:, valid_2d] - ref_valid).norm().item()) / denom
        assert err_rest < err_base * 0.4, f"{base_fmt}+{res_fmt} residual did not cut error: {err_base} -> {err_rest}"

        # None residual returns (base, None)
        b_only, r_none = g51.quant_block_decdec_split(logits, valid_2d, base_fmt=base_fmt, res_fmt="none")
        assert r_none is None and torch.equal(b_only, b_clean)


def test_sym_s8_upper_triangle_exact_parity_invariants():
    g = torch.Generator().manual_seed(5102)
    h, n = 4, 48
    x = torch.randn((h, n, n), generator=g, dtype=torch.float32) * 3.0
    v2 = torch.ones((n, n), dtype=torch.bool)
    # Exact FP32 parity invariants on _quant_upper_symmetric
    sq32, rest32 = g51._quant_upper_symmetric(x, v2, sym_bits=8, anti_bits=8)
    assert rest32 is not None
    assert torch.equal(sq32, sq32.transpose(-1, -2))
    aq32 = rest32 - sq32
    assert torch.allclose(aq32, -aq32.transpose(-1, -2), atol=1e-5)
    assert torch.all(torch.diagonal(aq32, dim1=-2, dim2=-1) == 0.0)

    # BF16 public split stays symmetric on base and antisymmetric within BF16 rounding (1 ULP)
    sq, restored = g51.quant_block_decdec_split(x.to(torch.bfloat16), v2, base_fmt="sym_s8_a0", res_fmt="anti_int8_1x32")
    assert restored is not None
    assert torch.equal(sq, sq.transpose(-1, -2))
    aq = restored.float() - sq.float()
    assert torch.allclose(aq, -aq.transpose(-1, -2), rtol=0.02, atol=0.1)
    assert torch.all(torch.diagonal(aq, dim1=-2, dim2=-1) == 0.0)


def test_3d_contact_tile_mask_rigid_invariance_monotonicity_and_padding():
    g = torch.Generator().manual_seed(5103)
    n, n_valid, a = 80, 68, 24
    # Two distant spatial domains: tokens 0..33 near origin, tokens 34..67 shifted by +80 A
    pos = torch.zeros((n, a, 3), dtype=torch.float32)
    pos[:34] = torch.randn((34, a, 3), generator=g) * 2.0
    pos[34:68] = torch.randn((34, a, 3), generator=g) * 2.0 + torch.tensor([80.0, 0.0, 0.0])
    # Put padding tokens right at the origin (distance 0!) to confirm padding never triggers contacts
    pos[68:] = 0.0
    atom_mask = torch.zeros((n, a), dtype=torch.float32)
    atom_mask[:68, :6] = 1.0
    seq_mask = torch.arange(n) < n_valid

    centroids, tok_valid = g51.token_centroids_3d(pos, atom_mask, seq_mask)
    assert int(tok_valid.sum().item()) == n_valid

    m12 = g51.compute_3d_contact_tile_mask(centroids, tok_valid, r_cut=12.0, tile_size=32)
    m24 = g51.compute_3d_contact_tile_mask(centroids, tok_valid, r_cut=24.0, tile_size=32)
    m100 = g51.compute_3d_contact_tile_mask(centroids, tok_valid, r_cut=100.0, tile_size=32)

    # Exact monotonicity in r_cut and exact symmetry
    assert torch.all(m12 <= m24) and torch.all(m24 <= m100)
    assert torch.equal(m12, m12.T) and torch.equal(m24, m24.T)
    # Distant domain cross-tile (tile 0 vs tile 1/2) must be False at r_cut=16 A, True at r_cut=100 A
    assert not bool(m24[0, 2])
    assert bool(m100[0, 2])

    # Rigid-body rotation + translation must produce IDENTICAL tile mask
    q_mat, _ = torch.linalg.qr(torch.randn((3, 3), generator=g))
    if torch.det(q_mat) < 0:
        q_mat[:, 0] *= -1.0
    shift = torch.tensor([123.4, -56.7, 89.0])
    pos_rot = pos @ q_mat + shift
    c_rot, tv_rot = g51.token_centroids_3d(pos_rot, atom_mask, seq_mask)
    m24_rot = g51.compute_3d_contact_tile_mask(c_rot, tv_rot, r_cut=24.0, tile_size=32)
    assert torch.equal(m24, m24_rot)

    # Batched-sample (S, N, A, 3) takes union of contacts across samples
    pos_s2 = torch.stack([pos, pos.clone()], dim=0)
    pos_s2[1, 34:68] -= torch.tensor([78.0, 0.0, 0.0])  # sample 1 brings domains into contact
    c_b, tv_b = g51.token_centroids_3d(pos_s2, atom_mask, seq_mask)
    m16_b = g51.compute_3d_contact_tile_mask(c_b, tv_b, r_cut=16.0, tile_size=32)
    assert bool(m16_b[0, 2]), "batched sample contact union should activate tile (0, 2)"

    # All-padding tile (tokens 64..79 when n_valid=64) must remain False even when padding sits at origin
    seq_mask_64 = torch.arange(n) < 64
    atom_mask_64 = atom_mask.clone()
    atom_mask_64[64:] = 0.0
    c_64, tv_64 = g51.token_centroids_3d(pos, atom_mask_64, seq_mask_64)
    m100_64 = g51.compute_3d_contact_tile_mask(c_64, tv_64, r_cut=100.0, tile_size=32)
    assert not bool(m100_64[2, :].any()) and not bool(m100_64[:, 2].any())


def test_equal_budget_selectors_match_exact_tile_count():
    n, n_valid = 100, 90
    seq_mask = torch.arange(n) < n_valid
    v2 = seq_mask[:, None] & seq_mask[None, :]
    vt = g51.valid_tile_grid(v2, tile_size=32)
    n_valid_tiles = int(vt.sum().item())
    assert n_valid_tiles == 9  # 3x3 valid tiles (tokens 0..89 span tiles 0,1,2; tile 3 is all padding)

    g = torch.Generator().manual_seed(5104)
    scores = torch.rand(vt.shape, generator=g)
    target_frac = 0.34
    expected_k = int(round(target_frac * n_valid_tiles))

    m_mag = g51.select_topk_tiles(scores, vt, target_frac)
    m_seq = g51.select_seq_diag_tiles(vt, target_frac)
    m_rnd = g51.select_random_tiles(vt, target_frac, seed=42)

    for m in (m_mag, m_seq, m_rnd):
        assert int(m.sum().item()) == expected_k
        assert torch.all(m <= vt)  # never selects an all-padding tile
    # Diagonal selector must include main diagonal tiles first
    assert bool(m_seq[0, 0]) and bool(m_seq[1, 1]) and bool(m_seq[2, 2])


def test_patch_diffusion_decdec_streams_blocks_and_tracks_exact_step_counts():
    from src.models.af3 import diffusion as af3_diff

    g = torch.Generator().manual_seed(5105)
    n, n_valid, num_head, num_blocks = 64, 56, 4, 4
    seq_mask = torch.arange(n) < n_valid
    v2 = seq_mask[:, None] & seq_mask[None, :]
    raw_logits = [torch.randn((num_blocks, num_head, n, n), generator=g, dtype=torch.float32) * 2.0]
    fake_static = DiffusionStatic(pair_cond=None, atoms=None, token_pair_logits=raw_logits)  # type: ignore[arg-type]

    arm = g51.GATE51_ARMS["decdec_nvfp4_s16_3d_r16"]
    dec_cache = g51.prepare_decdec_cache(raw_logits, v2, arm)
    assert dec_cache["level2_restored_rel_l2"] < dec_cache["level2_base_rel_l2"]

    observed_blocks: list[tuple[float, list[torch.Tensor]]] = []
    orig_head = af3_diff.diffusion_head
    orig_dtrans = af3_diff.diffusion_transformer

    def fake_dtrans(p, act, mask, single_cond, pair_cond, **kwargs):
        blks = list(kwargs["pair_logit_blocks"])
        assert kwargs["pair_logits"] is None
        assert len(blks) == num_blocks
        observed_blocks.append((float(act[0, 0].item()), [b[2] for b in blks]))
        return act

    def fake_head(p, positions_noisy, noise_level, batch, embeddings, **kwargs):
        act = torch.full((n, 8), float(noise_level), dtype=torch.float32)
        af3_diff.diffusion_transformer(
            p, act, seq_mask.float(), act, None, pair_logits=kwargs["static"].token_pair_logits, num_head=num_head
        )
        return positions_noisy * 0.5  # denoised output cached for next step

    af3_diff.diffusion_head = fake_head
    af3_diff.diffusion_transformer = fake_dtrans
    try:
        telemetry: dict = {}
        atom_mask = torch.zeros((n, 4), dtype=torch.float32)
        atom_mask[:n_valid, 0] = 1.0
        batch = {"pred_dense_atom_mask": atom_mask}
        pos = torch.zeros((n, 4, 3), dtype=torch.float32)
        pos[32:n_valid] = torch.tensor([50.0, 0.0, 0.0])  # tile 0 vs tile 1 separated by 50 A (25 A after *0.5)

        lv = noise_levels(200)
        with g51.patch_diffusion_decdec(
            arm=arm,
            cached_static=fake_static,
            decdec_cache=dec_cache,
            valid_2d=v2,
            seq_mask=seq_mask,
            num_samples=1,
            matched_frac=None,
            rand_seed=123,
            telemetry=telemetry,
        ):
            for s in range(200):
                nxt, prev = float(lv[s + 1]), float(lv[s])
                t_hat = prev * (1.8 if nxt > 1.0 else 1.0)
                af3_diff.diffusion_head(None, pos, t_hat, batch, {}, static=fake_static)
    finally:
        af3_diff.diffusion_head = orig_head
        af3_diff.diffusion_transformer = orig_dtrans

    # Exact AF3 noise-schedule split at t_hat <= 16.0 A: 132 high-noise (0% PCIe) + 68 low-noise
    assert telemetry["high_sigma_calls"] == 132
    assert telemetry["low_sigma_calls"] == 68
    # Two distant 32x32 tiles -> only 2 of 4 tiles (diagonal tiles (0,0) and (1,1)) are < 16 A -> 50%
    assert math.isclose(telemetry["low_sigma_tile_frac_mean"], 0.5, abs_tol=1e-4)
    # Effective PCIe vs BF16: (68/200) * 0.5 * (4.5 / 16.0) * 100 = 4.781%
    expected_pcie = round(100.0 * (68 / 200) * 0.5 * (4.5 / 16.0), 3)
    assert math.isclose(telemetry["eff_pcie_vs_bf16_pct"], expected_pcie, abs_tol=1e-3)
    # High-noise call used exact L_base without modification
    assert torch.equal(observed_blocks[0][1][0], dec_cache["base_blocks"][0])
    # Low-noise call used restored values on diagonal tile (0,0) and base values on far tile (0,1)
    low_blk0 = observed_blocks[-1][1][0]
    assert torch.equal(low_blk0[:, :32, :32], dec_cache["restored_blocks"][0][:, :32, :32])
    assert torch.equal(low_blk0[:, :32, 32:n_valid], dec_cache["base_blocks"][0][:, :32, 32:n_valid])


def test_cached_trunk_rng_matches_direct_model_call():
    """Cached trunk + restored RNG state produces exact bit-identical draws to sequential trunk->diffusion."""
    class _StubModel:
        def __init__(self):
            self.diffusion_scope = None
            self.fast_policy = None
            self.trunk_ops = type("Ops", (), {"copy": type("C", (), {"depth": lambda self, k: 2})()})()

        def atom_gathers(self, batch):
            return None

        def run_trunk(self, batch, *, num_recycles, generator, gathers):
            trunk_draw = torch.randn((4, 4), generator=generator)
            return {"single": trunk_draw, "pair": trunk_draw.clone()}

        def distogram_head(self, batch, embeddings, *, return_distogram=False):
            return {"logits": embeddings["pair"] * 2.0}

        def sample_diffusion(self, batch, embeddings, *, generator, **kwargs):
            return {"atom_positions": torch.randn((2, 4, 3), generator=generator) + embeddings["single"][None, :, :3]}

        def confidence_heads(self, batch, embeddings, atom_positions):
            return {"plddt": atom_positions.sum(dim=-1)}

        def confidence_scores(self, batch, confidence):
            return {"ranking_confidence": confidence["plddt"].mean(dim=-1)}

    from src.models.af3 import diffusion as af3_diff

    orig_static = af3_diff.diffusion_static
    af3_diff.diffusion_static = lambda *a, **kw: DiffusionStatic(pair_cond=None, atoms=None, token_pair_logits=[])  # type: ignore[arg-type]
    try:
        stub = _StubModel()
        batch = {"seq_mask": torch.ones(4, dtype=torch.bool)}

        # Reference direct call
        g_ref = torch.Generator().manual_seed(77)
        emb_ref = stub.run_trunk(batch, num_recycles=1, generator=g_ref, gathers=None)
        pos_ref = stub.sample_diffusion(batch, emb_ref, generator=g_ref)["atom_positions"]

        # Cached trunk + two repeated arm calls must both match pos_ref bit-for-bit
        cache = g51.run_cached_trunk_once(stub, batch, num_recycles=1, seed=77)  # type: ignore[arg-type]
        out1 = g51.run_diffusion_and_heads_from_cache(stub, batch, cache, num_samples=2, num_steps=4, draws={})  # type: ignore[arg-type]
        out2 = g51.run_diffusion_and_heads_from_cache(stub, batch, cache, num_samples=2, num_steps=4, draws={})  # type: ignore[arg-type]
        assert torch.equal(out1["diffusion_samples"]["atom_positions"], pos_ref)
        assert torch.equal(out2["diffusion_samples"]["atom_positions"], pos_ref)
    finally:
        af3_diff.diffusion_static = orig_static


def test_gate51_cli_dry_run(tmp_path: Path):
    out_json = tmp_path / "g51_dry.json"
    rc = g51.main(["--mode", "dry-run", "--out-dir", str(tmp_path / "work"), "--out-json", str(out_json)])
    assert rc == 0
    blob = json.loads(out_json.read_text())
    assert blob["gate"] == "gate51_mx_decdec_diffusion_l"
    assert len(blob["arms"]) == len(g51.GATE51_ARMS)
    assert blob["dry"]["nvfp4_plus_int4_res_rel_l2"] < blob["dry"]["nvfp4_base_rel_l2"] * 0.4
