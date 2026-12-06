"""CPU end-to-end tests combining ResidualPairStream trunk and packed diffusion across AF3, Boltz-2, and OpenFold3."""

from __future__ import annotations

import pytest
import torch

from src.models.af3 import OfficialAF3Config, PrecisionPolicy
from src.models.af3 import diffusion as af3_dh
from src.models.af3.model import Model as AF3Model
from src.models.boltz2 import diffusion as boltz2_dm
from src.models.boltz2 import model as boltz2_model
from src.models.openfold3 import diffusion as of3_dh
from src.models.openfold3 import model as openfold3_model
from src.models.openfold3.trunk import Draws as OF3Draws
from src.runtime.packed_logits import DYNAMIC_3D_FORMATS, PACKED_LOGIT_FORMATS
from src.runtime.policy import FastPolicy
from tests.helpers.af3_stand_ins import synthetic_model_batch
from tests.helpers.boltz2_batch import SMALL_CONFIG as BOLTZ2_SMALL_CONFIG
from tests.helpers.boltz2_batch import small_params as boltz2_small_params
from tests.helpers.boltz2_batch import tiny_batch as boltz2_tiny_batch
from tests.ports.models.openfold3.synthetic import fold_batch as of3_fold_batch
from tests.ports.models.openfold3.synthetic import reduced_params as of3_reduced_params


def _assert_e2e_packed_telemetry(telemetry: dict, packed_cache: str) -> None:
    assert telemetry["fmt"] == packed_cache
    assert telemetry["steps_total"] == 5
    if packed_cache == "u2max-3d-tiered":
        # Tiny smoke batches have NT=1, so |tq - tk| <= 1 stays GPU-resident with zero sparse H2D streaming.
        assert telemetry["local_band_tiles"] == 1
        assert telemetry["local_band_nbytes"] > 0
        assert telemetry["tier_counts"] is not None and telemetry["tier_counts"]["total"] > 0
        assert telemetry["steps_with_res"] == 0
        assert telemetry["pcie_h2d_bytes"] == 0
    elif packed_cache in DYNAMIC_3D_FORMATS:
        assert telemetry["steps_with_res"] >= 1


@pytest.mark.parametrize("packed_cache", PACKED_LOGIT_FORMATS)
def test_af3_resfold_e2e_cpu(random_af3_params, packed_cache):
    batch, _ = synthetic_model_batch(seed=10)
    config = OfficialAF3Config(num_msa=4)
    policy = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=16, trimul_band_rows=16)
    res = AF3Model(
        random_af3_params,
        config,
        PrecisionPolicy("official"),
        fast_policy=policy,
        residual_pair_format="mxfp8_i4lo",
    )
    telemetry: dict = {}
    out = res(
        batch,
        num_recycles=0,
        sampling={
            "num_steps": 5,
            "num_samples": 1,
            "attention_backend": "torch",
            "token_bias_projection": "triton",
            "band_rows": 16,
            "packed_cache": packed_cache,
            "packed_r_cut": 25.0,
            "packed_sigma_cut": af3_dh.SIGMA_DATA,
            "packed_telemetry_out": telemetry,
        },
        generator=torch.Generator().manual_seed(11),
    )
    assert out["diffusion_samples"]["atom_positions"].isfinite().all()
    assert out["predicted_lddt"].isfinite().all()
    _assert_e2e_packed_telemetry(telemetry, packed_cache)


def _assert_e2e_packed_telemetry(telemetry: dict, packed_cache: str) -> None:
    assert telemetry["fmt"] == packed_cache
    assert telemetry["steps_total"] == 5
    if packed_cache == "u2max-3d-tiered":
        # Tiny smoke batches have NT=1, so |tq - tk| <= 1 stays GPU-resident with zero sparse H2D streaming.
        assert telemetry["local_band_tiles"] == 1
        assert telemetry["local_band_nbytes"] > 0
        assert telemetry["tier_counts"] is not None and telemetry["tier_counts"]["total"] > 0
        assert telemetry["steps_with_res"] == 0
        assert telemetry["pcie_h2d_bytes"] == 0
    elif packed_cache in DYNAMIC_3D_FORMATS:
        assert telemetry["steps_with_res"] >= 1


@pytest.mark.parametrize("packed_cache", PACKED_LOGIT_FORMATS)
def test_boltz2_resfold_e2e_cpu(packed_cache):
    params = boltz2_small_params()
    feats = boltz2_tiny_batch(tokens=6)
    precision = boltz2_model.Boltz2Precision("native", "torch", band_rows=16)
    msa_indices = boltz2_model.msa_indices_for_passes(feats, 1, torch.Generator().manual_seed(0))
    telemetry: dict = {}
    out = boltz2_model.fold(
        params,
        feats,
        recycling_steps=0,
        sampling_steps=5,
        samples=1,
        msa_indices=msa_indices,
        draws=boltz2_dm.SamplerDraws(generator=torch.Generator().manual_seed(3)),
        precision=precision,
        config=BOLTZ2_SMALL_CONFIG,
        residual_pair_format="mxfp8_i4lo",
        packed_cache=packed_cache,
        packed_r_cut=25.0,
        packed_telemetry_out=telemetry,
    )
    for t in (out["sample_atom_coords"], out["pdistogram"], out["confidence_score"]):
        assert t.isfinite().all()
    _assert_e2e_packed_telemetry(telemetry, packed_cache)


def _assert_e2e_packed_telemetry(telemetry: dict, packed_cache: str) -> None:
    assert telemetry["fmt"] == packed_cache
    assert telemetry["steps_total"] == 5
    if packed_cache == "u2max-3d-tiered":
        # Tiny smoke batches have NT=1, so |tq - tk| <= 1 stays GPU-resident with zero sparse H2D streaming.
        assert telemetry["local_band_tiles"] == 1
        assert telemetry["local_band_nbytes"] > 0
        assert telemetry["tier_counts"] is not None and telemetry["tier_counts"]["total"] > 0
        assert telemetry["steps_with_res"] == 0
        assert telemetry["pcie_h2d_bytes"] == 0
    elif packed_cache in DYNAMIC_3D_FORMATS:
        assert telemetry["steps_with_res"] >= 1


@pytest.mark.parametrize("packed_cache", PACKED_LOGIT_FORMATS)
def test_openfold3_resfold_e2e_cpu(packed_cache):
    params = of3_reduced_params(blocks=2)
    batch = of3_fold_batch(12, varied=True)
    policy = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=16, trimul_band_rows=16)
    telemetry: dict = {}
    out = openfold3_model.fold(
        params,
        batch,
        policy=policy,
        num_recycles=0,
        num_samples=1,
        steps=5,
        draws=OF3Draws(generator=torch.Generator().manual_seed(4)),
        heads=True,
        residual_pair_format="mxfp8_i4lo",
        packed_cache=packed_cache,
        packed_r_cut=25.0,
        packed_telemetry_out=telemetry,
    )
    for t in (out["atom_positions_predicted"], out["distogram_logits"], out["plddt_logits"]):
        assert t.isfinite().all()
    _assert_e2e_packed_telemetry(telemetry, packed_cache)


def test_boltz2_resfold_tiered_streams_off_band_residuals_cpu():
    params = boltz2_small_params()
    feats = boltz2_tiny_batch(tokens=36, atoms_per_token=3, msa_rows=2)
    precision = boltz2_model.Boltz2Precision("native", "torch", band_rows=16)
    msa_indices = boltz2_model.msa_indices_for_passes(feats, 1, torch.Generator().manual_seed(0))
    telemetry: dict = {}
    out = boltz2_model.fold(
        params,
        feats,
        recycling_steps=0,
        sampling_steps=5,
        samples=1,
        msa_indices=msa_indices,
        draws=boltz2_dm.SamplerDraws(generator=torch.Generator().manual_seed(3)),
        precision=precision,
        config=BOLTZ2_SMALL_CONFIG,
        residual_pair_format="mxfp8_i4lo",
        packed_cache="u2max-3d-tiered",
        packed_r_cut=1e6,
        packed_telemetry_out=telemetry,
    )
    assert out["sample_atom_coords"].isfinite().all()
    assert telemetry["fmt"] == "u2max-3d-tiered"
    assert telemetry["local_band_tiles"] == 1
    assert telemetry["local_band_nbytes"] > 0
    assert telemetry["steps_with_res"] >= 1
    assert telemetry["pcie_h2d_bytes"] > 0


def test_boltz2_and_openfold3_packed_cache_refusals():
    b2_params = boltz2_small_params()
    b2_feats = boltz2_tiny_batch(tokens=18)
    with pytest.raises(ValueError, match="packed_cache"):
        boltz2_model.fold(
            b2_params,
            b2_feats,
            recycling_steps=0,
            sampling_steps=2,
            samples=1,
            precision=boltz2_model.Boltz2Precision("native", "torch", band_rows=16),
            config=BOLTZ2_SMALL_CONFIG,
            packed_cache="fp4",
        )
    with pytest.raises(ValueError, match="mode='store'"):
        boltz2_model.fold(
            b2_params,
            b2_feats,
            recycling_steps=0,
            sampling_steps=2,
            samples=1,
            mode="recompute",
            precision=boltz2_model.Boltz2Precision("native", "torch", band_rows=16),
            config=BOLTZ2_SMALL_CONFIG,
            packed_cache="u2max-3d-tiered",
        )
    with pytest.raises(ValueError, match="multiple of 16"):
        boltz2_model.fold(
            b2_params,
            b2_feats,
            recycling_steps=0,
            sampling_steps=2,
            samples=1,
            precision=boltz2_model.Boltz2Precision("native", "torch", band_rows=5),
            config=BOLTZ2_SMALL_CONFIG,
            packed_cache="u2max-3d-res",
        )

    of3_params = of3_reduced_params(blocks=2)
    of3_batch = of3_fold_batch(18, varied=False)
    with pytest.raises(ValueError, match="mode='store'"):
        openfold3_model.fold(
            of3_params,
            of3_batch,
            policy=FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=16, trimul_band_rows=16),
            mode="recompute",
            num_recycles=0,
            num_samples=1,
            steps=2,
            heads=False,
            packed_cache="int4",
        )
    with pytest.raises(ValueError, match="multiple of 16"):
        openfold3_model.fold(
            of3_params,
            of3_batch,
            policy=FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=5, trimul_band_rows=5),
            mode="store",
            num_recycles=0,
            num_samples=1,
            steps=2,
            heads=False,
            packed_cache="u2max-3d-tiered",
        )
    assert of3_dh.DiffusionCache is not None


@pytest.mark.parametrize("raise_midway", [False, True])
def test_boltz2_and_of3_close_diffusion_bias_generators(monkeypatch, raise_midway):
    from types import SimpleNamespace

    from src.models.boltz2 import diffusion as b2_diff
    from src.models.openfold3 import atom_attention as of3_atom

    class _SentinelError(RuntimeError):
        pass

    def _make_gen(counter: list[int]):
        try:
            yield 0
            yield 1
            yield 2
        finally:
            counter[0] += 1

    calls = 0

    def _b2_layer(_p, a, *_args, **_kwargs):
        nonlocal calls
        calls += 1
        if raise_midway and calls == 2:
            raise _SentinelError("boom")
        return a

    monkeypatch.setattr(b2_diff, "diffusion_transformer_layer", _b2_layer)
    b2_closed = [0]
    b2_p = SimpleNamespace(child=lambda *_args: None)
    b2_cond = SimpleNamespace(fold=SimpleNamespace(num_layers=2), num_heads=1, backend="torch")
    if raise_midway:
        with pytest.raises(_SentinelError):
            b2_diff.token_transformer(
                b2_p, torch.zeros(1), None, b2_cond, None, multiplicity=1, packed_logit_blocks=_make_gen(b2_closed)
            )
    else:
        b2_diff.token_transformer(
            b2_p, torch.zeros(1), None, b2_cond, None, multiplicity=1, packed_logit_blocks=_make_gen(b2_closed)
        )
    assert b2_closed == [1]

    class _Scope:
        def count(self, _name):
            return 2

        def child(self, _name):
            return self

        def has(self, _name):
            return False

        def get(self, _name):
            return torch.zeros(1)

    of3_calls = 0

    def _of3_attn(_p, a, *_args, **_kwargs):
        nonlocal of3_calls
        of3_calls += 1
        if raise_midway and of3_calls == 2:
            raise _SentinelError("boom")
        return a

    monkeypatch.setattr(of3_atom, "token_attention", _of3_attn)
    monkeypatch.setattr(of3_atom, "conditioned_transition", lambda _p, a, _s, _m: a)
    of3_closed = [0]
    if raise_midway:
        with pytest.raises(_SentinelError):
            of3_atom.diffusion_transformer(_Scope(), torch.zeros(1), None, None, None, biases=_make_gen(of3_closed))
    else:
        of3_atom.diffusion_transformer(_Scope(), torch.zeros(1), None, None, None, biases=_make_gen(of3_closed))
    assert of3_closed == [1]


def test_af3_ptm_iptm_slices_interface_square_and_rejects_unpacked_host_int4(monkeypatch):
    from types import SimpleNamespace

    from src.models.af3 import heads as af3_heads

    n, n_pad = 4, 8
    g_pae = torch.full((n_pad, n_pad), 1.0e9, dtype=torch.float32)
    i_pae = torch.full((n_pad, n_pad), float("nan"), dtype=torch.float32)
    g_pae[:n, :n] = 0.8
    i_pae[:n, :n] = 0.6
    asym = torch.tensor([0, 0, 1, 1, 2, 2, 2, 2])
    frames = torch.tensor([True, True, True, True, False, False, False, False])

    seen_shapes: list[tuple[int, ...]] = []
    orig = af3_heads.chain_pairwise_predicted_tm_scores

    def _spy(tm_iface, pair_mask, asym_id):
        seen_shapes.append(tuple(tm_iface.shape))
        return orig(tm_iface, pair_mask, asym_id)

    monkeypatch.setattr(af3_heads, "chain_pairwise_predicted_tm_scores", _spy)
    out = af3_heads.ptm_iptm(g_pae, i_pae, asym, frames, n)
    ref = af3_heads.ptm_iptm(g_pae[:n, :n], i_pae[:n, :n], asym[:n], frames[:n], n)
    assert seen_shapes == [(n, n), (n, n)]
    for k in ("ptm", "iptm", "ptm_iptm_average", "chain_pair_iptm"):
        assert torch.equal(out[k], ref[k]) and out[k].isfinite().all()

    monkeypatch.setattr(af3_dh, "single_conditioning", lambda *a, **kw: None)
    monkeypatch.setattr(af3_dh, "_ln", lambda *_a, **_kw: torch.zeros((1, 2)))
    monkeypatch.setattr(af3_dh, "_linear", lambda *_a, **_kw: torch.zeros((1, 2)))
    monkeypatch.setattr(
        af3_dh,
        "atom_cross_att_encoder",
        lambda *a, **kw: SimpleNamespace(token_act=torch.zeros((1, 2))),
    )
    static = af3_dh.DiffusionStatic(
        pair_cond=torch.zeros(1),
        atoms=None,
        token_logits_packed=SimpleNamespace(fmt="int4", bases_on_host=True, bases=[torch.zeros(1)]),
    )
    batch = {"seq_mask": torch.ones(1), "pred_dense_atom_mask": torch.ones((1, 1))}
    with pytest.raises(ValueError, match="host_bases=True requires packed_logit_blocks"):
        af3_dh.diffusion_head(
            None,
            torch.zeros((1, 1, 3)),
            1.0,
            batch,
            {"single": torch.zeros(1), "target_feat": torch.zeros(1)},
            static=static,
        )
