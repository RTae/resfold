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
    assert telemetry["fmt"] == packed_cache
    assert telemetry["steps_total"] == 5
    if packed_cache in DYNAMIC_3D_FORMATS:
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
    assert telemetry["fmt"] == packed_cache
    assert telemetry["steps_total"] == 5
    if packed_cache in DYNAMIC_3D_FORMATS:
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
    assert telemetry["fmt"] == packed_cache
    assert telemetry["steps_total"] == 5
    if packed_cache in DYNAMIC_3D_FORMATS:
        assert telemetry["steps_with_res"] >= 1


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
