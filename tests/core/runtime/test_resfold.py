"""Unit tests for ``ResFoldConfig``, ``BandStream`` decoupling, and ``resfold_fold`` entrypoints."""

from __future__ import annotations

import pytest
import torch

from src.models import registry
from src.models.af3 import OfficialAF3Config
from src.models.boltz2 import diffusion as boltz2_dm
from src.models.boltz2 import model as boltz2_model
from src.models.openfold3.trunk import Draws as OF3Draws
from src.runtime.pair_stream import PairStream
from src.runtime.resfold import BandStream, ResFoldConfig
from src.runtime.residual_pair_stream import ResidualPairStream
from tests.helpers.af3_stand_ins import synthetic_model_batch
from tests.helpers.boltz2_batch import SMALL_CONFIG as BOLTZ2_SMALL_CONFIG
from tests.helpers.boltz2_batch import small_params as boltz2_small_params
from tests.helpers.boltz2_batch import tiny_batch as boltz2_tiny_batch
from tests.ports.models.openfold3.synthetic import fold_batch as of3_fold_batch
from tests.ports.models.openfold3.synthetic import reduced_params as of3_reduced_params


def test_resfold_config_validation_and_cute_refusal():
    cfg = ResFoldConfig()
    policy = cfg.fast_policy(dtype=torch.bfloat16)
    assert policy.backend == "triton"
    assert policy.dtype == torch.bfloat16

    cute_cfg = ResFoldConfig(backend="cute")
    with pytest.raises(NotImplementedError, match="CUTLASS CuTe"):
        cute_cfg.fast_policy()

    with pytest.raises(ValueError, match="residual_pair_format"):
        ResFoldConfig(residual_pair_format="unknown")
    with pytest.raises(ValueError, match="packed_cache"):
        ResFoldConfig(packed_cache="unknown")
    with pytest.raises(ValueError, match="backend"):
        ResFoldConfig(backend="cutlass")
    with pytest.raises(ValueError, match="band_rows"):
        ResFoldConfig(band_rows=0)
    with pytest.raises(ValueError, match="trimul_band_rows"):
        ResFoldConfig(trimul_band_rows=-1)
    with pytest.raises(ValueError, match="r_cut"):
        ResFoldConfig(r_cut=0.0)
    with pytest.raises(ValueError, match="sigma_cut"):
        ResFoldConfig(sigma_cut=-0.5)
    with pytest.raises(ValueError, match="res_keep_frac"):
        ResFoldConfig(res_keep_frac=1.5)
    with pytest.raises(ValueError, match="tier_int4_frac"):
        ResFoldConfig(tier_int4_frac=0.7, tier_u2_3d_frac=0.5)


def test_residual_pair_stream_implements_band_stream_without_pair_stream():
    assert issubclass(ResidualPairStream, BandStream)
    assert issubclass(PairStream, BandStream)
    assert not issubclass(ResidualPairStream, PairStream)

    stream = ResidualPairStream(16, torch.device("cpu"), 16, fmt="mxfp8_i4lo", backend="torch")
    try:
        assert isinstance(stream, BandStream)
        assert not isinstance(stream, PairStream)
    finally:
        stream.close()


def test_resfold_fold_entry_smoke_all_models_cpu(random_af3_params):
    cfg = ResFoldConfig(
        residual_pair_format="mxfp8_i4lo",
        packed_cache="u2max-3d-tiered",
        r_cut=25.0,
        band_rows=16,
        trimul_band_rows=16,
        backend="torch",
    )

    af3_entry = registry.entry("af3")
    af3_batch, _ = synthetic_model_batch(seed=10)
    af3_telemetry: dict = {}
    af3_out = af3_entry.resfold_fold(
        random_af3_params,
        af3_batch,
        cfg,
        config=OfficialAF3Config(num_msa=4),
        num_recycles=0,
        num_samples=1,
        steps=3,
        generator=torch.Generator().manual_seed(11),
        packed_telemetry_out=af3_telemetry,
    )
    assert af3_out["diffusion_samples"]["atom_positions"].isfinite().all()
    assert af3_out["predicted_lddt"].isfinite().all()
    assert af3_telemetry["fmt"] == "u2max-3d-tiered"
    assert af3_telemetry["steps_total"] == 3

    b2_entry = registry.entry("boltz2")
    b2_feats = boltz2_tiny_batch(tokens=6)
    b2_telemetry: dict = {}
    b2_out = b2_entry.resfold_fold(
        boltz2_small_params(),
        b2_feats,
        cfg,
        config=BOLTZ2_SMALL_CONFIG,
        recycling_steps=0,
        sampling_steps=3,
        samples=1,
        msa_indices=boltz2_model.msa_indices_for_passes(b2_feats, 1, torch.Generator().manual_seed(0)),
        draws=boltz2_dm.SamplerDraws(generator=torch.Generator().manual_seed(3)),
        packed_telemetry_out=b2_telemetry,
    )
    assert b2_out["sample_atom_coords"].isfinite().all()
    assert b2_out["confidence_score"].isfinite().all()
    assert b2_telemetry["fmt"] == "u2max-3d-tiered"
    assert b2_telemetry["steps_total"] == 3

    of3_entry = registry.entry("openfold3")
    of3_telemetry: dict = {}
    of3_out = of3_entry.resfold_fold(
        of3_reduced_params(blocks=2),
        of3_fold_batch(12, varied=True),
        cfg,
        num_recycles=0,
        num_samples=1,
        steps=3,
        draws=OF3Draws(generator=torch.Generator().manual_seed(4)),
        heads=True,
        packed_telemetry_out=of3_telemetry,
    )
    assert of3_out["atom_positions_predicted"].isfinite().all()
    assert of3_out["plddt_logits"].isfinite().all()
    assert of3_telemetry["fmt"] == "u2max-3d-tiered"
    assert of3_telemetry["steps_total"] == 3
