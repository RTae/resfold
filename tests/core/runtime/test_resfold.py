"""Unit tests for ``ResFoldConfig``, ``BandStream`` decoupling, and ``resfold_fold`` entrypoints."""

from __future__ import annotations

import pytest
import torch

from src.kernels.triattn_cute import CHAMPION_PRESET
from src.models import registry
from src.models.af3 import OfficialAF3Config, PrecisionPolicy
from src.models.af3 import model as af3_model
from src.models.boltz2 import diffusion as boltz2_dm
from src.models.boltz2 import model as boltz2_model
from src.models.openfold3 import model as openfold3_model
from src.models.openfold3.trunk import Draws as OF3Draws
from src.runtime import resfold as resfold_mod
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
    with pytest.raises(RuntimeError, match="SM90"):
        cute_cfg.fast_policy()
    with pytest.raises(RuntimeError, match="SM90"):
        cute_cfg.check_cute_device("cpu")

    with pytest.raises(ValueError, match="residual_pair_format"):
        ResFoldConfig(residual_pair_format="unknown")
    with pytest.raises(ValueError, match="packed_cache"):
        ResFoldConfig(packed_cache="unknown")
    with pytest.raises(ValueError, match="backend"):
        ResFoldConfig(backend="cutlass")
    with pytest.raises(ValueError, match="pair_hi_placement"):
        ResFoldConfig(pair_hi_placement="nvme")
    with pytest.raises(ValueError, match="packed_bases"):
        ResFoldConfig(packed_bases="nvme")
    with pytest.raises(ValueError, match="trimul_tiles"):
        ResFoldConfig(trimul_tiles="maybe")
    with pytest.raises(ValueError, match="trimul_tile_a_budget_gib"):
        ResFoldConfig(trimul_tile_a_budget_gib=0.0)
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


def test_cute_device_check_and_fast_policy_mocked_capabilities(monkeypatch):
    cute_cfg = ResFoldConfig(backend="cute")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (8, 9))
    with pytest.raises(RuntimeError, match="SM90"):
        cute_cfg.check_cute_device("cuda:0")
    with pytest.raises(RuntimeError, match="SM90"):
        cute_cfg.fast_policy(device="cuda:0", allow_sm90_cute_fp16=False)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (9, 0))
    assert cute_cfg.check_cute_device("cuda:0") == CHAMPION_PRESET
    plan = cute_cfg.resolve_plan(32768, "cpu")
    policy = cute_cfg.fast_policy(device="cuda:0", plan=plan)
    assert policy.backend == "cute"
    assert policy.triangle_attention_cute == CHAMPION_PRESET
    assert policy.stream_pair_logits is True
    assert policy.trimul_tile_a_budget_gib == 12.0
    no_fp16_policy = cute_cfg.fast_policy(device="cuda:0", plan=plan, allow_sm90_cute_fp16=False)
    assert no_fp16_policy.backend == "cute"
    assert no_fp16_policy.triangle_attention_cute is None

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (12, 0))
    assert cute_cfg.check_cute_device("cuda:0") is None
    sm120_policy = cute_cfg.fast_policy(device="cuda:0", plan=plan)
    assert sm120_policy.backend == "cute"
    assert sm120_policy.triangle_attention_cute is None


def test_resolve_plan_auto_thresholds_and_overrides():
    cfg = ResFoldConfig()
    for n in (2048, 8192, 12288):
        p = cfg.resolve_plan(n, "cpu")
        assert p.pair_hi_on_host is False
        assert p.packed_bases_on_host is False
        assert p.trimul_tiles is False
        assert p.trimul_tile_a_budget_gib is None
        assert p.stream_pair_logits is False

    p16 = cfg.resolve_plan(16384, "cpu")
    assert p16.pair_hi_on_host is False
    assert p16.packed_bases_on_host is True
    assert p16.trimul_tiles is True
    assert p16.trimul_tile_a_budget_gib == 12.0
    assert p16.stream_pair_logits is True

    for n in (20480, 24576, 32768):
        p = cfg.resolve_plan(n, "cpu")
        assert p.pair_hi_on_host is True
        assert p.packed_bases_on_host is True
        assert p.trimul_tiles is True
        assert p.trimul_tile_a_budget_gib == 12.0
        assert p.stream_pair_logits is True

    ov = ResFoldConfig(
        pair_hi_placement="gpu",
        packed_bases="gpu",
        trimul_tiles="off",
        stream_pair_logits=False,
    ).resolve_plan(32768, "cpu")
    assert ov.pair_hi_on_host is False
    assert ov.packed_bases_on_host is False
    assert ov.trimul_tiles is False
    assert ov.trimul_tile_a_budget_gib is None
    assert ov.stream_pair_logits is False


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


def test_resfold_fold_host_mode_parity_all_models_cpu(random_af3_params):
    base_cfg = ResFoldConfig(
        residual_pair_format="mxfp8_i4lo",
        packed_cache="u2max-3d-tiered",
        r_cut=25.0,
        band_rows=16,
        trimul_band_rows=16,
        backend="torch",
        pair_hi_placement="gpu",
        packed_bases="gpu",
        trimul_tiles="off",
        stream_pair_logits=True,
    )
    host_cfg = ResFoldConfig(
        residual_pair_format="mxfp8_i4lo",
        packed_cache="u2max-3d-tiered",
        r_cut=25.0,
        band_rows=16,
        trimul_band_rows=16,
        backend="torch",
        pair_hi_placement="host",
        packed_bases="host",
        trimul_tiles="off",
        stream_pair_logits=True,
    )

    af3_entry = registry.entry("af3")
    af3_batch, _ = synthetic_model_batch(seed=14)
    af3_tel: dict = {}
    af3_want = af3_entry.resfold_fold(
        random_af3_params, af3_batch, base_cfg, config=OfficialAF3Config(num_msa=4),
        num_recycles=0, num_samples=1, steps=2, generator=torch.Generator().manual_seed(21),
    )
    af3_got = af3_entry.resfold_fold(
        random_af3_params, af3_batch, host_cfg, config=OfficialAF3Config(num_msa=4),
        num_recycles=0, num_samples=1, steps=2, generator=torch.Generator().manual_seed(21),
        packed_telemetry_out=af3_tel,
    )
    torch.testing.assert_close(
        af3_got["diffusion_samples"]["atom_positions"],
        af3_want["diffusion_samples"]["atom_positions"],
        atol=1e-4,
        rtol=1e-4,
    )
    assert af3_tel["gpu_base_nbytes"] == 0 and af3_tel["host_base_nbytes"] > 0

    b2_entry = registry.entry("boltz2")
    b2_feats = boltz2_tiny_batch(tokens=6)
    b2_params = boltz2_small_params()
    b2_msa = boltz2_model.msa_indices_for_passes(b2_feats, 1, torch.Generator().manual_seed(0))
    b2_tel: dict = {}
    b2_want = b2_entry.resfold_fold(
        b2_params, b2_feats, base_cfg, config=BOLTZ2_SMALL_CONFIG, recycling_steps=0, sampling_steps=2,
        samples=1, msa_indices=b2_msa, draws=boltz2_dm.SamplerDraws(generator=torch.Generator().manual_seed(5)),
    )
    b2_got = b2_entry.resfold_fold(
        b2_params, b2_feats, host_cfg, config=BOLTZ2_SMALL_CONFIG, recycling_steps=0, sampling_steps=2,
        samples=1, msa_indices=b2_msa, draws=boltz2_dm.SamplerDraws(generator=torch.Generator().manual_seed(5)),
        packed_telemetry_out=b2_tel,
    )
    torch.testing.assert_close(b2_got["sample_atom_coords"], b2_want["sample_atom_coords"], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(b2_got["confidence_score"], b2_want["confidence_score"], atol=1e-4, rtol=1e-4)
    assert b2_tel["gpu_base_nbytes"] == 0 and b2_tel["host_base_nbytes"] > 0

    of3_entry = registry.entry("openfold3")
    of3_params = of3_reduced_params(blocks=2)
    of3_batch = of3_fold_batch(12, varied=True)
    of3_tel: dict = {}
    of3_want = of3_entry.resfold_fold(
        of3_params, of3_batch, base_cfg, num_recycles=0, num_samples=1, steps=2,
        draws=OF3Draws(generator=torch.Generator().manual_seed(6)), heads=True,
    )
    of3_got = of3_entry.resfold_fold(
        of3_params, of3_batch, host_cfg, num_recycles=0, num_samples=1, steps=2,
        draws=OF3Draws(generator=torch.Generator().manual_seed(6)), heads=True, packed_telemetry_out=of3_tel,
    )
    torch.testing.assert_close(of3_got["atom_positions_predicted"], of3_want["atom_positions_predicted"], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(of3_got["plddt_logits"], of3_want["plddt_logits"], atol=1e-4, rtol=1e-4)
    assert of3_tel["gpu_base_nbytes"] == 0 and of3_tel["host_base_nbytes"] > 0

    policy_no_stream = ResFoldConfig(
        residual_pair_format="mxfp8_i4lo",
        read_only_hi_bypass=False,
        band_rows=16,
        trimul_band_rows=16,
        backend="torch",
        trimul_tiles="off",
        stream_pair_logits=False,
    ).fast_policy(dtype=torch.bfloat16)
    policy_stream = ResFoldConfig(
        residual_pair_format="mxfp8_i4lo",
        read_only_hi_bypass=False,
        band_rows=16,
        trimul_band_rows=16,
        backend="torch",
        trimul_tiles="off",
        stream_pair_logits=True,
    ).fast_policy(dtype=torch.bfloat16)
    m_no_stream = af3_model.Model(
        random_af3_params, OfficialAF3Config(num_msa=4), PrecisionPolicy("official"),
        fast_policy=policy_no_stream, offload_whole_trunk=True, offload_whole_chained=False,
        residual_pair_format="mxfp8_i4lo", residual_read_only_hi_bypass=False,
        residual_pair_backend="torch",
    )
    m_stream = af3_model.Model(
        random_af3_params, OfficialAF3Config(num_msa=4), PrecisionPolicy("official"),
        fast_policy=policy_stream, offload_whole_trunk=True, offload_whole_chained=False,
        residual_pair_format="mxfp8_i4lo", residual_read_only_hi_bypass=False,
        residual_pair_backend="torch",
    )
    emb_want = m_no_stream.run_trunk(af3_batch, num_recycles=0, generator=torch.Generator().manual_seed(21))
    emb_got = m_stream.run_trunk(af3_batch, num_recycles=0, generator=torch.Generator().manual_seed(21))
    try:
        torch.testing.assert_close(emb_got["single"], emb_want["single"], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(
            emb_got["pair"].to_dense(), emb_want["pair"].to_dense(), atol=1e-4, rtol=1e-4
        )
    finally:
        emb_want["pair"].close()
        emb_got["pair"].close()


def test_resfold_config_cute_device_check_and_policy_dispatch(monkeypatch):
    from src.kernels.triattn_cute import CHAMPION_PRESET

    cfg = ResFoldConfig(backend="cute")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (8, 9))
    with pytest.raises(RuntimeError, match="SM90"):
        cfg.check_cute_device("cuda:0")
    with pytest.raises(RuntimeError, match="SM90"):
        cfg.fast_policy(device="cuda:0")

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (9, 0))
    assert cfg.check_cute_device("cuda:0") == CHAMPION_PRESET
    p_sm90 = cfg.fast_policy(device="cuda:0")
    assert p_sm90.backend == "cute" and p_sm90.triangle_attention_cute == CHAMPION_PRESET

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (12, 0))
    assert cfg.check_cute_device("cuda:0") is None
    p_sm120 = cfg.fast_policy(device="cuda:0")
    assert p_sm120.backend == "cute" and p_sm120.triangle_attention_cute is None


def test_boltz2_and_openfold3_resfold_fold_clear_sm90_cute_fp16_preset(monkeypatch, random_af3_params):
    cfg = ResFoldConfig(backend="cute", band_rows=16, trimul_band_rows=16)
    monkeypatch.setattr(resfold_mod, "_check_cute_device", lambda dev: (9, 0))

    captured: dict[str, object] = {}

    def _capture_b2(*args, **kwargs):
        captured["boltz2"] = kwargs["policy"]
        return {}

    def _capture_of3(*args, **kwargs):
        captured["openfold3"] = kwargs["policy"]
        return {}

    class _CapturedAF3(Exception):
        pass

    def _capture_af3(self, *args, **kwargs):
        captured["af3"] = kwargs["fast_policy"]
        raise _CapturedAF3

    monkeypatch.setattr(boltz2_model, "_fold_body", _capture_b2)
    monkeypatch.setattr(openfold3_model, "_fold_body", _capture_of3)
    monkeypatch.setattr(af3_model.Model, "__init__", _capture_af3)

    boltz2_model.resfold_fold(
        boltz2_small_params(), boltz2_tiny_batch(tokens=6), cfg, config=BOLTZ2_SMALL_CONFIG,
    )
    openfold3_model.resfold_fold(of3_reduced_params(blocks=2), of3_fold_batch(12, varied=False), cfg)
    af3_batch, _ = synthetic_model_batch(seed=10)
    with pytest.raises(_CapturedAF3):
        af3_model.resfold_fold(random_af3_params, af3_batch, cfg, config=OfficialAF3Config(num_msa=4))

    assert captured["boltz2"].backend == "cute"
    assert captured["boltz2"].triangle_attention_cute is None
    assert captured["openfold3"].backend == "cute"
    assert captured["openfold3"].triangle_attention_cute is None
    assert captured["af3"].backend == "cute"
    assert captured["af3"].triangle_attention_cute == CHAMPION_PRESET
