"""CPU integration tests verifying native trunk residual streaming across AF3, Boltz-2, and OpenFold3."""

from __future__ import annotations

import pytest
import torch

from src.models.af3 import OfficialAF3Config, PrecisionPolicy
from src.models.af3.fast_trunk import fast_trunk_ops
from src.models.af3.model import Model as AF3Model
from src.models.boltz2 import diffusion as boltz2_dm
from src.models.boltz2 import model as boltz2_model
from src.models.boltz2.offload_rules import RULES as BOLTZ2_RULES
from src.models.openfold3 import model as openfold3_model
from src.models.openfold3.offload_rules import RULES as OF3_RULES
from src.models.openfold3.trunk import FLOAT32_POLICY as OF3_FLOAT32_POLICY
from src.models.openfold3.trunk import Draws as OF3Draws
from src.runtime.legacy.offload_list import Offload, parse
from src.runtime.policy import FastPolicy
from tests.helpers.af3_stand_ins import synthetic_model_batch
from tests.helpers.boltz2_batch import SMALL_CONFIG as BOLTZ2_SMALL_CONFIG
from tests.helpers.boltz2_batch import small_params as boltz2_small_params
from tests.helpers.boltz2_batch import tiny_batch as boltz2_tiny_batch
from tests.ports.models.openfold3.synthetic import fold_batch as of3_fold_batch
from tests.ports.models.openfold3.synthetic import reduced_params as of3_reduced_params

FORMATS = ("mxfp8_i4lo", "int4_i8lo")


def _rel_l2(got: torch.Tensor, want: torch.Tensor) -> float:
    diff = (got.float() - want.float()).pow(2).sum().sqrt()
    denom = want.float().pow(2).sum().sqrt().clamp_min(1e-12)
    return float((diff / denom).item())


# ------------------------------------------------------------------ AF3


def test_af3_residual_trunk_validation(random_af3_params):
    config = OfficialAF3Config(num_msa=4)
    bf16_policy = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=6, trimul_band_rows=6)
    with pytest.raises(ValueError, match="needs a fast_policy"):
        AF3Model(random_af3_params, config, PrecisionPolicy("official"), residual_pair_format="mxfp8_i4lo")
    with pytest.raises(ValueError, match="residual_pair_format"):
        AF3Model(
            random_af3_params,
            config,
            PrecisionPolicy("official"),
            fast_policy=bf16_policy,
            residual_pair_format="fp4",
        )
    with pytest.raises(ValueError, match="trunk dtype"):
        AF3Model(
            random_af3_params,
            config,
            PrecisionPolicy("fp32"),
            fast_policy=bf16_policy,
            residual_pair_format="mxfp8_i4lo",
        )
    with pytest.raises(ValueError, match="requires BF16 policy"):
        fast_trunk_ops(
            FastPolicy(backend="torch", dtype=torch.float32, band_rows=6, trimul_band_rows=6),
            residual_pair_format="mxfp8_i4lo",
        )


@pytest.mark.parametrize("fmt", FORMATS)
def test_af3_residual_trunk_matches_bf16_control_on_cpu(random_af3_params, fmt):
    batch, _ = synthetic_model_batch(seed=6)
    config = OfficialAF3Config(num_msa=4)
    policy = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=6, trimul_band_rows=6)
    kwargs = {"num_recycles": 1, "sampling": {"num_steps": 1, "num_samples": 1}, "return_embeddings": True}

    ctrl = AF3Model(
        random_af3_params,
        config,
        PrecisionPolicy("official"),
        fast_policy=policy,
        offload_whole_trunk=True,
        offload_whole_chained=True,
    )
    want = ctrl(batch, generator=torch.Generator().manual_seed(7), **kwargs)

    res = AF3Model(
        random_af3_params,
        config,
        PrecisionPolicy("official"),
        fast_policy=policy,
        residual_pair_format=fmt,
    )
    got = res(batch, generator=torch.Generator().manual_seed(7), **kwargs)

    assert got["pair_embeddings"].dtype == torch.float32
    assert got["pair_embeddings"].shape == want["pair_embeddings"].shape
    assert got["single_embeddings"].shape == want["single_embeddings"].shape
    for t in (
        got["pair_embeddings"],
        got["single_embeddings"],
        got["predicted_lddt"],
        got["diffusion_samples"]["atom_positions"],
    ):
        assert t.isfinite().all()
    assert _rel_l2(got["pair_embeddings"], want["pair_embeddings"]) < 0.10
    assert _rel_l2(got["single_embeddings"], want["single_embeddings"]) < 0.10


# ------------------------------------------------------------------ Boltz-2


def test_boltz2_residual_trunk_validation():
    params = boltz2_small_params()
    feats = boltz2_tiny_batch(tokens=6)
    with pytest.raises(ValueError, match="residual_pair_format"):
        boltz2_model.fold(
            params,
            feats,
            recycling_steps=0,
            sampling_steps=2,
            samples=1,
            precision=boltz2_model.Boltz2Precision("native", "torch", band_rows=4),
            config=BOLTZ2_SMALL_CONFIG,
            residual_pair_format="fp4",
        )
    with pytest.raises(ValueError, match="bfloat16"):
        boltz2_model.fold(
            params,
            feats,
            recycling_steps=0,
            sampling_steps=2,
            samples=1,
            precision=boltz2_model.Boltz2Precision("fp32", "torch", band_rows=4),
            config=BOLTZ2_SMALL_CONFIG,
            residual_pair_format="mxfp8_i4lo",
        )
    templated = dict(feats, template_mask=torch.ones_like(feats["template_mask"]))
    with pytest.raises(NotImplementedError, match="template module"):
        boltz2_model.fold(
            params,
            templated,
            recycling_steps=0,
            sampling_steps=2,
            samples=1,
            precision=boltz2_model.Boltz2Precision("native", "torch", band_rows=4),
            config=BOLTZ2_SMALL_CONFIG,
            residual_pair_format="mxfp8_i4lo",
        )


@pytest.mark.parametrize("fmt", FORMATS)
def test_boltz2_residual_trunk_matches_bf16_control_on_cpu(fmt):
    params = boltz2_small_params()
    feats = boltz2_tiny_batch(tokens=6)
    precision = boltz2_model.Boltz2Precision("native", "torch", band_rows=4)
    msa_indices = boltz2_model.msa_indices_for_passes(feats, 2, torch.Generator().manual_seed(0))

    want = boltz2_model.fold(
        params,
        feats,
        recycling_steps=1,
        sampling_steps=2,
        samples=1,
        msa_indices=msa_indices,
        draws=boltz2_dm.SamplerDraws(generator=torch.Generator().manual_seed(1)),
        precision=precision,
        config=BOLTZ2_SMALL_CONFIG,
        offload=parse("pair:trunk+diffusion+confidence", BOLTZ2_RULES, mode="store"),
    )
    got = boltz2_model.fold(
        params,
        feats,
        recycling_steps=1,
        sampling_steps=2,
        samples=1,
        msa_indices=msa_indices,
        draws=boltz2_dm.SamplerDraws(generator=torch.Generator().manual_seed(1)),
        precision=precision,
        config=BOLTZ2_SMALL_CONFIG,
        residual_pair_format=fmt,
    )

    assert tuple(got["z"].shape) == (1, 6, 6, 128) and tuple(got["s"].shape) == (1, 6, 384)
    assert tuple(got["sample_atom_coords"].shape) == (1, 32, 3)
    assert tuple(got["confidence_score"].shape) == (1,)
    for t in (got["z"], got["s"], got["pdistogram"], got["sample_atom_coords"], got["plddt"], got["confidence_score"]):
        assert t.isfinite().all()
    assert _rel_l2(got["z"], want["z"]) < 0.10
    assert _rel_l2(got["s"], want["s"]) < 0.10


# ------------------------------------------------------------------ OpenFold3


def test_openfold3_residual_trunk_validation():
    params = of3_reduced_params(blocks=2)
    batch = of3_fold_batch(8, varied=False)
    with pytest.raises(ValueError, match="bfloat16"):
        openfold3_model.fold(
            params,
            batch,
            policy=OF3_FLOAT32_POLICY,
            num_recycles=0,
            num_samples=1,
            steps=2,
            heads=False,
            residual_pair_format="mxfp8_i4lo",
        )
    bf16 = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=4, trimul_band_rows=4)
    with pytest.raises(ValueError, match="residual_pair_format"):
        openfold3_model.fold(
            params,
            batch,
            policy=bf16,
            num_recycles=0,
            num_samples=1,
            steps=2,
            heads=False,
            residual_pair_format="fp4",
        )
    no_trimul = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=4)
    with pytest.raises(ValueError, match="trimul_band_rows"):
        openfold3_model.fold(
            params,
            batch,
            policy=no_trimul,
            num_recycles=0,
            num_samples=1,
            steps=2,
            heads=False,
            residual_pair_format="mxfp8_i4lo",
        )


@pytest.mark.parametrize("fmt", FORMATS)
def test_openfold3_residual_trunk_matches_bf16_control_on_cpu(fmt):
    params = of3_reduced_params(blocks=2)
    batch = of3_fold_batch(12, varied=True)
    policy = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=4, trimul_band_rows=4)

    want = openfold3_model.fold(
        params,
        batch,
        policy=policy,
        num_recycles=1,
        num_samples=1,
        steps=2,
        draws=OF3Draws(generator=torch.Generator().manual_seed(2)),
        heads=True,
        offload=Offload(),
    )
    got = openfold3_model.fold(
        params,
        batch,
        policy=policy,
        num_recycles=1,
        num_samples=1,
        steps=2,
        draws=OF3Draws(generator=torch.Generator().manual_seed(2)),
        heads=True,
        residual_pair_format=fmt,
    )

    assert got["zij_trunk"].dtype == torch.float32
    assert tuple(got["zij_trunk"].shape) == (12, 12, 128)
    assert tuple(got["si_trunk"].shape) == (12, 384)
    assert tuple(got["atom_positions_predicted"].shape) == (1, 108, 3)
    for t in (
        got["si_trunk"],
        got["zij_trunk"],
        got["atom_positions_predicted"],
        got["distogram_logits"],
        got["plddt_logits"],
        got["pde_logits"],
        got["pae_logits"],
    ):
        assert t.isfinite().all()
    assert _rel_l2(got["zij_trunk"], want["zij_trunk"]) < 0.10
    assert _rel_l2(got["si_trunk"], want["si_trunk"]) < 0.10


def test_openfold3_bf16_host_trunk_control_matches_gpu_bf16_on_cpu():
    params = of3_reduced_params(blocks=2)
    batch = of3_fold_batch(12, varied=True)
    policy = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=4, trimul_band_rows=4)
    offload = parse("pair:trunk+diffusion+confidence", OF3_RULES, mode="recompute")

    want = openfold3_model.fold(
        params,
        batch,
        policy=policy,
        num_recycles=1,
        num_samples=1,
        steps=2,
        draws=OF3Draws(generator=torch.Generator(device="cpu").manual_seed(2)),
        heads=True,
        offload=Offload(),
    )
    got = openfold3_model.fold(
        params,
        batch,
        policy=policy,
        mode="recompute",
        num_recycles=1,
        num_samples=1,
        steps=2,
        draws=OF3Draws(generator=torch.Generator(device="cpu").manual_seed(2)),
        heads=True,
        offload=offload,
    )

    assert got["zij_trunk"].dtype == torch.float32
    assert tuple(got["zij_trunk"].shape) == (12, 12, 128)
    assert tuple(got["si_trunk"].shape) == (12, 384)
    assert tuple(got["atom_positions_predicted"].shape) == (1, 108, 3)
    for key in (
        "si_trunk",
        "zij_trunk",
        "atom_positions_predicted",
        "distogram_logits",
        "plddt_logits",
        "pde_logits",
        "pae_logits",
    ):
        assert got[key].isfinite().all()
    assert _rel_l2(got["zij_trunk"], want["zij_trunk"]) < 0.02
    assert _rel_l2(got["si_trunk"], want["si_trunk"]) < 0.02
