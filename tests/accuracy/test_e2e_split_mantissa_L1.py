"""Unit and CPU smoke tests for the Combined Whole-Model E2E Split-Mantissa L1 Benchmark."""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import pytest
import torch

from benchmarks.accuracy import e2e_split_mantissa_L1 as e2e
from src.models.af3 import OfficialAF3Config, PrecisionPolicy
from src.models.af3.model import Model
from src.runtime.host_grid import HostGrid
from src.runtime.memory import close_pair, to_host_grid
from src.runtime.policy import FastPolicy
from tests.core.models.af3.test_diffusion_offload import _long_batch

REPO = Path(__file__).resolve().parents[2]


def test_arm_configs_and_diffusion_validation():
    assert e2e.ARM_NAMES == (
        "control_bf16",
        "e2e_mxfp8_i4ef__diff_int4",
        "e2e_mxfp8_i4ef__diff_u2max3d",
        "e2e_i4_i8res__diff_u2max3d",
    )

    kw_ctrl = e2e.diffusion_sampling_kwargs(e2e.ARMS["control_bf16"])
    assert e2e.ARMS["control_bf16"].trunk_arm == "control_bf16"
    assert kw_ctrl["cache_dtype"] == torch.bfloat16
    assert "packed_cache" not in kw_ctrl
    assert kw_ctrl["offload_whole"] is True
    assert kw_ctrl["batch_samples"] is True
    assert kw_ctrl["cuda_graph"] is True

    kw_i4 = e2e.diffusion_sampling_kwargs(e2e.ARMS["e2e_mxfp8_i4ef__diff_int4"])
    assert e2e.ARMS["e2e_mxfp8_i4ef__diff_int4"].trunk_arm == "z_mxfp8_i4lo_sub_ef"
    assert kw_i4["packed_cache"] == "int4"
    assert "cache_dtype" not in kw_i4
    assert kw_i4["offload_whole"] is True
    assert kw_i4["batch_samples"] is True
    assert kw_i4["cuda_graph"] is True

    for arm_name, expected_trunk in (
        ("e2e_mxfp8_i4ef__diff_u2max3d", "z_mxfp8_i4lo_sub_ef"),
        ("e2e_i4_i8res__diff_u2max3d", "z_i4hi_i8lo_sub_restore"),
    ):
        arm = e2e.ARMS[arm_name]
        kw = e2e.diffusion_sampling_kwargs(arm)
        assert arm.trunk_arm == expected_trunk
        assert kw["packed_cache"] == "u2max-3d"
        assert "cache_dtype" not in kw
        assert kw["offload_whole"] is True
        assert kw["batch_samples"] is True
        assert kw["cuda_graph"] is False

    # FastPolicy default band_rows=128 is divisible by both 64 (QUERY_BLOCK_ROWS) and 16 (PACKED_BIAS_TILE).
    pol = FastPolicy(dtype=torch.bfloat16, backend="triton", band_rows=128)
    assert pol.band_rows == 128 and pol.band_rows % 64 == 0 and pol.band_rows % 16 == 0

    # diffusion.py:1346 forbids combining packed_cache with non-default cache_dtype.
    with pytest.raises(ValueError, match="cache_dtype"):
        e2e.validate_arm(
            e2e.E2ESplitMantissaArm(
                name="bad_dtype",
                trunk_arm="z_mxfp8_i4lo_sub_ef",
                packed_cache="int4",
                cache_dtype=torch.bfloat16,
            )
        )

    # diffusion.py:1356 forbids cuda_graph=True with packed_cache="u2max-3d".
    with pytest.raises(ValueError, match="cuda_graph"):
        e2e.validate_arm(
            e2e.E2ESplitMantissaArm(
                name="bad_graph",
                trunk_arm="z_mxfp8_i4lo_sub_ef",
                packed_cache="u2max-3d",
                cuda_graph=True,
            )
        )

    # diffusion.py:1323 requires band_rows divisible by 64 for offload_whole on Triton.
    with pytest.raises(ValueError, match="64"):
        e2e.validate_arm(e2e.ARMS["control_bf16"], band_rows=48, attention_backend="triton")

    # diffusion.py:1365 requires band_rows divisible by 16 for u2max-3d.
    with pytest.raises(ValueError, match="16"):
        e2e.validate_arm(e2e.ARMS["e2e_mxfp8_i4ef__diff_u2max3d"], band_rows=10, attention_backend="torch")

    with pytest.raises(ValueError, match="trunk_arm"):
        e2e.validate_arm(e2e.E2ESplitMantissaArm(name="bad_trunk", trunk_arm="does_not_exist"))

    with pytest.raises(ValueError, match="packed_cache"):
        e2e.validate_arm(
            e2e.E2ESplitMantissaArm(name="bad_fmt", trunk_arm="control_bf16", packed_cache="fp4_bogus")
        )


def test_trunk_grouping_deduplicates_shared_mxfp8_trunk():
    groups = e2e.group_arms_by_trunk(e2e.ARM_NAMES)
    assert [(t, [a.name for a in arms]) for t, arms in groups] == [
        ("control_bf16", ["control_bf16"]),
        ("z_mxfp8_i4lo_sub_ef", ["e2e_mxfp8_i4ef__diff_int4", "e2e_mxfp8_i4ef__diff_u2max3d"]),
        ("z_i4hi_i8lo_sub_restore", ["e2e_i4_i8res__diff_u2max3d"]),
    ]

    # Even when interleaved, arms with the same trunk_arm share a single trunk run.
    interleaved = e2e.group_arms_by_trunk(
        ["e2e_mxfp8_i4ef__diff_int4", "e2e_i4_i8res__diff_u2max3d", "e2e_mxfp8_i4ef__diff_u2max3d"]
    )
    assert [(t, [a.name for a in arms]) for t, arms in interleaved] == [
        ("z_mxfp8_i4lo_sub_ef", ["e2e_mxfp8_i4ef__diff_int4", "e2e_mxfp8_i4ef__diff_u2max3d"]),
        ("z_i4hi_i8lo_sub_restore", ["e2e_i4_i8res__diff_u2max3d"]),
    ]

    with pytest.raises(ValueError, match="duplicate"):
        e2e.group_arms_by_trunk(["control_bf16", "control_bf16"])
    with pytest.raises(ValueError, match="unknown arm"):
        e2e.group_arms_by_trunk(["nonexistent_arm"])
    with pytest.raises(ValueError, match="at least one arm"):
        e2e.group_arms_by_trunk([])

    # Order-independent deltas_vs_control computation (including geometry deltas).
    records = {
        "e2e_mxfp8_i4ef__diff_int4": {
            "top_tm_score": 0.912,
            "mean_tm_score": 0.905,
            "top_lddt": 0.881,
            "mean_lddt": 0.875,
            "top_ranking_score": 0.890,
            "geometry": {"mean_clashes": 4.2, "max_bond_outliers": 1, "max_angle_outliers": 3},
        },
        "control_bf16": {
            "top_tm_score": 0.915,
            "mean_tm_score": 0.908,
            "top_lddt": 0.883,
            "mean_lddt": 0.877,
            "top_ranking_score": 0.892,
            "geometry": {"mean_clashes": 3.8, "max_bond_outliers": 1, "max_angle_outliers": 2},
        },
    }
    deltas = e2e._compute_deltas_vs_control(records)
    assert set(deltas) == {"e2e_mxfp8_i4ef__diff_int4"}
    row = deltas["e2e_mxfp8_i4ef__diff_int4"]
    assert row["d_top_tm"] == -0.003
    assert row["d_mean_clashes"] == 0.4
    assert row["d_max_bond_outliers"] == 0
    assert row["d_max_angle_outliers"] == 1


def test_cli_dry_run_writes_valid_json_and_job_script_env(tmp_path: Path):
    out_json = tmp_path / "e2e_dry.json"
    rc = e2e.main(["--mode", "dry-run", "--out-json", str(out_json)])
    assert rc == 0
    blob = json.loads(out_json.read_text(encoding="utf-8"))
    assert blob["benchmark"] == "e2e_split_mantissa_L1"
    assert blob["mode"] == "dry-run"
    assert blob["target"] == "L1"
    assert blob["arms_requested"] == list(e2e.ARM_NAMES)
    assert len(blob["trunk_groups"]) == 3
    assert blob["trunk_groups"][1]["trunk_arm"] == "z_mxfp8_i4lo_sub_ef"
    assert blob["trunk_groups"][1]["arms"] == [
        "e2e_mxfp8_i4ef__diff_int4",
        "e2e_mxfp8_i4ef__diff_u2max3d",
    ]
    assert blob["arm_configs"]["control_bf16"]["cache_dtype"] == "bfloat16"
    assert blob["arm_configs"]["control_bf16"]["packed_cache"] is None
    assert blob["arm_configs"]["e2e_mxfp8_i4ef__diff_int4"]["packed_cache"] == "int4"
    assert blob["arm_configs"]["e2e_mxfp8_i4ef__diff_int4"]["cache_dtype"] is None
    assert blob["arm_configs"]["e2e_mxfp8_i4ef__diff_int4"]["cuda_graph"] is True
    assert blob["arm_configs"]["e2e_mxfp8_i4ef__diff_u2max3d"]["packed_cache"] == "u2max-3d"
    assert blob["arm_configs"]["e2e_mxfp8_i4ef__diff_u2max3d"]["cuda_graph"] is False

    # Parser rejects abbreviated long flags (allow_abbrev=False).
    with pytest.raises(SystemExit):
        e2e.main(["--mod", "dry-run", "--out-json", str(out_json)])

    # Job script exists, is executable, and routes caches under $OUT_DIR/.scratch (never /home).
    job_script = REPO / "benchmarks/accuracy/e2e_split_mantissa_L1_job.sh"
    assert job_script.is_file()
    assert os.access(job_script, os.X_OK)
    text = job_script.read_text(encoding="utf-8")
    assert "/mnt/fuse4_data/tae/run/e2e_split_mantissa" in text
    assert "OPENBLAS_NUM_THREADS=1" in text
    assert "SF_SPACK_CUDA" in text and "cuda@12.9.0" in text
    assert "benchmarks/cluster/gpu_env.sh" in text
    for var in ("TMPDIR", "XDG_CACHE_HOME", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
        line = next(ln for ln in text.splitlines() if ln.startswith(f"export {var}="))
        assert "$OUT_DIR/.scratch/" in line
        assert "/home" not in line


def _tiny_af3_batch(num_tokens: int = 16, seed: int = 7) -> dict[str, torch.Tensor]:
    """Tiny multi-chain AF3 batch carrying diffusion gathers plus confidence-head / score keys."""
    batch = _long_batch(num_tokens, seed=seed)
    seq_mask = batch["seq_mask"].to(torch.bool)
    real = int(seq_mask.sum().item())
    gen = torch.Generator().manual_seed(seed + 100)
    atom = torch.randint(0, 24, (num_tokens,), generator=gen)
    pb_idxs = torch.where(seq_mask, torch.arange(num_tokens) * 24 + atom, 0)
    batch["token_atoms_to_pseudo_beta:gather_idxs"] = pb_idxs
    batch["token_atoms_to_pseudo_beta:gather_mask"] = seq_mask.clone()
    batch["token_atoms_to_pseudo_beta:input_shape"] = torch.tensor([num_tokens, 24], dtype=torch.int64)
    batch["seq_length"] = torch.tensor(real, dtype=torch.int64)
    batch["frames_mask"] = seq_mask.clone()
    return batch


def test_host_grid_confidence_heads_and_shared_trunk_e2e_smoke(random_af3_params):
    """Verify HostGrid + Model.confidence_heads works with offload_whole_trunk=False and serves 2 packed arms."""
    n = 16
    band_rows = 16
    batch = _tiny_af3_batch(n, seed=11)
    fast_pol = FastPolicy(dtype=torch.bfloat16, backend="torch", band_rows=band_rows)
    model = Model(
        random_af3_params,
        config=OfficialAF3Config(),
        policy=PrecisionPolicy("official"),
        fast_policy=fast_pol,
    )
    assert model.trunk_ops.offload_whole_trunk is False
    assert model.trunk_ops.band_rows == band_rows

    gen = torch.Generator().manual_seed(123)
    emb_dense = {
        "pair": torch.randn((n, n, 128), generator=gen).to(torch.bfloat16),
        "single": torch.randn((n, 384), generator=gen),
        "target_feat": torch.randn((n, 447), generator=gen).to(torch.bfloat16),
    }
    distogram = model.distogram_head(batch, emb_dense, return_distogram=False)
    sample_pos = 5.0 * torch.randn((2, n, 24, 3), generator=gen)

    # 1. Exact bit-identity between dense tensor pair and HostGrid pair in confidence_heads (offload_whole_trunk=False).
    conf_dense = model.confidence_heads(batch, emb_dense, sample_pos)
    host_grid = to_host_grid(emb_dense["pair"])
    emb_host = {**emb_dense, "pair": host_grid}
    try:
        conf_host = model.confidence_heads(batch, emb_host, sample_pos)
        assert set(conf_host) == set(conf_dense)
        for key in conf_dense:
            assert torch.equal(conf_host[key].cpu(), conf_dense[key].cpu()), key

        # 2. Shared HostGrid serves BOTH int4 and u2max-3d arms cleanly through _run_diffusion_and_heads_arm.
        rng = torch.Generator().manual_seed(42)
        rng_state = rng.get_state().clone()
        arm_i4_cpu = dataclasses.replace(e2e.ARMS["e2e_mxfp8_i4ef__diff_int4"], cuda_graph=False)
        arm_u2_cpu = e2e.ARMS["e2e_mxfp8_i4ef__diff_u2max3d"]

        out_i4, met_i4 = e2e._run_diffusion_and_heads_arm(
            model,
            batch,
            embeddings=emb_host,
            distogram=distogram,
            gathers=None,
            rng_after_trunk=rng_state,
            draws={},
            num_samples=2,
            num_steps=3,
            arm=arm_i4_cpu,
            band_rows=band_rows,
            attention_backend="torch",
        )
        assert isinstance(emb_host["pair"], HostGrid) and emb_host["pair"] is host_grid
        assert met_i4["packed_closed_after_diffusion"] is True
        assert torch.isfinite(out_i4["diffusion_samples"]["atom_positions"]).all()
        assert torch.isfinite(out_i4["ranking_confidence"]).all()

        out_u2, met_u2 = e2e._run_diffusion_and_heads_arm(
            model,
            batch,
            embeddings=emb_host,
            distogram=distogram,
            gathers=None,
            rng_after_trunk=rng_state,
            draws={},
            num_samples=2,
            num_steps=3,
            arm=arm_u2_cpu,
            band_rows=band_rows,
            attention_backend="torch",
        )
        assert isinstance(emb_host["pair"], HostGrid) and emb_host["pair"] is host_grid
        assert met_u2["packed_closed_after_diffusion"] is True
        assert torch.isfinite(out_u2["diffusion_samples"]["atom_positions"]).all()
        assert torch.isfinite(out_u2["ranking_confidence"]).all()
    finally:
        close_pair(emb_host)
