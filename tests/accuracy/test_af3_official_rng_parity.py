from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from benchmarks.accuracy import af3_official_rng_parity as parity
from benchmarks.accuracy import score_structures as scorer
from benchmarks.run import resfold_e2e as e2e_driver
from src.models.af3.diffusion import SamplerDraws
from src.models.af3.model import OfficialAF3Config


def test_rng_bundle_roundtrip_and_shapes(tmp_path: Path) -> None:
    bundle_path = tmp_path / "rng_bundle.npz"
    rng = np.random.default_rng(7)
    shuffle_perm = np.stack([rng.permutation(6).astype(np.int64) for _ in range(3)], axis=0)
    initial = rng.standard_normal((2, 8, 24, 3), dtype=np.float32)
    rotation_draws = rng.standard_normal((4, 2, 2, 3), dtype=np.float32)
    translation = rng.standard_normal((4, 2, 3), dtype=np.float32)
    noise = rng.standard_normal((4, 2, 8, 24, 3), dtype=np.float32)
    official_single = rng.standard_normal((8, 384), dtype=np.float32)

    parity.save_rng_bundle(
        bundle_path,
        shuffle_perm=shuffle_perm,
        initial=initial,
        rotation_draws=rotation_draws,
        translation=translation,
        noise=noise,
        official_single=official_single,
    )

    perms, draws, raw = parity.load_rng_bundle(bundle_path, torch.device("cpu"))
    assert len(perms) == 3
    for i, perm in enumerate(perms):
        assert perm.dtype == torch.int64
        np.testing.assert_array_equal(perm.numpy(), shuffle_perm[i])

    assert draws.initial.dtype == torch.float32
    assert draws.rotation.dtype == torch.float32
    assert draws.translation.dtype == torch.float32
    assert draws.noise.dtype == torch.float32
    np.testing.assert_allclose(draws.initial.numpy(), initial, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(draws.rotation.numpy(), rotation_draws, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(draws.translation.numpy(), translation, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(draws.noise.numpy(), noise, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(raw["official_single"], official_single, atol=0.0, rtol=0.0)


def test_kabsch_rmsd_invariance_to_rigid_transform() -> None:
    gen = torch.Generator(device="cpu").manual_seed(11)
    ref = torch.randn((2, 6, 24, 3), generator=gen, dtype=torch.float32)
    atom_mask = torch.zeros((6, 24), dtype=torch.bool)
    atom_mask[:, :4] = True

    # Construct an explicit proper 3D rotation matrix R (det=+1) via QR + rigid shift.
    q, _ = torch.linalg.qr(torch.tensor([[1.0, 2.0, -1.0], [0.5, -1.5, 2.0], [2.0, 0.2, 1.2]], dtype=torch.float64))
    if float(torch.linalg.det(q).item()) < 0:
        q[:, 0] *= -1.0
    rot = q.to(torch.float32)
    shift = torch.tensor([12.5, -7.25, 4.75], dtype=torch.float32)
    got = ref @ rot.transpose(0, 1) + shift

    res = parity.coord_rmsd_per_sample(got, ref, atom_mask)
    assert res["aligned_max"] < 1e-4
    assert all(val > 1.0 for val in res["unaligned_per_sample"])


def test_replay_exact_rng_is_deterministic_on_fp32_ref() -> None:
    device = torch.device("cpu")
    batch = e2e_driver._place_batch("af3", e2e_driver._synthetic_af3_batch(16, seed=3), device)
    params = e2e_driver.random_af3_params(seed=3).to(device=device)
    config = OfficialAF3Config(num_msa=4)
    bundle = parity._make_synthetic_rng_bundle(batch, num_recycles=0, num_steps=2, num_samples=2, seed=13)
    perms = [torch.from_numpy(bundle["shuffle_perm"][i].copy()).to(device=device, dtype=torch.int64)
             for i in range(bundle["shuffle_perm"].shape[0])]
    draws = SamplerDraws(
        initial=torch.from_numpy(bundle["initial"]).to(device),
        rotation=torch.from_numpy(bundle["rotation_draws"]).to(device),
        translation=torch.from_numpy(bundle["translation"]).to(device),
        noise=torch.from_numpy(bundle["noise"]).to(device),
    )

    r1 = parity._run_one_arm(
        "fp32_ref", params, config, batch, perms, draws,
        num_recycles=0, num_steps=2, num_samples=2, backend="torch", band_rows=16, trimul_band=16, device=device,
    )
    r2 = parity._run_one_arm(
        "fp32_ref", params, config, batch, perms, draws,
        num_recycles=0, num_steps=2, num_samples=2, backend="torch", band_rows=16, trimul_band=16, device=device,
    )

    assert r1["coords_finite"] and r2["coords_finite"]
    max_diff = float((r1["coords"] - r2["coords"]).abs().max().item())
    assert max_diff == 0.0
    assert r1["ranking_confidence"] == r2["ranking_confidence"]


def test_dry_cli_replays_all_five_arms_and_writes_schema(tmp_path: Path) -> None:
    out_json = tmp_path / "parity_dry.json"
    rc = parity.main(["replay", "--dry", "--device", "cpu", "--out", str(out_json)])
    assert rc == 0
    assert out_json.is_file()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["tool"] == "af3_official_rng_parity"
    assert payload["mode"] == "dry"
    assert payload["ref_arm"] == "fp32_ref"
    assert payload["passed"] is True
    assert list(payload["arms"]) == list(parity.DRY_ARMS)

    for arm_name in parity.DRY_ARMS:
        rec = payload["arms"][arm_name]
        assert rec["coords_finite"] is True
        assert "single_drift_vs_ref" in rec
        assert "pair_drift_vs_ref" in rec
        assert "coord_rmsd_vs_ref" in rec
        assert len(rec["ranking_confidence"]) == 2


def test_extract_rng_cli_imports_without_torch() -> None:
    repo_root = str(Path(__file__).resolve().parents[2])
    code = (
        "import importlib.abc, sys\n"
        "class _Blocker(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'torch' or fullname.startswith(('torch.', 'src.')):\n"
        "            raise AssertionError(f'forbidden import during extract-rng: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Blocker())\n"
        f"sys.path.insert(0, {repo_root!r})\n"
        "from benchmarks.accuracy import af3_official_rng_parity as p\n"
        "ns = p.build_parser().parse_args(['extract-rng', '--fold-input', 'x.json', '--out-npz', 'o.npz'])\n"
        "assert ns.cmd == 'extract-rng'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_score_structures_with_usalign_uses_score_structures_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _write_ca_cif(path: Path, shift: tuple[float, float, float]) -> None:
        lines = [
            "data_test",
            "#",
            "loop_",
            "_atom_site.group_PDB",
            "_atom_site.id",
            "_atom_site.type_symbol",
            "_atom_site.label_atom_id",
            "_atom_site.label_comp_id",
            "_atom_site.auth_asym_id",
            "_atom_site.label_seq_id",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
            "_atom_site.pdbx_PDB_model_num",
        ]
        for idx in range(1, 5):
            x = shift[0] + idx * 3.8
            y = shift[1] + (1.0 if idx % 2 else 0.0)
            z = shift[2]
            lines.append(f"ATOM {idx} C CA ALA A {idx} {x:.3f} {y:.3f} {z:.3f} 1")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    ref_cif = tmp_path / "ref.cif"
    pred_cif = tmp_path / "pred.cif"
    _write_ca_cif(ref_cif, (0.0, 0.0, 0.0))
    _write_ca_cif(pred_cif, (10.0, -5.0, 2.0))

    def _fake_usalign(_bin: str, _pred: Path, _ref: Path, _multichain: bool) -> dict:
        return {
            "tm_pred": 0.985,
            "tm_ref": 0.985,
            "rmsd": 0.42,
            "len_pred": 4,
            "len_ref": 4,
            "aligned": 4,
            "chain_map": [((None, "A"), (None, "A"))],
            "options": "(default)",
        }

    monkeypatch.setattr(scorer, "usalign", _fake_usalign)
    rows = parity._score_structures_with_usalign([str(pred_cif)], [0.91], ref_cif, Path("/nonexistent/usalign"))
    assert len(rows) == 1
    assert rows[0]["tm_score"] == 0.985
    assert rows[0]["rmsd"] == 0.42
    assert rows[0]["ca_lddt"] == 1.0
    assert rows[0]["ranking_score"] == 0.91


def test_replay_fp32_fast_arm_runs_on_cpu_torch_backend() -> None:
    device = torch.device("cpu")
    batch = e2e_driver._place_batch("af3", e2e_driver._synthetic_af3_batch(16, seed=5), device)
    params = e2e_driver.random_af3_params(seed=5).to(device=device)
    config = OfficialAF3Config(num_msa=4)
    bundle = parity._make_synthetic_rng_bundle(batch, num_recycles=0, num_steps=2, num_samples=2, seed=17)
    perms = [torch.from_numpy(bundle["shuffle_perm"][i].copy()).to(device=device, dtype=torch.int64)
             for i in range(bundle["shuffle_perm"].shape[0])]
    draws = SamplerDraws(
        initial=torch.from_numpy(bundle["initial"]).to(device),
        rotation=torch.from_numpy(bundle["rotation_draws"]).to(device),
        translation=torch.from_numpy(bundle["translation"]).to(device),
        noise=torch.from_numpy(bundle["noise"]).to(device),
    )

    res = parity._run_one_arm(
        "fp32_fast", params, config, batch, perms, draws,
        num_recycles=0, num_steps=2, num_samples=2, backend="torch", band_rows=16, trimul_band=16, device=device,
    )
    assert res["arm"] == "fp32_fast"
    assert res["coords_finite"] is True
    assert tuple(res["coords"].shape) == (2, *tuple(batch["pred_dense_atom_mask"].shape), 3)
    assert len(res["ranking_confidence"]) == 2


def test_wrap_diffusion_sample_accepts_batch_kwarg() -> None:
    recorded: list[object] = []
    forwarded: list[dict[str, object]] = []

    def _fake_sample(*, denoising_step, batch, key, config):
        forwarded.append({"denoising_step": denoising_step, "batch": batch, "key": key, "config": config})
        return "ok"

    wrapped = parity._wrap_diffusion_sample(_fake_sample, recorded.append)
    out = wrapped(denoising_step="step", batch={"x": 1}, key="k0", config="cfg")
    assert out == "ok"
    assert recorded == ["k0"]
    assert forwarded == [{"denoising_step": "step", "batch": {"x": 1}, "key": "k0", "config": "cfg"}]


def test_validate_recorded_shuffles_accepts_valid_perm_with_tie_diff_and_rejects_corrupt() -> None:
    logits = np.array([[0.0, 0.0, 0.0, -1e6]], dtype=np.float32)
    gumbel = np.array([[1.0, 1.0, 0.2, 0.5]], dtype=np.float32)
    tie_diff_perm = np.array([[1, 0, 2, 3]], dtype=np.int64)

    matches = parity._validate_recorded_shuffles(logits, gumbel, tie_diff_perm, expected_passes=1)
    assert matches.dtype == np.dtype(bool)
    assert matches.tolist() == [False]

    corrupt_perm = np.array([[0, 0, 2, 3]], dtype=np.int64)
    with pytest.raises(RuntimeError, match="not a valid permutation"):
        parity._validate_recorded_shuffles(logits, gumbel, corrupt_perm, expected_passes=1)

