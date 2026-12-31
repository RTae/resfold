"""Shell wrapper and unit tests for VirtualFold layer-symmetry and OST oligomer cluster scripts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from benchmarks.accuracy import score_oligomer_ost
from tools.official_baseline import score_baseline

REPO = Path(__file__).resolve().parents[2]
LAYER_SYM_WRAPPER = REPO / "benchmarks" / "cluster" / "virtualfold_layer_symmetry_probe_job.sh"
OST_SCORE_WRAPPER = REPO / "benchmarks" / "cluster" / "virtualfold_ost_score_job.sh"


def _clean_env(tmp_path: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    strip_prefixes = (
        "SLURM_",
        "SF_",
        "STAGE",
        "CASES",
        "EXTRA_PREPARED_DIRS",
        "MODE",
        "RECYCLES",
        "STEPS",
        "SAMPLES",
        "SEED",
        "SEEDS",
        "MODEL",
        "ARM",
        "CASE",
        "RUN_DIR",
        "REFERENCE_CIF",
        "OUT_DIR",
        "OST_",
        "ALLOW_BROKEN_POLYMER_LINKS",
        "USALIGN_",
        "MONLIB",
        "PRINT_OST_HELP",
        "RESUME",
        "BACKEND",
        "DTYPE",
        "DIFFUSION_CACHE_DTYPE",
        "EXECUTION",
        "BAND_ROWS",
        "TRIMUL_BAND",
        "MAX_ROWS",
        "EXACT_TOL",
        "CUDA_GRAPH",
        "WEIGHTS",
        "SCORE_PY",
        "PY",
        "TMPDIR",
        "MPLCONFIGDIR",
        "XDG_CACHE_HOME",
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith(strip_prefixes)}
    env["SF_REPO"] = str(REPO)
    env["SF_DATA"] = str(tmp_path / "sf_data")
    if extra:
        env.update(extra)
    return env


def _make_synthetic_run(
    run_dir: Path,
    *,
    model: str = "af3",
    arm: str = "virtualfold_bf16_force_ooc",
    case: str = "16k_8wht",
) -> dict[int, dict[str, Any]]:
    """Create synthetic saved structures for seeds 1 and 2 (including single-child fallback)."""
    specs: dict[int, dict[str, Any]] = {}

    # Seed 1: canonical structures/<case>/<case>_ranking_scores.csv; sample 2 wins (0.91).
    sroot1 = run_dir / model / arm / case / "seed-1" / "structures" / case
    sroot1.mkdir(parents=True)
    (sroot1 / f"{case}_ranking_scores.csv").write_text(
        "seed,sample,ranking_score\n"
        "1,0,0.72\n"
        "1,1,0.85\n"
        "1,2,0.91\n",
        encoding="utf-8",
    )
    for sample in (0, 1, 2):
        sdir = sroot1 / f"seed-1_sample-{sample}"
        sdir.mkdir()
        (sdir / f"{case}_seed-1_sample-{sample}_model.cif").write_text(f"data_s1_k{sample}\n", encoding="utf-8")
    specs[1] = {
        "struct_root": sroot1,
        "top_sample": 2,
        "top_cif": sroot1 / "seed-1_sample-2" / f"{case}_seed-1_sample-2_model.cif",
    }

    # Seed 2: single-child fallback structures/8wht/8wht_ranking_scores.csv; tie at 0.88 -> sample 1 wins.
    sroot2 = run_dir / model / arm / case / "seed-2" / "structures" / "8wht"
    sroot2.mkdir(parents=True)
    (sroot2 / "8wht_ranking_scores.csv").write_text(
        "seed,sample,ranking_score\n"
        "2,0,0.80\n"
        "2,1,0.88\n"
        "2,2,0.88\n",
        encoding="utf-8",
    )
    for sample in (0, 1, 2):
        sdir = sroot2 / f"seed-2_sample-{sample}"
        sdir.mkdir()
        (sdir / f"8wht_seed-2_sample-{sample}_model.cif").write_text(f"data_s2_k{sample}\n", encoding="utf-8")
    specs[2] = {
        "struct_root": sroot2,
        "top_sample": 1,
        "top_cif": sroot2 / "seed-2_sample-1" / "8wht_seed-2_sample-1_model.cif",
    }
    return specs


def _make_fake_ost(
    tmp_path: Path,
    *,
    call_log: Path,
    fail_on_substr: str | None = None,
) -> Path:
    """Create an executable fake ``ost`` script supporting ``compare-structures`` and ``--help``."""
    script = tmp_path / "fake_ost"
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        f"CALL_LOG = Path({str(call_log)!r})\n"
        f"FAIL_SUBSTR = {fail_on_substr!r}\n"
        "args = sys.argv[1:]\n"
        "with CALL_LOG.open('a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps(args) + '\\n')\n"
        "if len(args) >= 2 and args[0] == 'compare-structures' and '--help' in args:\n"
        "    print('usage: ost compare-structures -m MODEL -r REF -o OUT [--lddt] [--qs-score]')\n"
        "    raise SystemExit(0)\n"
        "if not args or args[0] != 'compare-structures':\n"
        "    print('unsupported subcommand', file=sys.stderr)\n"
        "    raise SystemExit(2)\n"
        "model_path = args[args.index('-m') + 1]\n"
        "out_path = Path(args[args.index('-o') + 1])\n"
        "if FAIL_SUBSTR and FAIL_SUBSTR in model_path:\n"
        "    print(f'fake ost failure on {model_path}', file=sys.stderr)\n"
        "    raise SystemExit(1)\n"
        "if 'seed-1' in model_path:\n"
        "    payload = {\n"
        "        'status': 'SUCCESS',\n"
        "        'lddt': 0.84,\n"
        "        'bb_lddt': 0.88,\n"
        "        'qs_global': 0.80,\n"
        "        'qs_best': 0.82,\n"
        "        'dockq_wave': 0.76,\n"
        "        'dockq_ave': 0.74,\n"
        "        'tm_score': 0.92,\n"
        "        'rmsd': 1.50,\n"
        "        'chain_mapping': {'A': 'A', 'B': 'B'},\n"
        "    }\n"
        "else:\n"
        "    payload = {\n"
        "        'status': 'SUCCESS',\n"
        "        'lddt': {'lddt': 0.80},\n"
        "        'bb_lddt': {'lddt': 0.84},\n"
        "        'qs_global': 0.74,\n"
        "        'qs_best': 0.78,\n"
        "        'dockq_wave': 0.70,\n"
        "        'dockq_ave': 0.68,\n"
        "        'tm_score': 0.88,\n"
        "        'rmsd': 2.10,\n"
        "        'chain_mapping': {'A': 'B', 'B': 'A'},\n"
        "    }\n"
        "out_path.write_text(json.dumps(payload, indent=2) + '\\n', encoding='utf-8')\n"
        "raise SystemExit(0)\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


# ------------------------------------------------------------------ Shell Wrapper Tests


@pytest.mark.parametrize("script_path", [LAYER_SYM_WRAPPER, OST_SCORE_WRAPPER])
def test_shell_wrappers_syntax_executable_and_no_bash_s(script_path: Path) -> None:
    assert script_path.is_file()
    assert os.access(script_path, os.X_OK), f"{script_path} must be executable (chmod +x)"
    proc = subprocess.run(["bash", "-n", str(script_path)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"bash -n failed for {script_path}:\n{proc.stderr}"
    assert "bash -s" not in script_path.read_text(encoding="utf-8")


def test_layer_symmetry_probe_wrapper_stage_check(tmp_path: Path) -> None:
    out_dir = tmp_path / "layer_sym_check"
    env = _clean_env(tmp_path, {"PY": sys.executable, "STAGE": "check", "OUT_DIR": str(out_dir)})
    proc = subprocess.run(["bash", str(LAYER_SYM_WRAPPER)], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "== done virtualfold_layer_symmetry_probe: dry-run check exit 0" in proc.stdout
    assert out_dir.is_dir()


def test_layer_symmetry_probe_wrapper_error_paths(tmp_path: Path) -> None:
    base = _clean_env(tmp_path, {"PY": sys.executable, "OUT_DIR": str(tmp_path / "out")})

    # 1. Card-guard conflict: SF_NODE+SF_CARD alongside SF_REQUIRE_PCI_BUS.
    proc_conflict = subprocess.run(
        ["bash", str(LAYER_SYM_WRAPPER)],
        env={**base, "STAGE": "check", "SF_NODE": "fuse1", "SF_CARD": "h100", "SF_REQUIRE_PCI_BUS": "27:00.0"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_conflict.returncode == 2
    assert "card guard conflict" in proc_conflict.stderr

    # 2. Card-guard conflict with SF_REQUIRE_PCI_BUS_TRIES.
    proc_tries = subprocess.run(
        ["bash", str(LAYER_SYM_WRAPPER)],
        env={**base, "STAGE": "check", "SF_NODE": "fuse1", "SF_CARD": "h100", "SF_REQUIRE_PCI_BUS_TRIES": "5"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_tries.returncode == 2
    assert "card guard conflict" in proc_tries.stderr

    # 3. Incomplete card-guard pair (only SF_NODE or only SF_CARD).
    for partial in ({"SF_NODE": "fuse1"}, {"SF_CARD": "h100"}):
        proc_partial = subprocess.run(
            ["bash", str(LAYER_SYM_WRAPPER)],
            env={**base, "STAGE": "check", **partial},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_partial.returncode == 2
        assert "SF_NODE and SF_CARD" in proc_partial.stderr

    # 4. STAGE=probe outside Slurm (SLURM_JOB_ID unset) exits 2.
    proc_no_slurm = subprocess.run(
        ["bash", str(LAYER_SYM_WRAPPER)],
        env={**base, "STAGE": "probe"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_no_slurm.returncode == 2
    assert "SLURM_JOB_ID" in proc_no_slurm.stderr

    # 5. Invalid STAGE exits 2.
    proc_bad_stage = subprocess.run(
        ["bash", str(LAYER_SYM_WRAPPER)],
        env={**base, "STAGE": "bogus"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad_stage.returncode == 2


def test_ost_score_wrapper_stage_check_and_score_forwarding(tmp_path: Path) -> None:
    out_dir = tmp_path / "ost_check"
    env = _clean_env(tmp_path, {"PY": sys.executable, "STAGE": "check", "OUT_DIR": str(out_dir)})
    proc_check = subprocess.run(["bash", str(OST_SCORE_WRAPPER)], env=env, capture_output=True, text=True, check=False)
    assert proc_check.returncode == 0, f"stdout:\n{proc_check.stdout}\nstderr:\n{proc_check.stderr}"
    assert "== done virtualfold_ost_score: dry-run check exit 0" in proc_check.stdout
    assert out_dir.is_dir()

    # STAGE=score without RUN_DIR exits 2.
    proc_missing = subprocess.run(
        ["bash", str(OST_SCORE_WRAPPER)],
        env=_clean_env(tmp_path, {"PY": sys.executable, "STAGE": "score", "OUT_DIR": str(tmp_path / "ost_err")}),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_missing.returncode == 2
    assert "RUN_DIR" in proc_missing.stderr

    # STAGE=score converts '+' SEEDS to CSV and forwards all flags cleanly with CUDA_VISIBLE_DEVICES="".
    echo_py = tmp_path / "echo_py.sh"
    echo_py.write_text(
        "#!/usr/bin/env bash\n"
        "printf 'CUDA_VISIBLE_DEVICES=%s\\n' \"${CUDA_VISIBLE_DEVICES-<unset>}\"\n"
        "printf '%s\\n' \"$@\"\n",
        encoding="utf-8",
    )
    echo_py.chmod(0o755)
    monlib_dir = tmp_path / "monlib"
    monlib_dir.mkdir()
    run_dir = tmp_path / "run_root"
    ref_cif = tmp_path / "ref.cif"
    ref_cif.write_text("data_ref\n", encoding="utf-8")

    proc_fwd = subprocess.run(
        ["bash", str(OST_SCORE_WRAPPER)],
        env=_clean_env(
            tmp_path,
            {
                "SCORE_PY": str(echo_py),
                "STAGE": "score",
                "MODEL": "af3",
                "ARM": "virtualfold_bf16_force_ooc",
                "CASE": "16k_8wht",
                "SEEDS": "1+2+3",
                "RUN_DIR": str(run_dir),
                "REFERENCE_CIF": str(ref_cif),
                "OST_BIN": "/fake/bin/ost",
                "MONLIB": str(monlib_dir),
                "OST_TIMEOUT_S": "900",
                "PRINT_OST_HELP": "1",
                "RESUME": "1",
                "OST_EXTRA_ARGS": "--threads 4",
            },
        ),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_fwd.returncode == 0, f"stdout:\n{proc_fwd.stdout}\nstderr:\n{proc_fwd.stderr}"
    lines = proc_fwd.stdout.splitlines()
    assert "CUDA_VISIBLE_DEVICES=" in lines
    assert "--seeds" in lines and lines[lines.index("--seeds") + 1] == "1,2,3"
    assert "--out-dir" in lines and lines[lines.index("--out-dir") + 1] == str(run_dir / "ost_score")
    assert "--monlib" in lines and lines[lines.index("--monlib") + 1] == str(monlib_dir)
    assert "--print-ost-help" in lines
    assert "--resume" in lines
    assert "--ost-extra-args=--threads 4" in lines

    # Explicit MONLIB="" disables --monlib even when $SF_DATA/data/ccp4_monlib exists.
    default_monlib = tmp_path / "sf_data" / "data" / "ccp4_monlib"
    default_monlib.mkdir(parents=True, exist_ok=True)
    proc_no_monlib = subprocess.run(
        ["bash", str(OST_SCORE_WRAPPER)],
        env=_clean_env(
            tmp_path,
            {
                "SCORE_PY": str(echo_py),
                "STAGE": "score",
                "RUN_DIR": str(run_dir),
                "REFERENCE_CIF": str(ref_cif),
                "MONLIB": "",
            },
        ),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_no_monlib.returncode == 0, f"stdout:\n{proc_no_monlib.stdout}\nstderr:\n{proc_no_monlib.stderr}"
    assert "--monlib" not in proc_no_monlib.stdout.splitlines()

    # Single-flag OST_EXTRA_ARGS=--rigid-scores flows cleanly through wrapper -> real CLI -> fake ost.
    e2e_run_dir = tmp_path / "e2e_single_flag_run"
    _make_synthetic_run(e2e_run_dir)
    e2e_out_dir = tmp_path / "e2e_single_flag_out"
    e2e_call_log = tmp_path / "e2e_single_flag_calls.jsonl"
    fake_ost = _make_fake_ost(tmp_path, call_log=e2e_call_log)
    proc_single_flag = subprocess.run(
        ["bash", str(OST_SCORE_WRAPPER)],
        env=_clean_env(
            tmp_path,
            {
                "SCORE_PY": sys.executable,
                "STAGE": "score",
                "MODEL": "af3",
                "ARM": "virtualfold_bf16_force_ooc",
                "CASE": "16k_8wht",
                "SEEDS": "1",
                "RUN_DIR": str(e2e_run_dir),
                "REFERENCE_CIF": str(ref_cif),
                "OST_BIN": str(fake_ost),
                "OUT_DIR": str(e2e_out_dir),
                "MONLIB": "",
                "RESUME": "0",
                "OST_EXTRA_ARGS": "--rigid-scores",
            },
        ),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_single_flag.returncode == 0, (
        f"stdout:\n{proc_single_flag.stdout}\nstderr:\n{proc_single_flag.stderr}"
    )
    e2e_calls = [json.loads(line) for line in e2e_call_log.read_text(encoding="utf-8").splitlines()]
    assert len(e2e_calls) == 1
    assert "--rigid-scores" in e2e_calls[0]
    e2e_summary = json.loads((e2e_out_dir / "ost_score_summary.json").read_text(encoding="utf-8"))
    assert e2e_summary["monlib"] is None
    assert e2e_summary["per_seed"][0]["geometry_status"] == "not_requested"


# ------------------------------------------------------------------ score_oligomer_ost.py Tests


def test_score_oligomer_ost_happy_path_two_seeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_dir = tmp_path / "run"
    specs = _make_synthetic_run(run_dir)
    ref_cif = tmp_path / "8wht-assembly1.cif"
    ref_cif.write_text("data_ref\n", encoding="utf-8")
    monlib_dir = tmp_path / "ccp4_monlib"
    monlib_dir.mkdir()
    out_dir = tmp_path / "ost_out"

    call_log = tmp_path / "ost_calls.jsonl"
    fake_ost = _make_fake_ost(tmp_path, call_log=call_log)

    geom_calls: list[tuple[Path, int, int, Path | None]] = []

    def _fake_geom(struct_root: Path, seed: int, top_sample: int, monlib: Path | None) -> dict[str, Any]:
        geom_calls.append((struct_root, seed, top_sample, monlib))
        if seed == 1:
            return {
                "geometry_status": "ok",
                "clashes_top": 2,
                "bond_outliers_top": 1,
                "angle_outliers_top": 3,
                "clashes_max": 4,
                "bond_outliers_max": 2,
                "angle_outliers_max": 5,
            }
        return {
            "geometry_status": "ok",
            "clashes_top": 4,
            "bond_outliers_top": 3,
            "angle_outliers_top": 5,
            "clashes_max": 6,
            "bond_outliers_max": 3,
            "angle_outliers_max": 7,
        }

    monkeypatch.setattr(score_baseline, "_score_geometry_for_seed", _fake_geom)

    rc = score_oligomer_ost.main([
        "--run-dir", str(run_dir),
        "--model", "af3",
        "--arm", "virtualfold_bf16_force_ooc",
        "--case", "16k_8wht",
        "--seeds", "1,2",
        "--reference-cif", str(ref_cif),
        "--ost-bin", str(fake_ost),
        "--monlib", str(monlib_dir),
        "--out-dir", str(out_dir),
        "--ost-extra-args", "--threads 2",
    ])
    assert rc == 0

    # Verify ost CLI invocations picked each seed's top-ranked sample with required flags.
    ost_calls = [json.loads(line) for line in call_log.read_text(encoding="utf-8").splitlines()]
    assert len(ost_calls) == 2
    for idx, seed in enumerate((1, 2)):
        argv = ost_calls[idx]
        assert argv[0] == "compare-structures"
        assert argv[argv.index("-m") + 1] == str(specs[seed]["top_cif"])
        assert argv[argv.index("-r") + 1] == str(ref_cif)
        assert argv[argv.index("-o") + 1] == str(out_dir / f"seed-{seed}_ost.json")
        for flag in ("--fault-tolerant", "--lddt", "--lddt-no-stereochecks", "--bb-lddt", "--qs-score", "--dockq", "--tm-score"):
            assert flag in argv
        assert argv[-2:] == ["--threads", "2"]

    # Verify monkeypatched geometry calls and saved per-seed JSONs.
    assert geom_calls == [
        (specs[1]["struct_root"], 1, 2, monlib_dir),
        (specs[2]["struct_root"], 2, 1, monlib_dir),
    ]
    g1 = json.loads((out_dir / "seed-1_geom.json").read_text(encoding="utf-8"))
    g2 = json.loads((out_dir / "seed-2_geom.json").read_text(encoding="utf-8"))
    assert g1["geometry_status"] == "ok" and g1["clashes_top"] == 2
    assert g2["geometry_status"] == "ok" and g2["clashes_top"] == 4

    # Verify aggregate ost_score_summary.json.
    summary_doc = json.loads((out_dir / "ost_score_summary.json").read_text(encoding="utf-8"))
    assert summary_doc["summary"]["n_seeds"] == 2
    assert summary_doc["summary"]["n_ok"] == 2
    assert summary_doc["summary"]["n_failed"] == 0
    assert summary_doc["summary"]["all_ok"] is True

    m = summary_doc["summary"]["metrics"]
    assert m["tm_score"] == {"n": 2, "median": pytest.approx(0.90), "min": pytest.approx(0.88), "max": pytest.approx(0.92)}
    assert m["lddt"] == {"n": 2, "median": pytest.approx(0.82), "min": pytest.approx(0.80), "max": pytest.approx(0.84)}
    assert m["bb_lddt"] == {"n": 2, "median": pytest.approx(0.86), "min": pytest.approx(0.84), "max": pytest.approx(0.88)}
    assert m["qs_global"] == {"n": 2, "median": pytest.approx(0.77), "min": pytest.approx(0.74), "max": pytest.approx(0.80)}
    assert m["dockq_wave"] == {"n": 2, "median": pytest.approx(0.73), "min": pytest.approx(0.70), "max": pytest.approx(0.76)}
    assert m["clashes_top"] == {"n": 2, "median": 3.0, "min": 2.0, "max": 4.0}
    assert m["bond_outliers_top"] == {"n": 2, "median": 2.0, "min": 1.0, "max": 3.0}
    assert m["angle_outliers_top"] == {"n": 2, "median": 4.0, "min": 3.0, "max": 5.0}

    per_seed = {row["seed"]: row for row in summary_doc["per_seed"]}
    assert per_seed[1]["top_sample"] == 2 and per_seed[1]["chain_mapping"] == {"A": "A", "B": "B"}
    assert per_seed[2]["top_sample"] == 1 and per_seed[2]["rmsd"] == pytest.approx(2.10)
    stdout = capsys.readouterr().out
    assert "Summary: 2/2 ok (0 failed)" in stdout


def test_score_oligomer_ost_failure_writes_summary_and_exits_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "run"
    _make_synthetic_run(run_dir)
    ref_cif = tmp_path / "8wht-assembly1.cif"
    ref_cif.write_text("data_ref\n", encoding="utf-8")
    out_dir = tmp_path / "ost_fail"
    call_log = tmp_path / "ost_calls_fail.jsonl"
    fake_ost = _make_fake_ost(tmp_path, call_log=call_log, fail_on_substr="seed-2")

    # 1. ost fails on seed 2 -> still writes ost_score_summary.json and exits 1.
    rc = score_oligomer_ost.main([
        "--run-dir", str(run_dir),
        "--case", "16k_8wht",
        "--seeds", "1,2",
        "--reference-cif", str(ref_cif),
        "--ost-bin", str(fake_ost),
        "--out-dir", str(out_dir),
    ])
    assert rc == 1
    summary_path = out_dir / "ost_score_summary.json"
    assert summary_path.is_file()
    doc = json.loads(summary_path.read_text(encoding="utf-8"))
    assert doc["summary"]["n_seeds"] == 2
    assert doc["summary"]["n_ok"] == 1
    assert doc["summary"]["n_failed"] == 1
    assert doc["summary"]["all_ok"] is False
    by_seed = {r["seed"]: r for r in doc["per_seed"]}
    assert by_seed[1]["status"] == "ok" and by_seed[1]["ost_status"] == "ok"
    assert by_seed[2]["status"] == "error" and by_seed[2]["ost_returncode"] == 1
    assert "fake ost failure" in (by_seed[2]["error"] or "")

    # 2. ost passes on seed 1, but geometry fails when --monlib is passed -> exits 1 and writes summary.
    out_dir_geom_fail = tmp_path / "ost_geom_fail"
    monlib_dir = tmp_path / "monlib"
    monlib_dir.mkdir()
    monkeypatch.setattr(
        score_baseline,
        "_score_geometry_for_seed",
        lambda *_a, **_kw: {"geometry_status": "skipped: missing monomer"},
    )
    rc_geom = score_oligomer_ost.main([
        "--run-dir", str(run_dir),
        "--case", "16k_8wht",
        "--seeds", "1",
        "--reference-cif", str(ref_cif),
        "--ost-bin", str(fake_ost),
        "--monlib", str(monlib_dir),
        "--out-dir", str(out_dir_geom_fail),
    ])
    assert rc_geom == 1
    doc_g = json.loads((out_dir_geom_fail / "ost_score_summary.json").read_text(encoding="utf-8"))
    assert doc_g["summary"]["n_ok"] == 0 and doc_g["summary"]["n_failed"] == 1
    assert doc_g["per_seed"][0]["ost_status"] == "ok"
    assert doc_g["per_seed"][0]["geometry_status"] == "skipped: missing monomer"

    # 3. SystemExit raised inside _score_geometry_for_seed on seed 1 is caught,
    #    continues to seed 2, writes ost_score_summary.json, and exits 1.
    out_dir_sysexit = tmp_path / "ost_geom_sysexit"
    call_log_ok = tmp_path / "ost_calls_sysexit.jsonl"
    fake_ost_ok = _make_fake_ost(tmp_path, call_log=call_log_ok)
    geom_seen_seeds: list[int] = []

    def _geom_sysexit_seed1(_sr: Path, seed: int, _top: int, _ml: Path | None) -> dict[str, Any]:
        geom_seen_seeds.append(seed)
        if seed == 1:
            raise SystemExit("no model file seed-1_sample-0")
        return {
            "geometry_status": "ok",
            "clashes_top": 0,
            "bond_outliers_top": 0,
            "angle_outliers_top": 0,
            "clashes_max": 0,
            "bond_outliers_max": 0,
            "angle_outliers_max": 0,
        }

    monkeypatch.setattr(score_baseline, "_score_geometry_for_seed", _geom_sysexit_seed1)
    rc_sysexit = score_oligomer_ost.main([
        "--run-dir", str(run_dir),
        "--case", "16k_8wht",
        "--seeds", "1,2",
        "--reference-cif", str(ref_cif),
        "--ost-bin", str(fake_ost_ok),
        "--monlib", str(monlib_dir),
        "--out-dir", str(out_dir_sysexit),
    ])
    assert rc_sysexit == 1
    assert geom_seen_seeds == [1, 2]
    doc_se = json.loads((out_dir_sysexit / "ost_score_summary.json").read_text(encoding="utf-8"))
    assert doc_se["summary"]["n_seeds"] == 2
    assert doc_se["summary"]["n_ok"] == 1
    assert doc_se["summary"]["n_failed"] == 1
    by_seed_se = {r["seed"]: r for r in doc_se["per_seed"]}
    assert by_seed_se[1]["status"] == "error"
    assert "no model file seed-1_sample-0" in by_seed_se[1]["geometry_status"]
    assert by_seed_se[2]["status"] == "ok" and by_seed_se[2]["geometry_status"] == "ok"


def test_score_oligomer_ost_print_help(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    call_log = tmp_path / "ost_help_calls.jsonl"
    fake_ost = _make_fake_ost(tmp_path, call_log=call_log)

    # --print-ost-help-only exits 0 without requiring --run-dir/--case/--reference-cif.
    rc_only = score_oligomer_ost.main(["--ost-bin", str(fake_ost), "--print-ost-help-only"])
    assert rc_only == 0
    out_only = capsys.readouterr().out
    assert "usage: ost compare-structures" in out_only

    # --print-ost-help prints help and then proceeds to score seed 1.
    run_dir = tmp_path / "run"
    _make_synthetic_run(run_dir)
    ref_cif = tmp_path / "ref.cif"
    ref_cif.write_text("data_ref\n", encoding="utf-8")
    out_dir = tmp_path / "ost_help_score"
    rc_both = score_oligomer_ost.main([
        "--run-dir", str(run_dir),
        "--case", "16k_8wht",
        "--seeds", "1",
        "--reference-cif", str(ref_cif),
        "--ost-bin", str(fake_ost),
        "--out-dir", str(out_dir),
        "--print-ost-help",
    ])
    assert rc_both == 0
    out_both = capsys.readouterr().out
    assert "usage: ost compare-structures" in out_both
    assert "Summary: 1/1 ok (0 failed)" in out_both

    # Broken ost binary returning nonzero with stderr exits 1 under --print-ost-help-only.
    broken_ost = tmp_path / "broken_ost"
    broken_ost.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "print('broken shared library libost.so', file=sys.stderr)\n"
        "raise SystemExit(2)\n",
        encoding="utf-8",
    )
    broken_ost.chmod(0o755)
    rc_broken = score_oligomer_ost.main(["--ost-bin", str(broken_ost), "--print-ost-help-only"])
    assert rc_broken == 1
    out_broken = capsys.readouterr().out
    assert "broken shared library libost.so" in out_broken


def test_score_oligomer_ost_resume_skips_valid_and_reruns_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "run"
    _make_synthetic_run(run_dir)
    ref_cif = tmp_path / "ref.cif"
    ref_cif.write_text("data_ref\n", encoding="utf-8")
    monlib_dir = tmp_path / "monlib"
    monlib_dir.mkdir()
    out_dir = tmp_path / "ost_resume"
    out_dir.mkdir(parents=True)

    # Pre-seed valid seed-1 ost + geom JSONs (must be reused without calling ost or geometry).
    (out_dir / "seed-1_ost.json").write_text(
        json.dumps({
            "status": "SUCCESS",
            "lddt": 0.91,
            "bb_lddt": 0.93,
            "qs_global": 0.89,
            "qs_best": 0.90,
            "dockq_wave": 0.85,
            "dockq_ave": 0.83,
            "tm_score": 0.95,
            "rmsd": 0.90,
            "chain_mapping": {"A": "A"},
        }),
        encoding="utf-8",
    )
    (out_dir / "seed-1_geom.json").write_text(
        json.dumps({
            "geometry_status": "ok",
            "clashes_top": 0,
            "bond_outliers_top": 0,
            "angle_outliers_top": 1,
            "clashes_max": 0,
            "bond_outliers_max": 0,
            "angle_outliers_max": 1,
        }),
        encoding="utf-8",
    )
    # Pre-seed ERROR seed-2 ost JSON (must NOT be skipped by --resume).
    (out_dir / "seed-2_ost.json").write_text(json.dumps({"status": "ERROR", "tm_score": 0.0}), encoding="utf-8")

    call_log = tmp_path / "ost_resume_calls.jsonl"
    fake_ost = _make_fake_ost(tmp_path, call_log=call_log)

    geom_called_seeds: list[int] = []

    def _fake_geom(_struct_root: Path, seed: int, _top_sample: int, _monlib: Path | None) -> dict[str, Any]:
        geom_called_seeds.append(seed)
        return {
            "geometry_status": "ok",
            "clashes_top": 1,
            "bond_outliers_top": 0,
            "angle_outliers_top": 2,
            "clashes_max": 1,
            "bond_outliers_max": 0,
            "angle_outliers_max": 2,
        }

    monkeypatch.setattr(score_baseline, "_score_geometry_for_seed", _fake_geom)

    rc = score_oligomer_ost.main([
        "--run-dir", str(run_dir),
        "--case", "16k_8wht",
        "--seeds", "1,2",
        "--reference-cif", str(ref_cif),
        "--ost-bin", str(fake_ost),
        "--monlib", str(monlib_dir),
        "--out-dir", str(out_dir),
        "--resume",
    ])
    assert rc == 0

    # Only seed 2 invoked ost and geometry; seed 1 was resumed from disk.
    ost_calls = [json.loads(line) for line in call_log.read_text(encoding="utf-8").splitlines()]
    assert len(ost_calls) == 1
    assert "seed-2" in ost_calls[0][ost_calls[0].index("-m") + 1]
    assert geom_called_seeds == [2]

    doc = json.loads((out_dir / "ost_score_summary.json").read_text(encoding="utf-8"))
    by_seed = {r["seed"]: r for r in doc["per_seed"]}
    assert by_seed[1]["ost_resumed"] is True and by_seed[1]["geom_resumed"] is True
    assert by_seed[1]["tm_score"] == pytest.approx(0.95)
    assert by_seed[2]["ost_resumed"] is False and by_seed[2]["geom_resumed"] is False
    assert by_seed[2]["tm_score"] == pytest.approx(0.88)


def _write_multichain_ca_cif(path: Path, chain_ids: list[str], *, n_res: int = 4) -> None:
    lines = [
        "data_multi",
        "#",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_asym_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    atom_id = 1
    for c_idx, cid in enumerate(chain_ids):
        for r_idx in range(1, n_res + 1):
            lines.append(
                f"ATOM {atom_id} C CA ALA {cid} {r_idx} . "
                f"{r_idx * 3.8:.3f} {c_idx * 10.0:.3f} 0.000 {r_idx} {cid} 1"
            )
            atom_id += 1
    lines.append("#")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_score_oligomer_ost_stereochecks_and_broken_links_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "run"
    _make_synthetic_run(run_dir)
    ref_cif = tmp_path / "ref.cif"
    ref_cif.write_text("data_ref\n", encoding="utf-8")
    monlib_dir = tmp_path / "monlib"
    monlib_dir.mkdir()
    out_dir = tmp_path / "ost_stereo"
    out_dir.mkdir(parents=True)

    # Pre-seed a non-stereochecked cache: --resume --stereochecks must ignore it and rerun ost.
    (out_dir / "seed-1_ost.json").write_text(
        json.dumps({
            "status": "SUCCESS",
            "arguments": {"lddt_no_stereochecks": True},
            "lddt": 0.99,
            "bb_lddt": 0.99,
            "tm_score": 0.99,
        }),
        encoding="utf-8",
    )

    call_log = tmp_path / "ost_stereo_calls.jsonl"
    fake_ost = tmp_path / "fake_ost_stereo"
    fake_ost.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        f"CALL_LOG = Path({str(call_log)!r})\n"
        "args = sys.argv[1:]\n"
        "with CALL_LOG.open('a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps(args) + '\\n')\n"
        "out_path = Path(args[args.index('-o') + 1])\n"
        "payload = {\n"
        "    'status': 'SUCCESS',\n"
        "    'arguments': {'lddt_no_stereochecks': '--lddt-no-stereochecks' in args},\n"
        "    'lddt': 0.51,\n"
        "    'bb_lddt': 0.70,\n"
        "    'qs_global': 0.14,\n"
        "    'qs_best': 0.18,\n"
        "    'dockq_wave': 0.38,\n"
        "    'dockq_ave': 0.34,\n"
        "    'tm_score': 0.27,\n"
        "    'model_clashes': ['c1', 'c2', 'c3'],\n"
        "    'model_bad_bonds': ['b1'],\n"
        "    'model_bad_angles': [],\n"
        "}\n"
        "out_path.write_text(json.dumps(payload), encoding='utf-8')\n",
        encoding="utf-8",
    )
    fake_ost.chmod(0o755)

    geom_kwargs: list[dict[str, Any]] = []

    def _fake_geom(
        _sr: Path,
        _seed: int,
        _top: int,
        _ml: Path | None,
        *,
        allow_broken_polymer_links: bool = False,
    ) -> dict[str, Any]:
        geom_kwargs.append({"allow_broken_polymer_links": allow_broken_polymer_links})
        return {
            "geometry_status": "ok",
            "repaired_polymer_links": 2,
            "clashes_top": 10,
            "bond_outliers_top": 2,
            "angle_outliers_top": 4,
            "clashes_max": 12,
            "bond_outliers_max": 3,
            "angle_outliers_max": 5,
        }

    monkeypatch.setattr(score_baseline, "_score_geometry_for_seed", _fake_geom)

    rc = score_oligomer_ost.main([
        "--run-dir", str(run_dir),
        "--case", "16k_8wht",
        "--seeds", "1",
        "--reference-cif", str(ref_cif),
        "--ost-bin", str(fake_ost),
        "--monlib", str(monlib_dir),
        "--out-dir", str(out_dir),
        "--stereochecks",
        "--allow-broken-polymer-links",
        "--resume",
    ])
    assert rc == 0
    calls = [json.loads(line) for line in call_log.read_text(encoding="utf-8").splitlines()]
    assert len(calls) == 1
    assert "--lddt" in calls[0]
    assert "--lddt-no-stereochecks" not in calls[0]
    assert geom_kwargs == [{"allow_broken_polymer_links": True}]

    summary = json.loads((out_dir / "ost_score_summary.json").read_text(encoding="utf-8"))
    assert summary["ost_stereochecks"] is True
    assert summary["allow_broken_polymer_links"] is True
    row = summary["per_seed"][0]
    assert row["ost_resumed"] is False
    assert row["lddt"] == pytest.approx(0.51)
    assert row["ost_model_clashes"] == 3
    assert row["ost_model_bad_bonds"] == 1
    assert row["ost_model_bad_angles"] == 0
    assert row["repaired_polymer_links"] == 2


def test_score_oligomer_ost_usalign_chain_map_and_skip_tm(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    specs = _make_synthetic_run(run_dir, case="32k_9e7z")
    mdl_chains = ["A", "B", "C", "D", "E", "F", "G", "H"]
    ref_chains = ["A", "A-2", "A-3", "A-4", "A-5", "A-6", "A-7", "A-8"]
    _write_multichain_ca_cif(specs[1]["top_cif"], mdl_chains)
    ref_cif = tmp_path / "9e7z-assembly1.cif"
    _write_multichain_ca_cif(ref_cif, ref_chains)

    # Fake USalign pairs only 2 of 8 identical chains so scalable greedy completion fills the remaining 6.
    usalign_log = tmp_path / "usalign_calls.jsonl"
    fake_usalign = tmp_path / "fake_usalign"
    fake_usalign.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        f"LOG = Path({str(usalign_log)!r})\n"
        "args = sys.argv[1:]\n"
        "with LOG.open('a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps(args) + '\\n')\n"
        "pred, ref = args[0], args[1]\n"
        "print(f'{pred}:1,A:1,B\\t{ref}:1,A:1,A-2\\t0.6100\\t0.6200\\t4.50\\t0\\t0\\t0\\t32\\t32\\t24')\n",
        encoding="utf-8",
    )
    fake_usalign.chmod(0o755)

    ost_log = tmp_path / "ost_calls.jsonl"
    fake_ost = _make_fake_ost(tmp_path, call_log=ost_log)
    out_dir = tmp_path / "ost_fast"

    rc = score_oligomer_ost.main([
        "--run-dir", str(run_dir),
        "--case", "32k_9e7z",
        "--seeds", "1",
        "--reference-cif", str(ref_cif),
        "--ost-bin", str(fake_ost),
        "--out-dir", str(out_dir),
        "--usalign-chain-map",
        "--usalign-bin", str(fake_usalign),
        "--usalign-fast",
        "--skip-ost-tm-score",
    ])
    assert rc == 0

    u_calls = [json.loads(line) for line in usalign_log.read_text(encoding="utf-8").splitlines()]
    assert len(u_calls) == 1
    assert "-mm" in u_calls[0] and "-ter" in u_calls[0] and "-fast" in u_calls[0]

    o_calls = [json.loads(line) for line in ost_log.read_text(encoding="utf-8").splitlines()]
    assert len(o_calls) == 1
    assert "--tm-score" not in o_calls[0]
    c_idx = o_calls[0].index("-c")
    o_idx = o_calls[0].index("-o")
    injected = o_calls[0][c_idx + 1 : o_idx]
    assert len(injected) == 8
    assert injected[:2] == ["A:A", "A-2:B"]

    summary = json.loads((out_dir / "ost_score_summary.json").read_text(encoding="utf-8"))
    assert summary["skip_ost_tm_score"] is True
    assert summary["usalign_chain_map"] is True
    row = summary["per_seed"][0]
    assert row["usalign_status"] == "ok"
    assert row["usalign_tm_score"] == pytest.approx(0.62)
    assert row["usalign_rmsd"] == pytest.approx(4.5)
    assert row["usalign_ca_lddt"] == pytest.approx(1.0)
    assert row["usalign_mapped_chains"] == 8
    assert summary["summary"]["metrics"]["usalign_tm_score"]["median"] == pytest.approx(0.62)

    # Second run with --resume reuses seed-1_usalign.json without re-invoking USalign.
    rc2 = score_oligomer_ost.main([
        "--run-dir", str(run_dir),
        "--case", "32k_9e7z",
        "--seeds", "1",
        "--reference-cif", str(ref_cif),
        "--ost-bin", str(fake_ost),
        "--out-dir", str(out_dir),
        "--usalign-chain-map",
        "--usalign-bin", str(fake_usalign),
        "--usalign-fast",
        "--skip-ost-tm-score",
        "--resume",
    ])
    assert rc2 == 0
    assert len(usalign_log.read_text(encoding="utf-8").splitlines()) == 1


def test_ost_score_wrapper_new_env_forwarding(tmp_path: Path) -> None:
    echo_py = tmp_path / "echo_py.sh"
    echo_py.write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"$@\"\n", encoding="utf-8")
    echo_py.chmod(0o755)
    ref_cif = tmp_path / "ref.cif"
    ref_cif.write_text("data_ref\n", encoding="utf-8")

    proc = subprocess.run(
        ["bash", str(OST_SCORE_WRAPPER)],
        env=_clean_env(
            tmp_path,
            {
                "SCORE_PY": str(echo_py),
                "STAGE": "score",
                "RUN_DIR": str(tmp_path / "run"),
                "REFERENCE_CIF": str(ref_cif),
                "MONLIB": "",
                "OST_STEREOCHECKS": "1",
                "OST_SKIP_TM_SCORE": "1",
                "ALLOW_BROKEN_POLYMER_LINKS": "1",
                "USALIGN_CHAIN_MAP": "1",
                "USALIGN_BIN": "/fake/USalign",
                "USALIGN_FAST": "1",
                "USALIGN_TIMEOUT_S": "900",
            },
        ),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    lines = proc.stdout.splitlines()
    assert "--stereochecks" in lines
    assert "--skip-ost-tm-score" in lines
    assert "--allow-broken-polymer-links" in lines
    assert "--usalign-chain-map" in lines
    assert "--usalign-bin" in lines and lines[lines.index("--usalign-bin") + 1] == "/fake/USalign"
    assert "--usalign-fast" in lines
    assert "--usalign-timeout-s" in lines and lines[lines.index("--usalign-timeout-s") + 1] == "900"
