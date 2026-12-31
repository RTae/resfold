"""Offline unit and integration tests for unmodified official model baseline tooling."""

from __future__ import annotations

import configparser
import csv
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.accuracy import score_structures
from tools.official_baseline import _common, af3, bioir, boltz2, openfold3, score_baseline

REPO = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO / "tools" / "official_baseline"
RUNNER_SH = REPO / "benchmarks" / "accuracy" / "run_official_baseline.sh"
JOB_SH = REPO / "benchmarks" / "cluster" / "official_baseline_job.sh"
SETUP_JOB_SH = REPO / "benchmarks" / "cluster" / "setup_official_af3_venv_job.sh"
SETUP_B2_JOB_SH = REPO / "benchmarks" / "cluster" / "setup_official_boltz2_venv_job.sh"
SETUP_BIOIR_JOB_SH = REPO / "benchmarks" / "cluster" / "setup_official_bioir_venv_job.sh"


def _git(repo_dir: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _init_temp_git_repo(repo_dir: Path, filename: str = "README.md") -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(repo_dir)], check=True)
    _git(repo_dir, "config", "user.name", "ResFold Test")
    _git(repo_dir, "config", "user.email", "test@resfold.invalid")
    (repo_dir / filename).write_text("official baseline test\n", encoding="utf-8")
    _git(repo_dir, "add", filename)
    _git(repo_dir, "commit", "-q", "-m", "init")
    return _git(repo_dir, "rev-parse", "HEAD")


def _build_protein_cif(chains: list[tuple[str, str, int]], *, include_water: bool = False) -> str:
    lines = [
        "data_synthetic",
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
    for c_idx, (cid, comp, count) in enumerate(chains):
        for r_idx in range(1, count + 1):
            x = float(r_idx * 3.8)
            y = float(c_idx * 10.0)
            for atom_name, elem, dz in (("N", "N", 0.0), ("CA", "C", 0.5), ("C", "C", 1.0)):
                lines.append(
                    f"ATOM {atom_id} {elem} {atom_name} {comp} {cid} {r_idx} . "
                    f"{x:.3f} {y:.3f} {dz:.3f} {r_idx} {cid} 1"
                )
                atom_id += 1
    if include_water:
        lines.append(f"HETATM {atom_id} O O HOH Z . . 25.000 25.000 25.000 99 Z 1")
    lines.append("#")
    return "\n".join(lines) + "\n"


def _write_fake_usalign(path: Path) -> Path:
    script = (
        "#!" + sys.executable + "\n"
        "import sys\n"
        "pred, ref = sys.argv[1], sys.argv[2]\n"
        "print(f'{pred}:A\\t{ref}:A\\t0.9500\\t0.9600\\t0.420\\t0.0\\t0.0\\t0.0\\t4\\t4\\t4')\n"
    )
    path.write_text(script, encoding="utf-8")
    path.chmod(0o755)
    return path


def _write_structure_tree(seed_dir: Path, name: str, seed: int, cif_text: str) -> None:
    struct_root = seed_dir / "structures" / name
    sample0_dir = struct_root / f"seed-{seed}_sample-0"
    sample1_dir = struct_root / f"seed-{seed}_sample-1"
    sample0_dir.mkdir(parents=True, exist_ok=True)
    sample1_dir.mkdir(parents=True, exist_ok=True)
    (sample0_dir / f"{name}_seed-{seed}_sample-0_model.cif").write_text(cif_text, encoding="utf-8")
    (sample1_dir / f"{name}_seed-{seed}_sample-1_model.cif").write_text(cif_text, encoding="utf-8")
    with (struct_root / f"{name}_ranking_scores.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seed", "sample", "ranking_score"])
        writer.writerow([seed, 0, 0.72])
        writer.writerow([seed, 1, 0.91])


def test_gitmodules_and_gitlinks_match_official_sources() -> None:
    gitmodules = REPO / ".gitmodules"
    assert gitmodules.is_file()
    cp = configparser.ConfigParser()
    cp.read(gitmodules, encoding="utf-8")
    by_path = {cp.get(sec, "path"): (sec, cp.get(sec, "url")) for sec in cp.sections()}

    stage_out = _git(REPO, "ls-files", "--stage", "benchmarks-models/")
    staged: dict[str, tuple[str, str]] = {}
    for line in stage_out.splitlines():
        meta, path = line.split("\t", 1)
        mode, sha, _stage = meta.split()
        staged[path] = (mode, sha)

    for key, src in _common.OFFICIAL_SOURCES.items():
        assert src["path"] in by_path, f"Missing {src['path']} in .gitmodules"
        sec, url = by_path[src["path"]]
        assert sec == f'submodule "{Path(src["path"]).name}"'
        assert url == src["url"]
        assert staged.get(src["path"]) == ("160000", src["commit"]), f"Bad gitlink for {key}"


def test_verify_git_checkout_strict_and_dirty_rules(tmp_path: Path) -> None:
    repo_dir = tmp_path / "upstream_repo"
    head = _init_temp_git_repo(repo_dir)

    clean = _common.verify_git_checkout(repo_dir, head)
    assert clean["pinned_match"] is True
    assert clean["commit"] == head
    assert clean["dirty"] is False

    wrong_commit = "0" * 40
    with pytest.raises(RuntimeError, match="expected pinned commit"):
        _common.verify_git_checkout(repo_dir, wrong_commit)

    unpinned_wrong = _common.verify_git_checkout(repo_dir, wrong_commit, allow_unpinned=True)
    assert unpinned_wrong["pinned_match"] is False

    (repo_dir / "README.md").write_text("modified\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="modified tracked files"):
        _common.verify_git_checkout(repo_dir, head)

    unpinned_dirty = _common.verify_git_checkout(repo_dir, head, allow_unpinned=True)
    assert unpinned_dirty["dirty"] is True
    assert unpinned_dirty["pinned_match"] is False


def test_common_helpers_timing_errors_conflicts_and_memory_separation(tmp_path: Path) -> None:
    assert _common.timing_summary([], warmup=False) == {
        "cold_s": None,
        "warm_seconds": [],
        "warm_median_s": None,
        "warm_spread_pct": None,
        "executions_s": [],
    }
    cold_only = _common.timing_summary([5.0], warmup=False)
    assert cold_only["cold_s"] == 5.0
    assert cold_only["warm_median_s"] is None
    assert cold_only["warm_spread_pct"] is None

    warm = _common.timing_summary([10.0, 2.0, 4.0, 3.0], warmup=True)
    assert warm["cold_s"] == 10.0
    assert warm["warm_seconds"] == [2.0, 4.0, 3.0]
    assert warm["warm_median_s"] == 3.0
    assert warm["warm_spread_pct"] == pytest.approx((4.0 - 2.0) / 3.0 * 100.0)

    assert _common.classify_exception(RuntimeError("CUDA out of memory"))[2] == _common.EXIT_OOM
    assert _common.classify_exception(RuntimeError("RESOURCE_EXHAUSTED"))[0] == "oom"
    assert _common.classify_exception(ValueError("Model wrote NaN coordinates")) == (
        "nonfinite",
        "Model wrote NaN coordinates",
        _common.EXIT_NONFINITE,
    )
    assert _common.classify_exception(FileNotFoundError("missing weights"))[0] == "setup"
    assert _common.classify_exception(RuntimeError("unexpected failure"))[2] == _common.EXIT_ERROR

    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    assert not _common.has_output_conflict(empty_dir)
    assert _common.refuse_existing_dir(empty_dir) == empty_dir

    non_empty = tmp_path / "non_empty"
    non_empty.mkdir()
    (non_empty / "a.txt").write_text("x", encoding="utf-8")
    assert _common.has_output_conflict(non_empty)
    with pytest.raises(FileExistsError):
        _common.refuse_existing_dir(non_empty)

    reg_file = tmp_path / "file.txt"
    reg_file.write_text("x", encoding="utf-8")
    assert _common.has_output_conflict(reg_file)
    with pytest.raises(FileExistsError):
        _common.refuse_existing_dir(reg_file)

    link_path = tmp_path / "link_dir"
    link_path.symlink_to(empty_dir)
    assert _common.has_output_conflict(link_path)
    with pytest.raises(FileExistsError):
        _common.refuse_existing_dir(link_path)

    xla_mem = _common.unified_memory_block(xla_peak_in_use_gib=12.5)
    pt_mem = _common.unified_memory_block(peak_allocated_gib=18.0, peak_reserved_gib=20.0)
    xla_rec = _common.unified_record(
        program="native-alphafold3",
        model="af3",
        target="7NU0",
        seed=1,
        status="fit",
        failure_class=None,
        first_error_line=None,
        precision="official",
        allocator="xla default",
        memory_counter="xla.peak_bytes_in_use",
        memory_region="compiled_forward",
        gpu={"available": False},
        workload={"samples": 5},
        tokens=100,
        padded_tokens=128,
        atoms=800,
        input_sha256="abc",
        weights_path="/weights/af3.bin.zst",
        weights_sha256="def",
        repo_root=str(REPO),
        official_repo={"pinned_match": True},
        timing_s=warm,
        memory_gib=xla_mem,
        coords_finite=True,
        structures=[],
        ranking_csv=None,
    )
    pt_rec = _common.unified_record(
        program="native-boltz2",
        model="boltz2",
        target="7NU0",
        seed=1,
        status="fit",
        failure_class=None,
        first_error_line=None,
        precision="bf16-mixed",
        allocator="pytorch default",
        memory_counter="torch.cuda.max_memory_allocated",
        memory_region="predict_step",
        gpu={"available": False},
        workload={"samples": 5},
        tokens=100,
        padded_tokens=None,
        atoms=800,
        input_sha256="abc",
        weights_path="/weights/b2.ckpt",
        weights_sha256="def",
        repo_root=str(REPO),
        official_repo={"pinned_match": True},
        timing_s=cold_only,
        memory_gib=pt_mem,
        coords_finite=True,
        structures=[],
        ranking_csv=None,
    )
    assert xla_rec["memory_gib"]["xla_peak_in_use_gib"] == 12.5
    assert xla_rec["memory_gib"]["peak_allocated_gib"] is None
    assert pt_rec["memory_gib"]["peak_allocated_gib"] == 18.0
    assert pt_rec["memory_gib"]["xla_peak_in_use_gib"] is None

    status_out = _common.write_json_atomic(tmp_path / "status.json", _common.unified_status(xla_rec))
    loaded = json.loads(status_out.read_text(encoding="utf-8"))
    assert loaded["xla_peak_in_use_gib"] == 12.5
    assert loaded["allocated_peak_gib"] is None


@pytest.mark.parametrize(
    ("script", "input_flag", "repo_flag", "default_precision", "alt_precision"),
    [
        ("af3.py", "--fold-input", "--af3-repo", "official", "fp32"),
        ("boltz2.py", "--input-yaml", "--boltz-repo", "bf16-mixed", "32-true"),
        ("openfold3.py", "--query-json", "--of3-repo", "32-true", "bf16-mixed"),
    ],
)
def test_adapters_dry_run_precisions_and_refusals(
    tmp_path: Path,
    script: str,
    input_flag: str,
    repo_flag: str,
    default_precision: str,
    alt_precision: str,
) -> None:
    src_repo = tmp_path / f"repo_{script[:-3]}"
    _init_temp_git_repo(src_repo)
    input_file = tmp_path / "input.json"
    input_file.write_text("{}\n", encoding="utf-8")
    out_dir = tmp_path / "dry_out"

    proc_default = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / script),
            input_flag,
            str(input_file),
            repo_flag,
            str(src_repo),
            "--out-dir",
            str(out_dir),
            "--target",
            "T1",
            "--allow-unpinned",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_default.returncode == 0, proc_default.stderr
    plan = json.loads(proc_default.stdout)
    assert plan["dry_run"] is True
    assert plan["precision"] == default_precision
    assert not out_dir.exists()
    if script == "af3.py":
        assert plan["bfloat16_config"] == "all"

    proc_alt = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / script),
            input_flag,
            str(input_file),
            repo_flag,
            str(src_repo),
            "--out-dir",
            str(out_dir),
            "--target",
            "T1",
            "--precision",
            alt_precision,
            "--allow-unpinned",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_alt.returncode == 0, proc_alt.stderr
    alt_plan = json.loads(proc_alt.stdout)
    assert alt_plan["precision"] == alt_precision
    if script == "af3.py":
        assert alt_plan["bfloat16_config"] == "none"

    proc_missing = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / script),
            input_flag,
            str(tmp_path / "does_not_exist.json"),
            repo_flag,
            str(src_repo),
            "--out-dir",
            str(out_dir),
            "--target",
            "T1",
            "--allow-unpinned",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_missing.returncode != 0

    existing_out = tmp_path / "existing_out"
    existing_out.mkdir()
    (existing_out / "keep.txt").write_text("do not overwrite\n", encoding="utf-8")
    proc_conflict = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / script),
            input_flag,
            str(input_file),
            repo_flag,
            str(src_repo),
            "--out-dir",
            str(existing_out),
            "--target",
            "T1",
            "--allow-unpinned",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_conflict.returncode != 0


def test_crop_reference_cif_slices_chains_and_residues(tmp_path: Path) -> None:
    full_cif = tmp_path / "9xyz-assembly1.cif"
    full_cif.write_text(_build_protein_cif([("A", "ALA", 6), ("B", "GLY", 5)], include_water=True), encoding="utf-8")

    fold_input = tmp_path / "fold_input.json"
    fold_input.write_text(
        json.dumps(
            {
                "name": "9xyz_crop",
                "sequences": [
                    {"protein": {"id": "A", "sequence": "AAA"}},
                    {"protein": {"id": "B", "sequence": "GG"}},
                ],
            }
        ),
        encoding="utf-8",
    )
    out_cif = tmp_path / "refs" / "cropped.cif"
    score_baseline.crop_reference_cif(full_cif, fold_input, out_cif)

    parsed = score_structures.polymer_ca(out_cif, "label")
    assert set(parsed.keys()) == {("1", "A"), ("1", "B")}
    assert set(parsed[("1", "A")].keys()) == {"1", "2", "3"}
    assert set(parsed[("1", "B")].keys()) == {"1", "2"}
    assert "HOH" not in out_cif.read_text(encoding="utf-8")


def test_score_baseline_end_to_end_and_partial_failures(tmp_path: Path) -> None:
    cif_text = _build_protein_cif([("A", "ALA", 4)])
    ref_cif = tmp_path / "ref.cif"
    ref_cif.write_text(cif_text, encoding="utf-8")
    fold_json = tmp_path / "target_t1.json"
    fold_json.write_text(json.dumps({"name": "T1"}), encoding="utf-8")

    targets_tsv = tmp_path / "targets.tsv"
    targets_tsv.write_text(f"T1\t{fold_json}\t{ref_cif}\n", encoding="utf-8")

    usalign_bin = _write_fake_usalign(tmp_path / "mock_usalign")
    baseline_root = tmp_path / "baseline"

    # af3: fit + XLA peak
    af3_seed = baseline_root / "af3" / "T1" / "seed-1"
    _write_structure_tree(af3_seed, "t1", 1, cif_text)
    af3_rec = _common.unified_record(
        program="native-alphafold3",
        model="af3",
        target="T1",
        seed=1,
        status="fit",
        failure_class=None,
        first_error_line=None,
        precision="official",
        allocator="xla default",
        memory_counter="xla.peak_bytes_in_use",
        memory_region="compiled_forward",
        gpu={"available": False},
        workload={"samples": 2},
        tokens=4,
        padded_tokens=16,
        atoms=12,
        input_sha256="111",
        weights_path="/w/af3.bin.zst",
        weights_sha256="222",
        repo_root=str(REPO),
        official_repo={"pinned_match": True},
        timing_s=_common.timing_summary([12.5], warmup=False),
        memory_gib=_common.unified_memory_block(xla_peak_in_use_gib=22.25),
        coords_finite=True,
        structures=[],
        ranking_csv=None,
    )
    _common.write_json_atomic(af3_seed / "record.json", af3_rec)
    _common.write_json_atomic(af3_seed / "status.json", _common.unified_status(af3_rec))

    # boltz2: fit + PyTorch peak
    b2_seed = baseline_root / "boltz2" / "T1" / "seed-1"
    _write_structure_tree(b2_seed, "T1", 1, cif_text)
    b2_rec = _common.unified_record(
        program="native-boltz2",
        model="boltz2",
        target="T1",
        seed=1,
        status="fit",
        failure_class=None,
        first_error_line=None,
        precision="bf16-mixed",
        allocator="pytorch default",
        memory_counter="torch.cuda.max_memory_allocated",
        memory_region="predict_step",
        gpu={"available": False},
        workload={"samples": 2},
        tokens=4,
        padded_tokens=None,
        atoms=12,
        input_sha256="111",
        weights_path="/w/boltz2_conf.ckpt",
        weights_sha256="222",
        repo_root=str(REPO),
        official_repo={"pinned_match": True},
        timing_s=_common.timing_summary([6.0, 2.0, 3.0], warmup=True),
        memory_gib=_common.unified_memory_block(peak_allocated_gib=14.5, peak_reserved_gib=16.0),
        coords_finite=True,
        structures=[],
        ranking_csv=None,
    )
    _common.write_json_atomic(b2_seed / "record.json", b2_rec)
    _common.write_json_atomic(b2_seed / "status.json", _common.unified_status(b2_rec))

    # openfold3: OOM row (must be preserved in summary)
    of3_seed = baseline_root / "openfold3" / "T1" / "seed-1"
    of3_rec = _common.unified_record(
        program="native-openfold3",
        model="openfold3",
        target="T1",
        seed=1,
        status="oom",
        failure_class="oom",
        first_error_line="CUDA out of memory",
        precision="32-true",
        allocator="pytorch default",
        memory_counter="torch.cuda.max_memory_allocated",
        memory_region="run",
        gpu={"available": False},
        workload={"samples": 2},
        tokens=4,
        padded_tokens=None,
        atoms=12,
        input_sha256="111",
        weights_path="/w/of3-p2-155k.pt",
        weights_sha256="222",
        repo_root=str(REPO),
        official_repo={"pinned_match": True},
        timing_s=_common.timing_summary([], warmup=False),
        memory_gib=_common.unified_memory_block(peak_allocated_gib=78.5, peak_reserved_gib=79.5),
        coords_finite=False,
        structures=[],
        ranking_csv=None,
    )
    _common.write_json_atomic(of3_seed / "record.json", of3_rec)
    _common.write_json_atomic(of3_seed / "status.json", _common.unified_status(of3_rec))

    summary_strict = tmp_path / "summary_strict"
    proc_strict = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "score_baseline.py"),
            "--baseline-root",
            str(baseline_root),
            "--targets",
            str(targets_tsv),
            "--usalign",
            str(usalign_bin),
            "--out-dir",
            str(summary_strict),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_strict.returncode != 0
    rows = list(csv.DictReader((summary_strict / "baseline_summary.csv").open(encoding="utf-8")))
    by_model = {row["model"]: row for row in rows}
    assert set(by_model) == {"af3", "boltz2", "openfold3"}
    assert by_model["af3"]["xla_peak_in_use_gib"] == "22.2500"
    assert by_model["af3"]["peak_allocated_gib"] == ""
    assert float(by_model["af3"]["tm_score"]) == pytest.approx(0.96)
    assert float(by_model["af3"]["lddt"]) == pytest.approx(1.0)
    assert by_model["boltz2"]["peak_allocated_gib"] == "14.5000"
    assert by_model["boltz2"]["xla_peak_in_use_gib"] == ""
    assert by_model["openfold3"]["status"] == "oom"
    assert by_model["openfold3"]["tm_score"] == ""

    summary_partial = tmp_path / "summary_partial"
    proc_partial = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "score_baseline.py"),
            "--baseline-root",
            str(baseline_root),
            "--targets",
            str(targets_tsv),
            "--usalign",
            str(usalign_bin),
            "--all-samples",
            "--allow-partial",
            "--out-dir",
            str(summary_partial),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_partial.returncode == 0, proc_partial.stderr
    all_rows = list(csv.DictReader((summary_partial / "baseline_all_samples.csv").open(encoding="utf-8")))
    assert len(all_rows) == 4  # 2 samples x 2 fit models (af3, boltz2)

    proc_overwrite = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "score_baseline.py"),
            "--baseline-root",
            str(baseline_root),
            "--targets",
            str(targets_tsv),
            "--usalign",
            str(usalign_bin),
            "--allow-partial",
            "--out-dir",
            str(summary_partial),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_overwrite.returncode != 0


def test_shell_scripts_syntax_and_orchestrator_dry_runs_and_guards(tmp_path: Path) -> None:
    syntax = subprocess.run(["bash", "-n", str(RUNNER_SH), str(JOB_SH)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, syntax.stderr

    # Mode A: --targets TSV
    fold_json = tmp_path / "t1.json"
    fold_json.write_text(json.dumps({"name": "T1", "sequences": []}), encoding="utf-8")
    ref_cif = tmp_path / "t1.cif"
    ref_cif.write_text(_build_protein_cif([("A", "ALA", 3)]), encoding="utf-8")
    targets_tsv = tmp_path / "targets.tsv"
    targets_tsv.write_text(f"T1\t{fold_json}\t{ref_cif}\n", encoding="utf-8")

    dry_out_a = tmp_path / "dry_out_a"
    proc_a = subprocess.run(
        ["bash", str(RUNNER_SH), "--out", str(dry_out_a), "--targets", str(targets_tsv), "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_a.returncode == 0, proc_a.stderr
    assert "[DRY-RUN][fold]" in proc_a.stdout
    assert "[DRY-RUN][score]" in proc_a.stdout
    assert not dry_out_a.exists()

    # Mode B1: --prepared-dir whole-PDB folders + manifest auto-discovery + per-seed AF3 pkl reuse
    prep_whole = tmp_path / "prep_whole"
    case_dir = prep_whole / "2k_30gd"
    (case_dir / "af3_features").mkdir(parents=True)
    (case_dir / "boltz2").mkdir()
    (case_dir / "openfold3").mkdir()
    (case_dir / "fold_input.json").write_text("{}", encoding="utf-8")
    (case_dir / "af3_input.json").write_text("{}", encoding="utf-8")
    (case_dir / "af3_features" / "30gd_seed-1_example.pkl.zst").write_text("fake", encoding="utf-8")
    (case_dir / "boltz2" / "30gd.yaml").write_text("version: 1\n", encoding="utf-8")
    (case_dir / "openfold3" / "query.json").write_text("{}", encoding="utf-8")
    (case_dir / "30gd-assembly1.cif").write_text(ref_cif.read_text(encoding="utf-8"), encoding="utf-8")
    (prep_whole / "manifest.json").write_text(json.dumps({"case_names": ["2k_30gd"]}), encoding="utf-8")

    dry_out_b1 = tmp_path / "dry_out_b1"
    proc_b1 = subprocess.run(
        [
            "bash",
            str(RUNNER_SH),
            "--out",
            str(dry_out_b1),
            "--prepared-dir",
            str(prep_whole),
            "--seeds",
            "1,2",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_b1.returncode == 0, proc_b1.stderr
    af3_seed1_lines = [ln for ln in proc_b1.stdout.splitlines() if "af3.py" in ln and "--seed 1" in ln]
    af3_seed2_lines = [ln for ln in proc_b1.stdout.splitlines() if "af3.py" in ln and "--seed 2" in ln]
    assert len(af3_seed1_lines) == 1 and "--example-pklzst" in af3_seed1_lines[0]
    assert len(af3_seed2_lines) == 1 and "--example-pklzst" not in af3_seed2_lines[0]

    # Mode B2: --prepared-dir --crops
    prep_crops = tmp_path / "prep_crops"
    (prep_crops / "source" / "8tu1").mkdir(parents=True)
    (prep_crops / "source" / "8tu1" / "8tu1-assembly1.cif").write_text(ref_cif.read_text(encoding="utf-8"), encoding="utf-8")
    for n in ("2048", "4096"):
        nd = prep_crops / f"n{n}"
        (nd / "boltz2").mkdir(parents=True)
        (nd / "openfold3").mkdir(parents=True)
        (nd / "fold_input.json").write_text("{}", encoding="utf-8")
        (nd / "boltz2" / f"n{n}.yaml").write_text("version: 1\n", encoding="utf-8")
        (nd / "openfold3" / "query.json").write_text("{}", encoding="utf-8")
    proc_b2 = subprocess.run(
        [
            "bash",
            str(RUNNER_SH),
            "--out",
            str(tmp_path / "dry_out_b2"),
            "--prepared-dir",
            str(prep_crops),
            "--crops",
            "2048,4096",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_b2.returncode == 0, proc_b2.stderr
    assert "--crop-reference" in (proc_b2.stdout + proc_b2.stderr)

    # Slurm refusal outside Slurm when --stage fold is invoked without --dry-run
    clean_env = {k: v for k, v in os.environ.items() if k not in ("SLURM_JOB_ID", "BASELINE_ALLOW_LOCAL_GPU")}
    (dry_out_a / "prep_manifest.json").parent.mkdir(parents=True, exist_ok=True)
    (dry_out_a / "targets_resolved.tsv").write_text(f"T1\t{fold_json}\t{ref_cif}\n", encoding="utf-8")
    (dry_out_a / "prep_manifest.json").write_text(
        json.dumps(
            {
                "out": str(dry_out_a),
                "models": ["af3"],
                "seeds": [1],
                "targets": [{"id": "T1", "fold_input": str(fold_json), "reference": str(ref_cif), "af3_fold_input": str(fold_json), "af3_examples": {}, "boltz2_yaml": None, "openfold3_query": None}],
            }
        ),
        encoding="utf-8",
    )
    refused = subprocess.run(
        ["bash", str(RUNNER_SH), "--out", str(dry_out_a), "--targets", str(targets_tsv), "--stage", "fold", "--models", "af3"],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert refused.returncode != 0
    assert "Slurm" in refused.stderr

    # Invalid flag combinations
    assert (
        subprocess.run(
            ["bash", str(RUNNER_SH), "--out", str(tmp_path / "x"), "--targets", str(targets_tsv), "--prepared-dir", str(prep_whole)],
            capture_output=True,
            text=True,
            check=False,
        ).returncode
        != 0
    )
    assert (
        subprocess.run(
            ["bash", str(RUNNER_SH), "--out", str(tmp_path / "x"), "--targets", str(targets_tsv), "--models", "bogus", "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
        ).returncode
        != 0
    )
    assert (
        subprocess.run(
            ["bash", str(RUNNER_SH), "--out", str(tmp_path / "x"), "--targets", str(targets_tsv), "--unknown-flag"],
            capture_output=True,
            text=True,
            check=False,
        ).returncode
        != 0
    )


def test_defaults_point_to_resfold_submodules_without_boltz_cp() -> None:
    assert af3.DEFAULT_AF3_REPO == REPO / "benchmarks-models" / "alphafold3"
    assert boltz2.DEFAULT_B2_REPO == REPO / "benchmarks-models" / "boltz2"
    assert openfold3.DEFAULT_OF3_REPO == REPO / "benchmarks-models" / "openfold3"
    assert bioir.DEFAULT_BIOIR_REPO == REPO / "benchmarks-models" / "bioir"

    syntax = subprocess.run(
        [
            "bash",
            "-n",
            str(RUNNER_SH),
            str(JOB_SH),
            str(SETUP_JOB_SH),
            str(SETUP_B2_JOB_SH),
            str(SETUP_BIOIR_JOB_SH),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert syntax.returncode == 0, syntax.stderr

    for path in (
        TOOLS_DIR / "_common.py",
        TOOLS_DIR / "af3.py",
        TOOLS_DIR / "bioir.py",
        TOOLS_DIR / "boltz2.py",
        TOOLS_DIR / "openfold3.py",
        TOOLS_DIR / "score_baseline.py",
        RUNNER_SH,
        JOB_SH,
        SETUP_JOB_SH,
        SETUP_B2_JOB_SH,
        SETUP_BIOIR_JOB_SH,
        REPO / "benchmarks" / "accuracy" / "README.md",
    ):
        assert "/home/tae/boltz-cp" not in path.read_text(encoding="utf-8"), f"Stale boltz-cp ref in {path}"


def test_stop_after_oom_and_markdown_pipeline(tmp_path: Path) -> None:
    cif_text = _build_protein_cif([("A", "ALA", 4)])
    ref_cif = tmp_path / "ref.cif"
    ref_cif.write_text(cif_text, encoding="utf-8")

    fold_files: list[Path] = []
    tsv_lines: list[str] = []
    for name in ("T1", "T2", "T3"):
        fj = tmp_path / f"{name.lower()}.json"
        fj.write_text(json.dumps({"name": name, "sequences": []}), encoding="utf-8")
        fold_files.append(fj)
        tsv_lines.append(f"{name}\t{fj}\t{ref_cif}")
    targets_tsv = tmp_path / "targets.tsv"
    targets_tsv.write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")

    invoked_log = tmp_path / "invoked.txt"
    usalign_bin = _write_fake_usalign(tmp_path / "mock_usalign")

    stub_py = tmp_path / "stub_af3.py"
    stub_py.write_text(
        "#!" + sys.executable + "\n"
        "import argparse, csv, json, sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(REPO)!r})\n"
        "from tools.official_baseline import _common\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--out-dir', type=Path, required=True)\n"
        "ap.add_argument('--target', required=True)\n"
        "ap.add_argument('--seed', type=int, default=1)\n"
        "ap.add_argument('--precision', default='official')\n"
        "args, _ = ap.parse_known_args(sys.argv[2:])\n"
        f"with open({str(invoked_log)!r}, 'a', encoding='utf-8') as f:\n"
        "    f.write(args.target + '\\n')\n"
        "if args.target == 'T3':\n"
        "    raise SystemExit('T3 should have been skipped after T2 OOM')\n"
        "_common.refuse_existing_dir(args.out_dir)\n"
        "is_oom = args.target == 'T2'\n"
        "tokens = 2048 if args.target == 'T1' else 4096\n"
        "if not is_oom:\n"
        "    sroot = args.out_dir / 'structures' / args.target\n"
        "    sdir = sroot / f'seed-{args.seed}_sample-0'\n"
        "    sdir.mkdir(parents=True, exist_ok=True)\n"
        f"    (sdir / f'{{args.target}}_seed-{{args.seed}}_sample-0_model.cif').write_text({cif_text!r}, encoding='utf-8')\n"
        "    with (sroot / f'{args.target}_ranking_scores.csv').open('w', newline='', encoding='utf-8') as h:\n"
        "        w = csv.writer(h)\n"
        "        w.writerow(['seed', 'sample', 'ranking_score'])\n"
        "        w.writerow([args.seed, 0, 0.9])\n"
        "rec = _common.unified_record(\n"
        "    program='native-alphafold3', model='af3', target=args.target, seed=args.seed,\n"
        "    status='oom' if is_oom else 'fit',\n"
        "    failure_class='oom' if is_oom else None,\n"
        "    first_error_line='RESOURCE_EXHAUSTED: out of memory' if is_oom else None,\n"
        "    precision=args.precision, allocator='xla default', memory_counter='xla.peak_bytes_in_use',\n"
        "    memory_region='compiled_forward', gpu={'available': True, 'name': 'NVIDIA RTX PRO 6000', 'pci_bus_id': '38:00.0'},\n"
        "    workload={'samples': 5, 'steps': 200, 'recycles': 10, 'warmup': False, 'repeats': 1},\n"
        "    tokens=tokens, padded_tokens=tokens, atoms=tokens * 8,\n"
        "    input_sha256='abc', weights_path='/w/af3.bin.zst', weights_sha256='def',\n"
        f"    repo_root={str(REPO)!r}, official_repo={{'commit': _common.OFFICIAL_SOURCES['af3']['commit'], 'pinned_match': True}},\n"
        "    timing_s=_common.timing_summary([] if is_oom else [42.5], warmup=False),\n"
        "    memory_gib=_common.unified_memory_block(xla_peak_in_use_gib=95.0 if is_oom else 34.25),\n"
        "    coords_finite=False if is_oom else True, structures=[], ranking_csv=None,\n"
        ")\n"
        "_common.write_json_atomic(args.out_dir / 'record.json', rec)\n"
        "_common.write_json_atomic(args.out_dir / 'status.json', _common.unified_status(rec))\n"
        "sys.exit(3 if is_oom else 0)\n",
        encoding="utf-8",
    )
    stub_py.chmod(0o755)

    out_dir = tmp_path / "run_oom_sweep"
    md_out = tmp_path / "official_baselines.md"
    env = dict(os.environ)
    env["SLURM_JOB_ID"] = "99999"
    env["SF_PY"] = sys.executable
    env["AF3_PY"] = str(stub_py)
    env["SCORE_PY"] = sys.executable

    proc = subprocess.run(
        [
            "bash",
            str(RUNNER_SH),
            "--out",
            str(out_dir),
            "--targets",
            str(targets_tsv),
            "--stage",
            "all",
            "--models",
            "af3",
            "--stop-after-oom",
            "--allow-partial",
            "--usalign",
            str(usalign_bin),
            "--markdown-out",
            str(md_out),
            "--markdown-title",
            "Official Baselines Test",
            "--dataset-note",
            "Synthetic 3-target OOM sweep",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert invoked_log.read_text(encoding="utf-8").splitlines() == ["T1", "T2"]

    t3_rec = json.loads((out_dir / "af3" / "T3" / "seed-1" / "record.json").read_text(encoding="utf-8"))
    assert t3_rec["status"] == "skipped_after_oom"
    assert "T2" in (t3_rec["first_error_line"] or "")

    md_text = md_out.read_text(encoding="utf-8")
    assert "# Official Baselines Test" in md_text
    assert "## Length Ceiling Summary" in md_text
    assert "## Per-Length Results (Accuracy, Peak Memory, Compute Time)" in md_text
    assert "`[2048, 4096)`" in md_text
    assert "34.25 (XLA in-use)" in md_text
    assert "`skipped_after_oom` (oom @ `T2`)" in md_text


def test_score_baseline_markdown_report_and_overwrite_guard(tmp_path: Path) -> None:
    cif_text = _build_protein_cif([("A", "ALA", 4)])
    ref_cif = tmp_path / "ref.cif"
    ref_cif.write_text(cif_text, encoding="utf-8")
    f1 = tmp_path / "t1.json"
    f2 = tmp_path / "t2.json"
    f1.write_text(json.dumps({"name": "T1"}), encoding="utf-8")
    f2.write_text(json.dumps({"name": "T2"}), encoding="utf-8")

    targets_tsv = tmp_path / "targets.tsv"
    targets_tsv.write_text(f"T1\t{f1}\t{ref_cif}\nT2\t{f2}\t{ref_cif}\n", encoding="utf-8")
    usalign_bin = _write_fake_usalign(tmp_path / "mock_usalign")
    root = tmp_path / "baseline"

    def write_cell(model: str, target: str, status: str, *, tokens: int | None, xla: float | None = None, alloc: float | None = None, resv: float | None = None, err: str | None = None) -> None:
        sd = root / model / target / "seed-1"
        if status == "fit":
            _write_structure_tree(sd, target, 1, cif_text)
        rec = _common.unified_record(
            program=_common.OFFICIAL_SOURCES[model]["program"],
            model=model,
            target=target,
            seed=1,
            status=status,
            failure_class=None if status == "fit" else status,
            first_error_line=err,
            precision=_common.OFFICIAL_SOURCES[model]["default_precision"],
            allocator="xla default" if model == "af3" else "pytorch default",
            memory_counter="xla.peak_bytes_in_use" if model == "af3" else "torch.cuda.max_memory_allocated",
            memory_region="forward",
            gpu={"available": True, "name": "NVIDIA RTX PRO 6000", "pci_bus_id": "38:00.0"},
            workload={"samples": 5, "steps": 200, "recycles": 3, "warmup": False, "repeats": 1},
            tokens=tokens,
            padded_tokens=tokens,
            atoms=None,
            input_sha256="aaa",
            weights_path="/w",
            weights_sha256="bbb",
            repo_root=str(REPO),
            official_repo={"commit": _common.OFFICIAL_SOURCES[model]["commit"], "pinned_match": True},
            timing_s=_common.timing_summary([12.0] if status == "fit" else [], warmup=False),
            memory_gib=_common.unified_memory_block(xla_peak_in_use_gib=xla, peak_allocated_gib=alloc, peak_reserved_gib=resv),
            coords_finite=True if status == "fit" else None,
            structures=[],
            ranking_csv=None,
        )
        _common.write_json_atomic(sd / "record.json", rec)
        _common.write_json_atomic(sd / "status.json", _common.unified_status(rec))

    write_cell("af3", "T1", "fit", tokens=4, xla=12.5)
    write_cell("af3", "T2", "oom", tokens=8, xla=94.0, err="RESOURCE_EXHAUSTED")
    write_cell("boltz2", "T1", "fit", tokens=4, alloc=14.0, resv=16.5)
    write_cell("boltz2", "T2", "fit", tokens=8, alloc=48.0, resv=52.0)
    write_cell("openfold3", "T1", "oom", tokens=4, alloc=80.0, resv=90.0, err="CUDA out of memory")
    write_cell("openfold3", "T2", "skipped_after_oom", tokens=None, err="skipped after GPU OOM at T1")

    md_path = tmp_path / "report.md"
    first = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "score_baseline.py"),
            "--baseline-root",
            str(root),
            "--targets",
            str(targets_tsv),
            "--usalign",
            str(usalign_bin),
            "--allow-partial",
            "--out-dir",
            str(tmp_path / "sum1"),
            "--markdown-out",
            str(md_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert first.returncode == 0, first.stderr
    report = md_path.read_text(encoding="utf-8")
    assert "`[4, 8)`" in report
    assert "`>= 8` (no OOM)" in report
    assert "`< 4` (no fit)" in report
    assert "12.50 (XLA in-use)" in report
    assert "14.00 alloc / 16.50 resv" in report
    assert "`skipped_after_oom` (oom @ `T1`)" in report

    refuse_overwrite = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "score_baseline.py"),
            "--baseline-root",
            str(root),
            "--targets",
            str(targets_tsv),
            "--usalign",
            str(usalign_bin),
            "--allow-partial",
            "--out-dir",
            str(tmp_path / "sum2"),
            "--markdown-out",
            str(md_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert refuse_overwrite.returncode != 0

    allow_overwrite = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "score_baseline.py"),
            "--baseline-root",
            str(root),
            "--targets",
            str(targets_tsv),
            "--usalign",
            str(usalign_bin),
            "--allow-partial",
            "--out-dir",
            str(tmp_path / "sum3"),
            "--markdown-out",
            str(md_path),
            "--overwrite-markdown",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert allow_overwrite.returncode == 0, allow_overwrite.stderr


def test_bioir_dry_run_and_refusals(tmp_path: Path) -> None:
    src_repo = tmp_path / "repo_bioir"
    head = _init_temp_git_repo(src_repo)
    b2_yaml = tmp_path / "t1.yaml"
    b2_yaml.write_text(
        "version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: ACDE\n      msa: empty\n",
        encoding="utf-8",
    )
    of3_json = tmp_path / "query.json"
    of3_json.write_text(
        json.dumps(
            {
                "queries": {
                    "T1": {
                        "chains": [{"molecule_type": "protein", "chain_ids": ["A"], "sequence": "ACDE"}],
                        "use_msas": False,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    for model_family, flag, inp in (
        ("boltz2", "--input-yaml", b2_yaml),
        ("openfold3", "--query-json", of3_json),
    ):
        out_dir = tmp_path / f"dry_{model_family}"
        proc = subprocess.run(
            [
                sys.executable,
                str(TOOLS_DIR / "bioir.py"),
                "--model",
                model_family,
                flag,
                str(inp),
                "--bioir-repo",
                str(src_repo),
                "--out-dir",
                str(out_dir),
                "--target",
                "T1",
                "--precision",
                "32-true",
                "--cuda-graph",
                "off",
                "--frame-reuse",
                "exact",
                "--compact-confidence",
                "0",
                "--warmup",
                "1",
                "--repeats",
                "3",
                "--allow-unpinned",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        plan = json.loads(proc.stdout)
        assert plan["dry_run"] is True
        assert plan["model"] == f"bioir_{model_family}"
        assert plan["program"] == f"bioir-{model_family}"
        assert plan["precision"] == "32-true"
        assert plan["cuda_graph"] == "off"
        assert plan["frame_reuse"] == "exact"
        assert plan["compact_confidence"] is False
        assert plan["official_repo"]["commit"] == head
        assert not out_dir.exists()

    # Mismatched native input flag refuses.
    bad_mismatch = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "bioir.py"),
            "--model",
            "boltz2",
            "--query-json",
            str(of3_json),
            "--bioir-repo",
            str(src_repo),
            "--out-dir",
            str(tmp_path / "mismatch"),
            "--target",
            "T1",
            "--allow-unpinned",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_mismatch.returncode != 0

    # Pre-existing non-empty out-dir refuses.
    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    (nonempty / "stale.txt").write_text("keep\n", encoding="utf-8")
    bad_dir = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "bioir.py"),
            "--model",
            "boltz2",
            "--input-yaml",
            str(b2_yaml),
            "--bioir-repo",
            str(src_repo),
            "--out-dir",
            str(nonempty),
            "--target",
            "T1",
            "--allow-unpinned",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_dir.returncode != 0


def test_bioir_load_input_spec_conversions_and_refusals(tmp_path: Path) -> None:
    a3m_a = tmp_path / "a.a3m"
    a3m_a.write_text(">A\nACDE\n", encoding="utf-8")
    a3m_paired = tmp_path / "paired.a3m"
    a3m_paired.write_text(">A\nACDE\n", encoding="utf-8")

    b2_yaml = tmp_path / "complex.yaml"
    b2_yaml.write_text(
        "\n".join(
            [
                "version: 1",
                "sequences:",
                "  - protein:",
                "      id: [A, B]",
                "      sequence: ACDE",
                "      msa: a.a3m",
                "  - protein:",
                "      id: C",
                "      sequence: GHI",
                "      msa: empty",
                "  - rna:",
                "      id: R",
                "      sequence: AUGC",
                "  - ligand:",
                "      id: L1",
                "      ccd: ATP",
                "  - ligand:",
                "      id: L2",
                "      smiles: CCO",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    spec_b2 = bioir.load_input_spec("boltz2", input_yaml=b2_yaml)
    assert spec_b2["input_id"] == "complex"
    assert [p["polymer_type"] for p in spec_b2["polymers"]] == [
        "protein",
        "protein",
        "rna",
        "ccd_ligand",
        "smiles_ligand",
    ]
    assert spec_b2["polymers"][0]["msas"] == [{"path": str(a3m_a.resolve()), "format": "a3m"}]
    assert spec_b2["polymers"][1]["msas"] == [{"content": ">C\nGHI\n", "format": "a3m"}]
    assert spec_b2["msa_files"] == [str(a3m_a.resolve())]

    of3_json = tmp_path / "query.json"
    of3_json.write_text(
        json.dumps(
            {
                "queries": {
                    "q_complex": {
                        "chains": [
                            {
                                "molecule_type": "protein",
                                "chain_ids": ["A"],
                                "sequence": "ACDE",
                                "main_msa_file_paths": ["a.a3m"],
                                "paired_msa_file_paths": ["paired.a3m"],
                            },
                            {"molecule_type": "ligand", "chain_ids": ["L"], "ccd_codes": ["ATP", "FAD"]},
                        ],
                        "use_msas": True,
                        "use_main_msas": True,
                        "use_paired_msas": True,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    spec_of3 = bioir.load_input_spec("openfold3", query_json=of3_json)
    assert spec_of3["input_id"] == "q_complex"
    assert spec_of3["polymers"][0]["paired_msas"] == [{"path": str(a3m_paired.resolve()), "format": "a3m"}]
    assert spec_of3["polymers"][1]["sequence"] == "ATP_FAD"

    af3_json = tmp_path / "fold_input.json"
    af3_json.write_text(
        json.dumps(
            [
                {
                    "name": "af3_case",
                    "sequences": [
                        {"proteinChain": {"id": ["A"], "sequence": "ACDE", "unpairedMsa": ">A\nACDE\n"}},
                        {"ion": {"ion": "CCD_ZN", "count": 2}},
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    spec_af3 = bioir.load_input_spec("openfold3", fold_input=af3_json)
    assert spec_af3["input_id"] == "af3_case"
    assert spec_af3["polymers"][1]["chain_id"] == ["I1", "I2"]
    assert spec_af3["polymers"][1]["sequence"] == "ZN"

    # Reject CSV MSA, modifications, invalid chain ID, duplicate chain ID, and bondedAtomPairs.
    csv_msa = tmp_path / "bad.csv"
    csv_msa.write_text("key,sequence\n", encoding="utf-8")
    bad_csv = tmp_path / "bad_csv.yaml"
    bad_csv.write_text(
        "version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: ACDE\n      msa: bad.csv\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"\.a3m"):
        bioir.load_input_spec("boltz2", input_yaml=bad_csv)

    bad_mod = tmp_path / "bad_mod.yaml"
    bad_mod.write_text(
        "version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: ACDE\n"
        "      modifications:\n        - position: 1\n          ccd: SEP\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="modifications"):
        bioir.load_input_spec("boltz2", input_yaml=bad_mod)

    bad_chain = tmp_path / "bad_chain.yaml"
    bad_chain.write_text(
        "version: 1\nsequences:\n  - protein:\n      id: A_1\n      sequence: ACDE\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Chain ID"):
        bioir.load_input_spec("boltz2", input_yaml=bad_chain)

    bad_bonds = tmp_path / "bad_bonds.json"
    bad_bonds.write_text(
        json.dumps(
            {
                "name": "bonded",
                "sequences": [{"proteinChain": {"id": "A", "sequence": "ACDE"}}],
                "bondedAtomPairs": [[["A", 1, "CB"], ["A", 2, "CB"]]],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="bondedAtomPairs"):
        bioir.load_input_spec("boltz2", fold_input=bad_bonds)


def test_bioir_sample_slicing_and_ranking_score() -> None:
    import numpy as np

    # Edge case: N_atoms == num_samples == 5 so 2D masks have shape (1, 5) matching sample count!
    b2_raw = {
        "coords": np.arange(1 * 5 * 5 * 3, dtype=np.float32).reshape(1, 5, 5, 3),
        "masks": np.ones((1, 5), dtype=np.float32),
        "token_masks": np.ones((1, 5), dtype=np.float32),
        "confidence_score": np.array([[0.1, 0.4, 0.9, 0.3, 0.2]], dtype=np.float32),
        "plddt": np.zeros((1, 5, 5), dtype=np.float32),
        "pair_chains_iptm": {"0": {"1": np.array([[0.11, 0.22, 0.33, 0.44, 0.55]], dtype=np.float32)}},
    }
    b2_s2 = bioir.slice_sample_output("boltz2", b2_raw, 2, 5)
    assert b2_s2["coords"].shape == (1, 1, 5, 3)
    assert b2_s2["masks"].shape == (1, 5)
    assert b2_s2["token_masks"].shape == (1, 5)
    assert b2_s2["confidence_score"].shape == (1, 1)
    assert float(b2_s2["confidence_score"][0, 0]) == pytest.approx(0.9)
    assert b2_s2["pair_chains_iptm"]["0"]["1"].shape == (1, 1)
    assert float(b2_s2["pair_chains_iptm"]["0"]["1"][0, 0]) == pytest.approx(0.33)
    assert bioir.extract_sample_ranking_score("boltz2", b2_raw, 2) == pytest.approx(0.9)

    # OpenFold3 bin-center pLDDT expectation check (50 bins, peaked on bin 49 => center 0.99 => 99.0).
    logits = np.full((1, 3, 4, 50), -100.0, dtype=np.float32)
    logits[0, 1, :, 49] = 100.0
    logits[0, 0, :, 0] = 100.0
    of3_raw = {
        "atom_positions_predicted": np.zeros((1, 3, 4, 3), dtype=np.float32),
        "plddt_logits": logits,
        "valid_frame_mask": np.ones((1, 3, 2), dtype=np.float32),
        "pae": np.zeros((1, 3, 2, 2), dtype=np.float32),
        "ptm": np.array([[0.2, 0.8, 0.5]], dtype=np.float32),
    }
    of3_s1 = bioir.slice_sample_output("openfold3", of3_raw, 1, 3)
    assert of3_s1["atom_positions_predicted"].shape == (1, 1, 4, 3)
    assert of3_s1["plddt_logits"].shape == (1, 1, 4, 50)
    assert of3_s1["valid_frame_mask"].shape == (1, 1, 2)
    assert of3_s1["ptm"].shape == (1, 1)
    assert bioir.extract_sample_ranking_score("openfold3", of3_raw, 0) == pytest.approx(1.0, abs=1e-4)
    assert bioir.extract_sample_ranking_score("openfold3", of3_raw, 1) == pytest.approx(99.0, abs=1e-4)


def test_cuda_measurement_preserves_peak_across_internal_resets() -> None:
    import numpy as np

    class _FakeCuda:
        def __init__(self) -> None:
            self.cur_alloc = 0
            self.cur_resv = 0
            self.peak_alloc = 0
            self.peak_resv = 0

        def is_available(self) -> bool:
            return True

        def synchronize(self) -> None:
            pass

        def reset_peak_memory_stats(self, device: int | None = None) -> None:
            self.peak_alloc = self.cur_alloc
            self.peak_resv = self.cur_resv

        def max_memory_allocated(self, device: int | None = None) -> int:
            return self.peak_alloc

        def max_memory_reserved(self, device: int | None = None) -> int:
            return self.peak_resv

    class _FakeTensor(np.ndarray):
        pass

    class _FakeTorch:
        def __init__(self) -> None:
            self.cuda = _FakeCuda()

        def is_tensor(self, obj: object) -> bool:
            return isinstance(obj, _FakeTensor)

        def isfinite(self, tensor: np.ndarray) -> np.ndarray:
            arr = np.isfinite(tensor)

            class _Wrap:
                def __init__(self, v: np.ndarray) -> None:
                    self._v = v

                def all(self) -> _Wrap:
                    return self

                def item(self) -> bool:
                    return bool(np.all(self._v))

            return _Wrap(arr)

    class _CpuArr(np.ndarray):
        def detach(self) -> _CpuArr:
            return self

        def cpu(self) -> _CpuArr:
            return self

        def numel(self) -> int:
            return int(self.size)

    fake_torch = _FakeTorch()
    fake_torch.is_tensor = lambda obj: isinstance(obj, _CpuArr)  # type: ignore[method-assign]
    orig_reset_fn = fake_torch.cuda.reset_peak_memory_stats

    meas = _common.CudaMeasurement(
        warmup=False,
        repeats=1,
        preserve_peak_across_internal_resets=True,
        torch_mod=fake_torch,
    )

    def _call() -> dict[str, object]:
        # Simulate high warmup/capture peak followed by BioIR mid-forward reset_peak_memory_stats(0).
        fake_torch.cuda.peak_alloc = int(5 * _common.GIB)
        fake_torch.cuda.peak_resv = int(7 * _common.GIB)
        fake_torch.cuda.reset_peak_memory_stats(0)
        fake_torch.cuda.peak_alloc = int(2 * _common.GIB)
        fake_torch.cuda.peak_resv = int(3 * _common.GIB)
        coords = np.ones((1, 2, 3), dtype=np.float32).view(_CpuArr)
        return {"coords": coords}

    meas.run(_call, lambda r: r["coords"])
    assert fake_torch.cuda.reset_peak_memory_stats == orig_reset_fn
    summary = meas.summary()
    assert summary["peak_allocated_gib"] == pytest.approx(5.0)
    assert summary["peak_reserved_gib"] == pytest.approx(7.0)


def test_orchestrator_bioir_and_all_dry_run(tmp_path: Path) -> None:
    cif_text = _build_protein_cif([("A", "ALA", 4)])
    ref_cif = tmp_path / "ref.cif"
    ref_cif.write_text(cif_text, encoding="utf-8")
    fold_json = tmp_path / "t1.json"
    fold_json.write_text(
        json.dumps(
            {
                "name": "T1",
                "dialect": "alphafold3",
                "version": 4,
                "sequences": [{"proteinChain": {"id": "A", "sequence": "AAAA", "unpairedMsa": ">A\nAAAA\n"}}],
            }
        ),
        encoding="utf-8",
    )
    targets_tsv = tmp_path / "targets.tsv"
    targets_tsv.write_text(f"T1\t{fold_json}\t{ref_cif}\n", encoding="utf-8")

    proc_bioir = subprocess.run(
        [
            "bash",
            str(RUNNER_SH),
            "--out",
            str(tmp_path / "dry_bioir"),
            "--targets",
            str(targets_tsv),
            "--models",
            "bioir_boltz2,bioir_openfold3",
            "--bioir-precision",
            "32-true",
            "--bioir-cuda-graph",
            "off",
            "--bioir-frame-reuse",
            "exact",
            "--bioir-compact-confidence",
            "0",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bioir.returncode == 0, proc_bioir.stderr
    assert "--pair boltz2" in proc_bioir.stderr
    assert "--pair openfold3" in proc_bioir.stderr
    assert "tools/official_baseline/bioir.py" in proc_bioir.stdout
    assert "--model boltz2" in proc_bioir.stdout
    assert "--model openfold3" in proc_bioir.stdout
    assert "--cuda-graph off" in proc_bioir.stdout
    assert "--frame-reuse exact" in proc_bioir.stdout
    assert "--compact-confidence 0" in proc_bioir.stdout
    score_lines = [ln for ln in proc_bioir.stdout.splitlines() if ln.startswith("[DRY-RUN][score]")]
    assert len(score_lines) == 1
    assert "--models" in shlex.split(score_lines[0])
    assert "bioir_boltz2,bioir_openfold3" in shlex.split(score_lines[0])

    proc_all = subprocess.run(
        [
            "bash",
            str(RUNNER_SH),
            "--out",
            str(tmp_path / "dry_all"),
            "--targets",
            str(targets_tsv),
            "--models",
            "all",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_all.returncode == 0, proc_all.stderr
    all_score_lines = [ln for ln in proc_all.stdout.splitlines() if ln.startswith("[DRY-RUN][score]")]
    assert len(all_score_lines) == 1
    assert "af3,boltz2,openfold3,bioir_boltz2,bioir_openfold3" in shlex.split(all_score_lines[0])


def test_score_baseline_all_five_models_and_markdown(tmp_path: Path) -> None:
    cif_text = _build_protein_cif([("A", "ALA", 4)])
    ref_cif = tmp_path / "ref.cif"
    ref_cif.write_text(cif_text, encoding="utf-8")
    f1 = tmp_path / "t1.json"
    f1.write_text(json.dumps({"name": "T1"}), encoding="utf-8")
    targets_tsv = tmp_path / "targets.tsv"
    targets_tsv.write_text(f"T1\t{f1}\t{ref_cif}\n", encoding="utf-8")
    usalign_bin = _write_fake_usalign(tmp_path / "mock_usalign")
    root = tmp_path / "baseline5"

    for model in ("af3", "boltz2", "openfold3", "bioir_boltz2", "bioir_openfold3"):
        sd = root / model / "T1" / "seed-1"
        _write_structure_tree(sd, "T1", 1, cif_text)
        is_af3 = model == "af3"
        rec = _common.unified_record(
            program=_common.OFFICIAL_SOURCES[model]["program"],
            model=model,
            target="T1",
            seed=1,
            status="fit",
            failure_class=None,
            first_error_line=None,
            precision=_common.OFFICIAL_SOURCES[model]["default_precision"],
            allocator="xla default" if is_af3 else "pytorch default",
            memory_counter="xla.peak_bytes_in_use" if is_af3 else "torch.cuda.max_memory_allocated",
            memory_region="forward",
            gpu={"available": True, "name": "NVIDIA RTX PRO 6000", "pci_bus_id": "38:00.0"},
            workload={"samples": 5, "steps": 200, "recycles": 3, "warmup": False, "repeats": 1},
            tokens=4,
            padded_tokens=8 if model == "bioir_openfold3" else 4,
            atoms=12,
            input_sha256="aaa",
            weights_path="/w",
            weights_sha256="bbb",
            repo_root=str(REPO),
            official_repo={"commit": _common.OFFICIAL_SOURCES[model]["commit"], "pinned_match": True},
            timing_s=_common.timing_summary([10.0], warmup=False),
            memory_gib=_common.unified_memory_block(
                xla_peak_in_use_gib=11.0 if is_af3 else None,
                peak_allocated_gib=None if is_af3 else 9.5,
                peak_reserved_gib=None if is_af3 else 11.5,
            ),
            coords_finite=True,
            structures=[],
            ranking_csv=None,
        )
        _common.write_json_atomic(sd / "record.json", rec)
        _common.write_json_atomic(sd / "status.json", _common.unified_status(rec))

    out_dir = tmp_path / "summary5"
    md_path = tmp_path / "summary5.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "score_baseline.py"),
            "--baseline-root",
            str(root),
            "--targets",
            str(targets_tsv),
            "--models",
            "all",
            "--usalign",
            str(usalign_bin),
            "--out-dir",
            str(out_dir),
            "--markdown-out",
            str(md_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    with (out_dir / "baseline_summary.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["model"] for r in rows] == ["af3", "boltz2", "openfold3", "bioir_boltz2", "bioir_openfold3"]
    assert all(r["status"] == "fit" for r in rows)
    md_text = md_path.read_text(encoding="utf-8")
    assert "bioir-boltz2" in md_text
    assert "bioir-openfold3" in md_text
    assert "BioIR Boltz-2" in md_text


def test_short_tmp_dir_respects_max_len_and_falls_back(tmp_path: Path) -> None:
    short_cache = tmp_path / "c"
    short_expected = short_cache / "tmp"
    res_short = _common.short_tmp_dir(short_cache, max_len=len(str(short_expected)))
    assert res_short == short_expected
    assert res_short.is_dir()

    long_cache = tmp_path / ("very_long_segment_" * 4) / "cache"
    res_long = _common.short_tmp_dir(long_cache, max_len=48)
    assert res_long != long_cache / "tmp"
    assert len(str(res_long)) <= 48
    assert res_long.is_dir()


def test_boltz2_command_args_disables_forked_workers(tmp_path: Path) -> None:
    args = boltz2.parse_args(
        [
            "--input-yaml",
            str(tmp_path / "in.yaml"),
            "--out-dir",
            str(tmp_path / "out"),
            "--target",
            "T1",
        ]
    )
    argv = boltz2._command_args(args, tmp_path / "raw")
    idx = argv.index("--num_workers")
    assert argv[idx + 1] == "0"


def test_af3_parse_absl_flags_without_cli_args(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    seen: list[list[str]] = []

    class _StubFlags:
        def __init__(self) -> None:
            self._parsed = False

        def is_parsed(self) -> bool:
            return self._parsed

        def __call__(self, argv: list[str]) -> list[str]:
            seen.append(list(argv))
            self._parsed = True
            return argv

    stub_flags = _StubFlags()
    fake_flags_mod = types.SimpleNamespace(FLAGS=stub_flags)
    fake_absl_mod = types.SimpleNamespace(flags=fake_flags_mod)
    monkeypatch.setitem(sys.modules, "absl", fake_absl_mod)
    monkeypatch.setitem(sys.modules, "absl.flags", fake_flags_mod)
    monkeypatch.setattr(sys, "argv", ["af3.py", "--fold-input", "/should/be/ignored.json"])

    af3._parse_absl_flags_without_cli_args("af3.py")
    assert seen == [["af3.py"]]

    af3._parse_absl_flags_without_cli_args("af3.py")
    assert seen == [["af3.py"]]


def test_af3_ensure_terms_of_use_path_redirects_to_repo_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    repo_dir = tmp_path / "af3_repo"
    cpp_dir = repo_dir / "src" / "alphafold3"
    cpp_dir.mkdir(parents=True)
    (repo_dir / "OUTPUT_TERMS_OF_USE.md").write_text("terms", encoding="utf-8")
    orig_so = str(cpp_dir / "cpp.abi3.so")

    fake_cpp = types.SimpleNamespace(__file__=orig_so)
    fake_pkg = types.SimpleNamespace(cpp=fake_cpp)
    monkeypatch.setitem(sys.modules, "alphafold3", fake_pkg)
    monkeypatch.setitem(sys.modules, "alphafold3.cpp", fake_cpp)

    with af3._ensure_af3_terms_of_use_path(repo_dir):
        redirected = Path(fake_cpp.__file__)
        assert redirected.parent == repo_dir
        assert (redirected.parent / "OUTPUT_TERMS_OF_USE.md").is_file()

    assert fake_cpp.__file__ == orig_so


def test_render_markdown_deduplicates_commits_and_uses_device_kind(tmp_path: Path) -> None:
    full_sha = "a6a44929b669ad8ebc998db61b836ddb107cc53c"
    md = score_baseline._render_markdown_summary(
        title="Official Baselines",
        dataset_note="targets.tsv",
        models=["af3"],
        seeds=[1],
        specs=[{"id": "T1"}],
        summary_rows=[],
        records_meta=[
            {
                "model": "af3",
                "resfold_commit": full_sha,
                "gpu": {
                    "available": True,
                    "device_kind": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
                    "pci_bus_id": "38:00.0",
                },
                "workload": {"samples": 5, "steps": 200, "recycles": 10},
                "official_repo": {"commit": _common.OFFICIAL_SOURCES["af3"]["commit"]},
            },
            {
                "model": "af3",
                "resfold_commit": full_sha,
                "gpu": {
                    "available": True,
                    "device_kind": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
                    "pci_bus_id": "38:00.0",
                },
                "workload": {"samples": 5, "steps": 200, "recycles": 10},
                "official_repo": {"commit": _common.OFFICIAL_SOURCES["af3"]["commit"]},
            },
        ],
        csv_out=tmp_path / "baseline_summary.csv",
        json_out=tmp_path / "baseline_summary.json",
    )
    assert "- **Hardware:** NVIDIA RTX PRO 6000 Blackwell Server Edition (`38:00.0`)" in md
    assert md.count("a6a44929b669") == 1


def test_score_baseline_with_interfaces_requires_ccd(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        score_baseline.parse_args(
            [
                "--baseline-root",
                str(tmp_path),
                "--out-dir",
                str(tmp_path / "out"),
                "--with-interfaces",
            ]
        )


def test_score_interfaces_stages_layout_and_forwards_optional_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_dir = tmp_path / "af3" / "2k_30gd" / "seed-1"
    cif_text = _build_protein_cif([("A", "ALA", 3)])
    _write_structure_tree(seed_dir, "2k_30gd", 1, cif_text)
    struct_root = score_baseline._find_structure_root(seed_dir)
    assert struct_root is not None

    fold_input = tmp_path / "fold_input.json"
    fold_input.write_text("{}", encoding="utf-8")
    ref_cif = tmp_path / "ref.cif"
    ref_cif.write_text(cif_text, encoding="utf-8")
    ccd_path = tmp_path / "ccd.json"
    ccd_path.write_text("{}", encoding="utf-8")
    bench_targets = tmp_path / "bench_targets.csv"
    bench_targets.write_text("pdb_id,category\n2k_30gd,protein-complex\n", encoding="utf-8")
    chain_maps = tmp_path / "chain_maps.json"
    chain_maps.write_text('{"2k_30gd": {}}', encoding="utf-8")
    out_csv = tmp_path / "interfaces.csv"

    captured: dict[str, object] = {}

    def _fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = list(cmd)
        staged_root = Path(cmd[cmd.index("--root") + 1])
        program_dir = staged_root / "official" / "2k_30gd"
        found_csv = score_structures.ranking_csv(program_dir)
        captured["ranking_csv"] = found_csv
        assert found_csv is not None and found_csv.is_file()
        name = found_csv.name.removesuffix("_ranking_scores.csv")
        model_path = score_structures.model_cif(found_csv.parent, name, 1, 1)
        captured["model_cif_exists"] = model_path.is_file()
        targets_file = Path(cmd[cmd.index("--targets") + 1])
        captured["targets_text"] = targets_file.read_text(encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(score_baseline.subprocess, "run", _fake_run)

    status = score_baseline._score_interfaces(
        struct_root,
        ("2k_30gd", fold_input, ref_cif),
        ccd_path,
        out_csv,
        bench_targets=bench_targets,
        chain_maps=chain_maps,
        all_samples=True,
    )
    assert status == "ok"
    cmd = captured["cmd"]
    assert isinstance(cmd, list)
    assert cmd[cmd.index("--programs") + 1] == "official"
    assert cmd[cmd.index("--bench-targets") + 1] == str(bench_targets)
    assert cmd[cmd.index("--chain-maps") + 1] == str(chain_maps)
    assert "--all-samples" in cmd
    assert captured["model_cif_exists"] is True
    assert captured["targets_text"] == f"2k_30gd\t{fold_input}\t{ref_cif}\n"


def test_run_official_baseline_summary_dir_override_and_job_env(tmp_path: Path) -> None:
    fold_json = tmp_path / "t1.json"
    fold_json.write_text(json.dumps({"name": "T1", "sequences": []}), encoding="utf-8")
    ref_cif = tmp_path / "t1.cif"
    ref_cif.write_text(_build_protein_cif([("A", "ALA", 3)]), encoding="utf-8")
    targets_tsv = tmp_path / "targets.tsv"
    targets_tsv.write_text(f"T1\t{fold_json}\t{ref_cif}\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    alt_summary = tmp_path / "out" / "summary_geom"

    proc = subprocess.run(
        [
            "bash",
            str(RUNNER_SH),
            "--out",
            str(out_dir),
            "--targets",
            str(targets_tsv),
            "--stage",
            "score",
            "--summary-dir",
            str(alt_summary),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert f"--out-dir {alt_summary.resolve()}" in proc.stdout

    env = {
        **os.environ,
        "SF_REPO": str(REPO),
        "SF_DATA": str(tmp_path / "scratch"),
        "BASELINE_STAGE": "score",
        "BASELINE_OUT": str(out_dir),
        "BASELINE_TARGETS": str(targets_tsv),
        "BASELINE_SUMMARY_DIR": str(alt_summary),
        "BASELINE_DRY_RUN": "1",
    }
    proc_job = subprocess.run(
        ["bash", str(JOB_SH)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_job.returncode == 0, proc_job.stderr
    assert f"--out-dir {alt_summary.resolve()}" in proc_job.stdout





