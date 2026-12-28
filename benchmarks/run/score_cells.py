"""Parallel and resumable per-cell CPU scoring helper for ``resfold_benchmark.py``.

Kept free of PyTorch and folding-model imports so ``spawn`` worker processes
start quickly with minimal memory overhead and never deadlock on OpenMP/CUDA.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import multiprocessing
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SCORE_CACHE_SCHEMA_VERSION = 1
SCORE_CACHE_FILENAME = "score_cache.json"
_WORKER_SINGLE_THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def default_acc_info() -> dict[str, Any]:
    return {
        "tm_score": None,
        "rmsd": None,
        "lddt": None,
        "lddt_matched_residues": None,
        "lddt_reference_residues": None,
        "usalign_options": None,
        "geometry_status": "not_requested",
        "clashes_top": None,
        "bond_outliers_top": None,
        "angle_outliers_top": None,
    }


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _file_fingerprint(path: Path) -> dict[str, Any] | None:
    try:
        if not path.is_file():
            return None
        st = path.stat()
    except OSError:
        return None
    return {
        "path": str(path.resolve()),
        "size": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
    }


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _is_exact_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def build_score_cache_identity(
    *,
    sroot: Path,
    seed: int,
    top_sample_hint: int,
    ref_path: Path | None,
    usalign_bin: str,
    usalign_available: bool,
    monlib_dir: Path | None,
    usalign_fast: bool = False,
) -> dict[str, Any] | None:
    """Build exact input identity for per-cell score caching, or None if inputs are incomplete."""
    from benchmarks.accuracy import score_structures
    from tools.official_baseline import score_baseline

    ranking_csv = score_baseline._ranking_csv_in(sroot)
    if ranking_csv is None:
        return None
    ranking_fp = _file_fingerprint(ranking_csv)
    if ranking_fp is None:
        return None

    name = ranking_csv.name.removesuffix("_ranking_scores.csv")
    try:
        seed_samples = [row for row in score_structures.every_sample(ranking_csv) if row[0] == int(seed)]
    except (OSError, ValueError, KeyError):
        return None
    if not seed_samples:
        return None

    sample_cifs: list[dict[str, Any]] = []
    for s_seed, sample_idx, _ in sorted(seed_samples, key=lambda r: int(r[1])):
        cif_path = score_structures.model_cif(sroot, name, s_seed, sample_idx)
        cif_fp = _file_fingerprint(cif_path)
        if cif_fp is None:
            return None
        sample_cifs.append({"sample": int(sample_idx), **cif_fp})

    usalign_fp = _file_fingerprint(Path(usalign_bin)) if usalign_available else None
    if usalign_available and usalign_fp is None:
        return None
    ref_fp = _file_fingerprint(ref_path) if (ref_path is not None and ref_path.is_file()) else None
    return {
        "schema_version": SCORE_CACHE_SCHEMA_VERSION,
        "seed": int(seed),
        "top_sample_hint": int(top_sample_hint),
        "structure_root": str(sroot.resolve()),
        "ranking_csv": ranking_fp,
        "sample_cifs": sample_cifs,
        "usalign_available": bool(usalign_available),
        "usalign": usalign_fp,
        "usalign_fast": bool(usalign_fast),
        "reference_cif": ref_fp,
        "monlib_dir": str(monlib_dir.resolve()) if monlib_dir is not None else None,
        "monlib_exists": bool(monlib_dir.is_dir()) if monlib_dir is not None else False,
    }


def is_cacheable_score_result(
    acc_info: Mapping[str, Any],
    *,
    expect_tm_lddt: bool,
    expect_geometry: bool,
) -> bool:
    """Return True only for complete, error-free scoring results."""
    if "tm_lddt_error" in acc_info or "geometry_error" in acc_info:
        return False
    if expect_tm_lddt:
        if not (
            _is_finite_number(acc_info.get("tm_score"))
            and _is_finite_number(acc_info.get("rmsd"))
            and _is_exact_int(acc_info.get("lddt_matched_residues"))
            and _is_exact_int(acc_info.get("lddt_reference_residues"))
        ):
            return False
        matched = int(acc_info["lddt_matched_residues"])
        lddt_val = acc_info.get("lddt")
        if matched >= 2 and not _is_finite_number(lddt_val):
            return False
        if lddt_val is not None and not _is_finite_number(lddt_val):
            return False
        usalign_opts = acc_info.get("usalign_options")
        if not isinstance(usalign_opts, str) or not usalign_opts.strip():
            return False
    else:
        if acc_info.get("tm_score") is not None or acc_info.get("usalign_options") is not None:
            return False

    geom_status = acc_info.get("geometry_status")
    if expect_geometry:
        if geom_status != "ok":
            return False
        if not (
            _is_exact_int(acc_info.get("clashes_top"))
            and _is_exact_int(acc_info.get("bond_outliers_top"))
            and _is_exact_int(acc_info.get("angle_outliers_top"))
        ):
            return False
    else:
        if geom_status != "not_requested":
            return False
    return True


def load_valid_score_cache(
    cache_path: Path,
    expected_identity: Mapping[str, Any] | None,
    *,
    expect_tm_lddt: bool,
    expect_geometry: bool,
) -> dict[str, Any] | None:
    """Return cached ``acc_info`` only when schema, full input identity, and completeness match."""
    if expected_identity is None or not cache_path.is_file():
        return None
    try:
        doc = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(doc, dict):
        return None
    if doc.get("schema_version") != SCORE_CACHE_SCHEMA_VERSION:
        return None
    if doc.get("identity") != expected_identity:
        return None
    raw_acc = doc.get("acc_info")
    if not isinstance(raw_acc, dict):
        return None
    if not is_cacheable_score_result(
        raw_acc,
        expect_tm_lddt=expect_tm_lddt,
        expect_geometry=expect_geometry,
    ):
        return None
    clean = default_acc_info()
    for key in clean:
        if key in raw_acc:
            clean[key] = raw_acc[key]
    return clean


def _task_expect_flags(task: Mapping[str, Any]) -> tuple[bool, bool, Path | None, Path | None]:
    ref_str = task.get("reference_cif")
    ref_path = Path(ref_str) if ref_str else None
    monlib_str = task.get("monlib_dir")
    monlib_dir = Path(monlib_str) if monlib_str else None
    expect_tm_lddt = bool(ref_path is not None and ref_path.is_file() and task["usalign_available"])
    expect_geometry = monlib_dir is not None
    return expect_tm_lddt, expect_geometry, ref_path, monlib_dir


def score_cell_task(task: dict[str, Any]) -> dict[str, Any]:
    """Score one fitted benchmark cell (TM/lDDT + geometry) and atomically persist valid cache."""
    from tools.official_baseline import score_baseline

    cell_key = tuple(task["cell_key"])
    model, arm, case_name, seed = cell_key
    cell_dir = Path(task["cell_dir"])
    sroot = Path(task["structure_root"])
    top_sample = int(task["top_sample"])
    usalign_bin = str(task["usalign_bin"])
    usalign_available = bool(task["usalign_available"])
    usalign_fast = bool(task.get("usalign_fast", False))
    use_score_cache = bool(task["use_score_cache"])
    expect_tm_lddt, expect_geometry, ref_path, monlib_dir = _task_expect_flags(task)

    cache_path = cell_dir / SCORE_CACHE_FILENAME
    cache_identity = build_score_cache_identity(
        sroot=sroot,
        seed=int(seed),
        top_sample_hint=top_sample,
        ref_path=ref_path,
        usalign_bin=usalign_bin,
        usalign_available=usalign_available,
        monlib_dir=monlib_dir,
        usalign_fast=usalign_fast,
    )
    if use_score_cache:
        cached = load_valid_score_cache(
            cache_path,
            cache_identity,
            expect_tm_lddt=expect_tm_lddt,
            expect_geometry=expect_geometry,
        )
        if cached is not None:
            return {
                "cell_key": cell_key,
                "acc_info": cached,
                "cached": True,
                "elapsed_s": 0.0,
                "warnings": [],
            }

    t0 = time.perf_counter()
    acc_info = default_acc_info()
    warnings: list[str] = []

    if expect_tm_lddt and ref_path is not None:
        try:
            top_m, _ = score_baseline._score_tm_lddt(
                sroot,
                int(seed),
                ref_path,
                usalign_bin,
                "align",
                "label",
                0.05,
                all_samples=False,
                usalign_fast=usalign_fast,
            )
            tm_v = float(top_m["tm_score"])
            rmsd_v = float(top_m["rmsd"])
            lddt_v = float(top_m["lddt"])
            acc_info["tm_score"] = None if math.isnan(tm_v) else round(tm_v, 5)
            acc_info["rmsd"] = None if math.isnan(rmsd_v) else round(rmsd_v, 4)
            acc_info["lddt"] = None if math.isnan(lddt_v) else round(lddt_v, 5)
            acc_info["lddt_matched_residues"] = int(top_m["lddt_matched_residues"])
            acc_info["lddt_reference_residues"] = int(top_m["lddt_reference_residues"])
            acc_info["usalign_options"] = top_m.get("usalign_options")
            top_sample = int(top_m["sample"])
        except (Exception, SystemExit) as exc:
            warnings.append(f"warning: TM/lDDT scoring failed for {model}/{arm}/{case_name}/seed-{seed}: {exc}")
            acc_info["tm_lddt_error"] = str(exc)

    try:
        geom = score_baseline._score_geometry_for_seed(sroot, int(seed), top_sample, monlib_dir)
        acc_info["geometry_status"] = geom.get("geometry_status")
        acc_info["clashes_top"] = geom.get("clashes_top")
        acc_info["bond_outliers_top"] = geom.get("bond_outliers_top")
        acc_info["angle_outliers_top"] = geom.get("angle_outliers_top")
    except (Exception, SystemExit) as exc:
        warnings.append(f"warning: geometry scoring failed for {model}/{arm}/{case_name}/seed-{seed}: {exc}")
        acc_info["geometry_status"] = "error"
        acc_info["geometry_error"] = str(exc)

    elapsed_s = round(time.perf_counter() - t0, 3)

    if cache_identity is not None and is_cacheable_score_result(
        acc_info,
        expect_tm_lddt=expect_tm_lddt,
        expect_geometry=expect_geometry,
    ):
        _write_json_atomic(
            cache_path,
            {
                "schema_version": SCORE_CACHE_SCHEMA_VERSION,
                "identity": cache_identity,
                "acc_info": acc_info,
                "elapsed_s": elapsed_s,
            },
        )

    return {
        "cell_key": cell_key,
        "acc_info": acc_info,
        "cached": False,
        "elapsed_s": elapsed_s,
        "warnings": warnings,
    }


def score_cells_batch(
    tasks: Sequence[dict[str, Any]],
    *,
    score_workers: int = 1,
    on_complete: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> dict[tuple[str, str, str, int], dict[str, Any]]:
    """Score a batch of cells using cache lookup + optional spawn ProcessPoolExecutor."""
    if int(score_workers) < 1:
        raise ValueError(f"score_workers must be >= 1, got {score_workers}")

    total = len(tasks)
    results: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    pending: list[dict[str, Any]] = []
    done = 0

    for task in tasks:
        cell_key = tuple(task["cell_key"])
        if task["use_score_cache"]:
            expect_tm_lddt, expect_geometry, ref_path, monlib_dir = _task_expect_flags(task)
            cache_identity = build_score_cache_identity(
                sroot=Path(task["structure_root"]),
                seed=int(cell_key[3]),
                top_sample_hint=int(task["top_sample"]),
                ref_path=ref_path,
                usalign_bin=str(task["usalign_bin"]),
                usalign_available=bool(task["usalign_available"]),
                monlib_dir=monlib_dir,
                usalign_fast=bool(task.get("usalign_fast", False)),
            )
            cached = load_valid_score_cache(
                Path(task["cell_dir"]) / SCORE_CACHE_FILENAME,
                cache_identity,
                expect_tm_lddt=expect_tm_lddt,
                expect_geometry=expect_geometry,
            )
            if cached is not None:
                res = {
                    "cell_key": cell_key,
                    "acc_info": cached,
                    "cached": True,
                    "elapsed_s": 0.0,
                    "warnings": [],
                }
                results[cell_key] = res
                done += 1
                if on_complete is not None:
                    on_complete(done, total, res)
                continue
        pending.append(task)

    if not pending:
        return results

    if int(score_workers) == 1 or len(pending) == 1:
        for task in pending:
            res = score_cell_task(task)
            results[tuple(res["cell_key"])] = res
            done += 1
            if on_complete is not None:
                on_complete(done, total, res)
        return results

    saved_env: dict[str, str | None] = {k: os.environ.get(k) for k in (*_WORKER_SINGLE_THREAD_ENV, "PYTHONPATH")}
    try:
        for k in _WORKER_SINGLE_THREAD_ENV:
            os.environ[k] = "1"
        repo_str = str(REPO)
        cur_pypath = os.environ.get("PYTHONPATH", "")
        pypath_parts = [p for p in cur_pypath.split(os.pathsep) if p]
        if repo_str not in pypath_parts:
            os.environ["PYTHONPATH"] = os.pathsep.join([repo_str, *pypath_parts])

        mp_ctx = multiprocessing.get_context("spawn")
        max_workers = min(int(score_workers), len(pending))
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers, mp_context=mp_ctx) as pool:
            fut_to_task = {pool.submit(score_cell_task, task): task for task in pending}
            for fut in concurrent.futures.as_completed(fut_to_task):
                task = fut_to_task[fut]
                cell_key = tuple(task["cell_key"])
                model, arm, case_name, seed = cell_key
                try:
                    res = fut.result()
                except Exception as exc:  # pragma: no cover - defensive worker crash guard
                    err_info = default_acc_info()
                    err_info["tm_lddt_error"] = f"scoring worker failed: {exc}"
                    err_info["geometry_status"] = "error"
                    err_info["geometry_error"] = f"scoring worker failed: {exc}"
                    res = {
                        "cell_key": cell_key,
                        "acc_info": err_info,
                        "cached": False,
                        "elapsed_s": 0.0,
                        "warnings": [
                            f"warning: scoring worker failed for {model}/{arm}/{case_name}/seed-{seed}: {exc}"
                        ],
                    }
                results[cell_key] = res
                done += 1
                if on_complete is not None:
                    on_complete(done, total, res)
    finally:
        for k, old in saved_env.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old

    return results
