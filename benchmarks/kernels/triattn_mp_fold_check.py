"""Level-3 paired whole-model AF3 folding accuracy & speedup check for opt-in SM90 mixed-precision attention.

Runs paired full DeepMind-settings StreamFold AF3 folds (11 trunk passes, 5 diffusion samples, 200 steps,
same featurized batch, weights, GPU, and generator seed) comparing the untouched BF16 control against
an opt-in SM90 mixed-precision triangle-attention preset, then writes mmCIFs and scores all 5 samples
for TM-score, CA lDDT, ranking score, and (when a pinned CCP4 monomer library is given) heavy-atom
clashes / bond-distance / bond-angle outliers.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

TARGET_SPECS: dict[str, dict[str, str]] = {
    "L1": {
        "name": "7uxt-assembly1",
        "bundle": "run/accuracy_long_20260924/features/L1",
        "batch_tpl": "7uxt-assembly1_seed-{seed}_batch.pkl.zst",
        "fold_input": "run/accuracy_long_20260924/inputs/L1.json",
        "targets_tsv": "run/accuracy_long_20260924/targets.tsv",
    },
    "9RVY": {
        "name": "9rvy",
        "bundle": "bench_v2/tier1_inputs_20261002/complexes/9rvy",
        "batch_tpl": "9rvy_seed-{seed}_batch.pkl.zst",
        "fold_input": "bench_v2/tier1_inputs_20261002/complexes/9rvy/9rvy.json",
        "targets_tsv_repo": "benchmarks/records/fuse_runs/accuracy_t3_check_fuse1/logs/prep_parallel/refcheck/items/9RVY.tsv",
    },
}


def _run_cmd(argv: list[str], *, cwd: Path, env: dict[str, str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("wb") as fh:
        rc = subprocess.run(argv, cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT, check=False).returncode
    if rc != 0:
        tail = log.read_text(errors="replace").splitlines()[-40:]
        raise RuntimeError(f"command failed (rc={rc}): {' '.join(argv)}\n" + "\n".join(tail))


def _fold_arm(
    *,
    repo: Path,
    fold_py: Path,
    batch: Path,
    weights: Path,
    out_npz: Path,
    seed: int,
    preset: str | None,
    env: dict[str, str],
    log: Path,
) -> dict:
    fold_script = repo / "benchmarks/run/fold_target.py"
    fold_args = [
        "--batch", str(batch), "--weights", str(weights), "--out", str(out_npz),
        "--seed", str(seed), "--recycles", "10", "--samples", "5", "--steps", "200",
        "--mode", "store", "--offload", "none",
    ]
    if preset is None:
        argv = [str(fold_py), "-B", str(fold_script), *fold_args]
    else:
        shim = (
            "import runpy, sys, src.ops.triangle as t; "
            "t.attention_sm90_mp = sys.argv[1]; "
            "sys.path.insert(0, sys.argv[2]); "
            "sys.argv = [sys.argv[3], *sys.argv[4:]]; "
            "runpy.run_path(sys.argv[0], run_name='__main__')"
        )
        argv = [str(fold_py), "-B", "-c", shim, preset, str(fold_script.parent), str(fold_script), *fold_args]
    _run_cmd(argv, cwd=repo, env=env, log=log)
    status = json.loads(out_npz.with_suffix(".status.json").read_text(encoding="utf-8"))
    if status.get("status") != "fit":
        raise RuntimeError(f"fold did not fit: {status}")
    meta = json.loads(out_npz.with_suffix(".json").read_text(encoding="utf-8"))
    return {"status": status, "meta": meta}


def _read_accuracy_csv(path: Path) -> list[dict]:
    rows = []
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("sample", "").isdigit():
                rows.append({
                    "sample": int(row["sample"]),
                    "top_ranked": row.get("top_ranked") == "True",
                    "ranking_score": float(row["ranking_score"]),
                    "tm_score": float(row["tm_score"]),
                    "lddt": float(row["lddt"]),
                    "rmsd": float(row["rmsd"]) if row.get("rmsd") else None,
                    "model_cif": row["model_cif"],
                })
    rows.sort(key=lambda r: r["sample"])
    return rows


def _score_geometry_rows(
    rows: list[dict], *, repo: Path, data: Path, monlib: Path, monlib_sha: str | None, out_dir: Path
) -> dict[int, dict]:
    spec_path = out_dir / "geom_spec.json"
    out_path = out_dir / "geom_out.json"
    spec_path.write_text(json.dumps({"rows": rows, "monlib": str(monlib), "monlib_sha": monlib_sha}), encoding="utf-8")
    worker = "\n".join([
        "import json, sys",
        "from pathlib import Path",
        "from benchmarks.accuracy.geometry_counts import score_geometry",
        "from benchmarks.accuracy.geometry_mapping import freeze_mapping",
        "from benchmarks.accuracy.geometry_resources import verify_monlib",
        "spec = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))",
        "monlib = Path(spec['monlib'])",
        "if spec.get('monlib_sha'):",
        "    verify_monlib(monlib, spec['monlib_sha'])",
        "rows = spec['rows']",
        "top = next((r for r in rows if r['top_ranked']), rows[0])",
        "mapping = freeze_mapping(Path(top['model_cif']), monlib)",
        "out = {}",
        "for r in rows:",
        "    sc = score_geometry(mapping.coordinates(Path(r['model_cif'])), mapping.radii, mapping.bonds, mapping.angles)",
        "    out[str(r['sample'])] = {",
        "        k: {'affected': sc[k]['affected'], 'eligible': sc[k]['eligible'], 'fraction': round(sc[k]['fraction'], 6)}",
        "        for k in ('atom_pair_clashes', 'bond_distance_outliers', 'bond_angle_outliers')",
        "    }",
        "Path(sys.argv[2]).write_text(json.dumps(out, indent=2) + '\\n', encoding='utf-8')",
    ])
    uv = Path("/home/tae/.local/bin/uv")
    base = data / "venvs/boltz-cp-scoring/bin/python"
    shared_cache = data / "runs/output/bf16_pair_016_geometry/cache/uv"
    if shared_cache.is_dir():
        cache = shared_cache
        offline_args = ["--offline"]
    else:
        cache = out_dir / ".uv_cache"
        cache.mkdir(parents=True, exist_ok=True)
        offline_args = []
    geom_env = {
        **os.environ,
        "PYTHONPATH": str(repo),
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
        "UV_CACHE_DIR": str(cache),
        "UV_NO_PROGRESS": "1",
    }
    if uv.is_file() and base.exists():
        argv = [
            str(uv), "run", *offline_args, "--no-project", "--no-config", "--no-python-downloads",
            "--python", str(base), "--with", "gemmi==0.7.5", "--with", "numpy==2.2.6", "--with", "scipy==1.15.3",
            "python", "-B", "-c", worker, str(spec_path), str(out_path),
        ]
    else:
        argv = [sys.executable, "-B", "-c", worker, str(spec_path), str(out_path)]
    _run_cmd(argv, cwd=repo, env=geom_env, log=out_dir / "geom.log")
    raw = json.loads(out_path.read_text(encoding="utf-8"))
    return {int(k): v for k, v in raw.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--preset", required=True, help="SM90 MP preset name in src.kernels.triattn_sm90_mp.SM90_MP_PRESETS")
    p.add_argument("--targets", default="L1,9RVY")
    p.add_argument("--seeds", default="1")
    p.add_argument("--repo", type=Path, default=Path("/home/tae/boltz-cp"))
    p.add_argument("--data", type=Path, default=Path("/mnt/fuse4_data/tae"))
    p.add_argument("--fold-python", type=Path, default=None)
    p.add_argument("--monlib", type=Path, default=None)
    p.add_argument("--monlib-sha256", default=None)
    p.add_argument(
        "--rescore-geometry",
        action="store_true",
        help="Read existing <out>/fold_check.json and score geometry on its already-written mmCIFs.",
    )
    args = p.parse_args()

    repo = args.repo.resolve()
    data = args.data.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.rescore_geometry:
        if args.monlib is None or not args.monlib.is_dir():
            raise SystemExit("FAIL: --rescore-geometry requires an existing --monlib directory")
        fc_path = out / "fold_check.json"
        results = json.loads(fc_path.read_text(encoding="utf-8"))
        for pair_rec in results["targets"]:
            tid = pair_rec["target"]
            seed = pair_rec["seed"]
            for arm_name, arm_rec in pair_rec["arms"].items():
                arm_dir = out / f"{tid}_seed{seed}" / arm_name
                geom = _score_geometry_rows(
                    arm_rec["samples"],
                    repo=repo,
                    data=data,
                    monlib=args.monlib,
                    monlib_sha=args.monlib_sha256,
                    out_dir=arm_dir,
                )
                arm_rec["geometry"] = geom
                print(f"[geom] {tid} seed={seed} arm={arm_name}: {geom}")
        fc_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print("=== Geometry rescore complete ===")
        return
    fold_py = args.fold_python or Path(sys.executable)
    af3_repo = repo / "benchmarks-models/alphafold3"
    af3_py = af3_repo / ".venv/bin/python"
    weights = data / "alphafold3-weights/af3.bin.zst"
    usalign = data / "tools/USalign/USalign"

    base_env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(repo)}
    cpu_env = {**base_env, "PYTHONPATH": str(af3_repo / "src"), "JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": ""}

    targets = [x.strip() for x in args.targets.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    results = {"preset": args.preset, "targets": []}

    for tid in targets:
        spec = TARGET_SPECS[tid]
        bundle = data / spec["bundle"]
        fold_input = data / spec["fold_input"]
        targets_tsv = (repo / spec["targets_tsv_repo"]) if "targets_tsv_repo" in spec else (data / spec["targets_tsv"])
        if not fold_input.exists():
            # Fall back to any json inside the bundle directory.
            jsons = sorted(bundle.glob("*.json"))
            if jsons:
                fold_input = jsons[0]
        for seed in seeds:
            batch = bundle / spec["batch_tpl"].format(seed=seed)
            pair_rec = {"target": tid, "seed": seed, "batch": str(batch), "arms": {}}
            for arm_name, preset in (("control_bf16", None), (args.preset, args.preset)):
                arm_dir = out / f"{tid}_seed{seed}" / arm_name
                prog_dir = arm_dir / "streamfold" / tid
                raw_dir = prog_dir / "raw"
                raw_dir.mkdir(parents=True, exist_ok=True)
                out_npz = raw_dir / f"{spec['name']}_seed-{seed}_output.npz"
                print(f"[fold] {tid} seed={seed} arm={arm_name} preset={preset}")
                fold_info = _fold_arm(
                    repo=repo, fold_py=fold_py, batch=batch, weights=weights, out_npz=out_npz,
                    seed=seed, preset=preset, env=base_env, log=arm_dir / "fold.log",
                )
                (prog_dir / "job.txt").write_text(f"slurm_job={os.environ.get('SLURM_JOB_ID', 'local')}\n")
                _run_cmd(
                    [str(af3_py), str(repo / "benchmarks/fuse/write_mmcif.py"), "--af3-repo", str(af3_repo),
                     "--fold-input", str(fold_input), "--features", str(bundle), "--results", str(raw_dir),
                     "--output-dir", str(prog_dir), "--seeds", str(seed)],
                    cwd=repo, env=cpu_env, log=arm_dir / "write.log",
                )
                acc_csv = arm_dir / "accuracy.csv"
                single_tsv = arm_dir / f"{tid}.tsv"
                matched = [ln for ln in targets_tsv.read_text(encoding="utf-8").splitlines() if ln.split() and ln.split()[0] == tid]
                if not matched:
                    raise RuntimeError(f"target {tid} not found in {targets_tsv}")
                single_tsv.write_text("\n".join(matched) + "\n", encoding="utf-8")
                _run_cmd(
                    [str(af3_py), str(repo / "benchmarks/accuracy/score_structures.py"), "--root", str(arm_dir),
                     "--targets", str(single_tsv), "--programs", "streamfold", "--residue-match", "align",
                     "--reference-numbering", "label", "--usalign", str(usalign), "--csv", str(acc_csv),
                     "--all-samples"],
                    cwd=repo, env=cpu_env, log=arm_dir / "score.log",
                )
                rows = _read_accuracy_csv(acc_csv)
                geom = None
                if args.monlib is not None and args.monlib.is_dir():
                    geom = _score_geometry_rows(
                        rows, repo=repo, data=data, monlib=args.monlib, monlib_sha=args.monlib_sha256, out_dir=arm_dir
                    )
                top = next((r for r in rows if r["top_ranked"]), rows[0])
                meta = fold_info["meta"]
                pair_rec["arms"][arm_name] = {
                    "wall_s": meta.get("seconds"),
                    "peak_allocated_gib": meta.get("peak_allocated_gib"),
                    "peak_reserved_gib": meta.get("peak_reserved_gib"),
                    "top_tm_score": top["tm_score"],
                    "top_lddt": top["lddt"],
                    "top_ranking_score": top["ranking_score"],
                    "mean_tm_score": round(statistics.mean(r["tm_score"] for r in rows), 5),
                    "mean_lddt": round(statistics.mean(r["lddt"] for r in rows), 5),
                    "samples": rows,
                    "geometry": geom,
                    "meta": meta,
                }
                print(
                    f"  -> {arm_name}: wall={pair_rec['arms'][arm_name]['wall_s']}s "
                    f"alloc={pair_rec['arms'][arm_name]['peak_allocated_gib']}GiB "
                    f"top_TM={top['tm_score']:.4f} mean_TM={pair_rec['arms'][arm_name]['mean_tm_score']:.4f} "
                    f"top_lDDT={top['lddt']:.4f} mean_lDDT={pair_rec['arms'][arm_name]['mean_lddt']:.4f}"
                )
            ctrl = pair_rec["arms"]["control_bf16"]
            cand = pair_rec["arms"][args.preset]
            pair_rec["delta_cand_minus_ctrl"] = {
                "top_tm_score": round(cand["top_tm_score"] - ctrl["top_tm_score"], 5),
                "mean_tm_score": round(cand["mean_tm_score"] - ctrl["mean_tm_score"], 5),
                "top_lddt": round(cand["top_lddt"] - ctrl["top_lddt"], 5),
                "mean_lddt": round(cand["mean_lddt"] - ctrl["mean_lddt"], 5),
            }
            results["targets"].append(pair_rec)
            (out / "fold_check.json").write_text(json.dumps(results, indent=2) + "\n")
    print("=== Level-3 whole-model fold check complete ===")


if __name__ == "__main__":
    main()
