#!/usr/bin/env python3
"""Move the approved fuse folders and repair operational paths; dry run by default."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.input_relocation import previous_input_identity  # noqa: E402

ENV_NAMES = (
    "boltz2",
    "opendde-1.2.0",
    "openfold3-0.5.0",
    "openfold3-p2-0.4.3",
    "openfold3-pr318-f5e8e016",
    "openfold3-pr321-5f9f58c4",
)
NATIVE = ("openfold3_inputs_32fd8899", "opendde_inputs_684204ee")
MOVES = (
    ("alphafold3-weights/af3.bin.zst", "weights/af3/af3.bin.zst"),
    ("weights/bench_v2", "weights/programs"),
    *((f"venvs/bench_v2/{name}", f"venvs/{name}") for name in ENV_NAMES),
    ("envs/kit_af3_torch", "venvs/kit_af3_torch"),
    ("bench_v2/tier1_inputs_20261002", "inputs/synthetic/ladder-20261002"),
    ("bench_v2/targets", "inputs/real/targets"),
    ("bench_v2/port_real_inputs", "inputs/real/port_real_inputs"),
    ("long_input", "inputs/real/long_input"),
    ("bench_v2/msa", "inputs/native/msa"),
    *((f"bench_v2/{name}", f"inputs/native/{name}") for name in NATIVE),
    ("bench_v2/boltz2_port_inputs_20261011", "inputs/native/boltz2_port_inputs_20261011"),
    ("measure/runs", "runs/output"),
    ("measure/logs", "runs/logs"),
)
MERGE_MOVES = (
    ("measure/runs", "runs/output"),
    ("measure/logs", "runs/logs"),
)
_MERGE_SOURCES = tuple(f"{old}/" for old, _ in MERGE_MOVES)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def remap(path: Path, root: Path, moves=MOVES) -> Path:
    for old, new in sorted(moves, key=lambda pair: len(pair[0]), reverse=True):
        if path == root / old or path.is_relative_to(root / old):
            return root / new / path.relative_to(root / old)
    return path


def replace_paths(data: bytes, root: Path, moves=MOVES) -> bytes:
    pairs = [(str(root / old).encode(), str(root / new).encode()) for old, new in moves]
    lookup = dict(pairs)
    pattern = b"|".join(
        re.escape(old) + rb"(?![A-Za-z0-9_.-])" for old, _ in sorted(pairs, key=lambda p: -len(p[0]))
    )
    return re.sub(pattern, lambda match: lookup[match.group()], data)


def regular(path: Path) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular file: {path}")


def no_symlink_parents(path: Path, root: Path) -> None:
    if path != Path(os.path.normpath(path)) or not path.is_relative_to(root):
        raise ValueError(f"path escapes data root: {path}")
    for part in (path, *path.parents):
        if part.is_symlink():
            raise ValueError(f"symlink in operation path: {part}")
        if part == root:
            break


def preflight(root: Path, moves=MOVES) -> list[dict]:
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"expected a real data root: {root}")
    plans = []
    for old, new in moves:
        source, target = root / old, root / new
        no_symlink_parents(source, root)
        no_symlink_parents(target, root)
        if not source.exists():
            raise ValueError(f"missing source: {source}")
        if not target.parent.is_dir():
            raise ValueError(f"missing destination parent: {target.parent}")
        if (old, new) in MERGE_MOVES and not source.is_dir():
            raise ValueError(f"expected a directory: {source}")
        if (old, new) in MERGE_MOVES and target.is_dir():
            if source.stat().st_dev != target.stat().st_dev:
                raise ValueError(f"move crosses filesystems: {source}")
            children = []
            for child in sorted(source.iterdir()):
                destination = target / child.name
                if destination.exists() or destination.is_symlink():
                    raise ValueError(f"destination is occupied: {destination}")
                children.append((f"{old}/{child.name}", f"{new}/{child.name}"))
            plans.extend(preflight(root, children))
            continue
        if target.exists() and not (source.is_dir() and target.is_dir() and not any(target.iterdir())):
            raise ValueError(f"destination is occupied: {target}")
        info = source.stat()
        if info.st_dev != target.parent.stat().st_dev:
            raise ValueError(f"move crosses filesystems: {source}")
        plans.append(
            {
                "source": old,
                "target": new,
                "inode": info.st_ino,
                "device": info.st_dev,
                "merge_child": old.startswith(_MERGE_SOURCES),
            }
        )
    return plans


def validate_resume_moves(plan_moves: list[dict], plan_merged=None, moves=MOVES) -> None:
    if not isinstance(plan_moves, list) or not all(isinstance(row, dict) for row in plan_moves):
        raise ValueError("resume report does not contain the approved move map")
    index = 0
    expected_merged = []
    for old, new in moves:
        if (old, new) in MERGE_MOVES:
            if (
                index < len(plan_moves)
                and (plan_moves[index].get("source"), plan_moves[index].get("target")) == (old, new)
                and not plan_moves[index].get("merge_child")
            ):
                index += 1
                continue
            expected_merged.append([old, new])
            names = []
            while index < len(plan_moves) and str(plan_moves[index].get("source", "")).startswith(f"{old}/"):
                row = plan_moves[index]
                src_rel = str(row["source"]).removeprefix(f"{old}/")
                dst_prefix = f"{new}/"
                target_text = str(row.get("target", ""))
                if (
                    row.get("merge_child") is not True
                    or not isinstance(row.get("source"), str)
                    or not isinstance(row.get("target"), str)
                    or not target_text.startswith(dst_prefix)
                    or target_text.removeprefix(dst_prefix) != src_rel
                    or not src_rel
                    or "/" in src_rel
                    or src_rel in (".", "..")
                ):
                    raise ValueError("resume report does not contain the approved move map")
                names.append(src_rel)
                index += 1
            if names != sorted(set(names)):
                raise ValueError("resume report does not contain the approved move map")
            continue
        if (
            index >= len(plan_moves)
            or (plan_moves[index].get("source"), plan_moves[index].get("target")) != (old, new)
            or plan_moves[index].get("merge_child")
        ):
            raise ValueError("resume report does not contain the approved move map")
        index += 1
    if index != len(plan_moves):
        raise ValueError("resume report does not contain the approved move map")
    if plan_merged is not None and plan_merged != expected_merged:
        raise ValueError("resume report does not contain the approved move map")


def native_edits(root: Path) -> dict[Path, bytes]:
    edits = {}
    for name in NATIVE:
        folder = root / "bench_v2" / name
        manifest = folder / "manifest.json"
        regular(manifest)
        records = json.loads(manifest.read_text())
        updated = []
        source_hashes = {}
        for record in records:
            source_batch = Path(record["source_batch"])
            no_symlink_parents(source_batch, root)
            regular(source_batch)
            if source_batch not in source_hashes:
                source_hashes[source_batch] = file_sha(source_batch)
            if source_hashes[source_batch] != record["source_batch_sha256"]:
                raise ValueError(f"source batch hash mismatch before migration: {source_batch}")
            path, msa = Path(record["input_file"]), Path(record["msa_file"])
            if not path.is_relative_to(folder) or not msa.is_relative_to(path.parent):
                raise ValueError(f"native manifest path escapes its input folder: {path}")
            no_symlink_parents(path, root)
            no_symlink_parents(msa, root)
            regular(path)
            regular(msa)
            before = path.read_bytes()
            if sha(before) != record["input_sha256"] or file_sha(msa) != record["msa_sha256"]:
                raise ValueError(f"native input hash mismatch before migration: {path}")
            metadata = path.parent / "metadata.json"
            regular(metadata)
            if json.loads(metadata.read_text()) != record:
                raise ValueError(f"native metadata differs from manifest: {metadata}")
            backup = path.with_name(path.name + ".before-layout")
            if backup.exists() or backup.is_symlink():
                raise ValueError(f"original-input backup already exists: {backup}")
            new_msa = remap(msa, root)
            old_literal, new_literal = json.dumps(str(msa)).encode(), json.dumps(str(new_msa)).encode()
            if old_literal not in before:
                raise ValueError(f"native input does not contain its recorded MSA path: {path}")
            after = before.replace(old_literal, new_literal)
            migrated = dict(record)
            for key in ("input_file", "msa_file", "source_batch"):
                migrated[key] = str(remap(Path(record[key]), root))
            migrated["input_sha256"] = sha(after)
            migrated["path_relocation"] = {
                key: record[key] for key in ("input_file", "msa_file", "input_sha256")
            }
            edits[path], edits[backup] = after, before
            edits[metadata] = (json.dumps(migrated, indent=2) + "\n").encode()
            updated.append(migrated)
        edits[manifest] = (json.dumps(updated, indent=2) + "\n").encode()
    return edits


def environment_edits(root: Path, moves=MOVES) -> dict[Path, bytes]:
    edits = {}
    for old, _ in moves:
        if not old.startswith(("venvs/", "envs/")):
            continue
        folder = root / old
        for cfg in folder.rglob("pyvenv.cfg"):
            if ".git" in cfg.parts:
                continue
            venv = cfg.parent
            candidates = [cfg, *(venv / "bin").iterdir()]
            for site in (venv / "lib").glob("python*/site-packages"):
                for pattern in (
                    "*.pth",
                    "*.egg-link",
                    "__editable__*_finder.py",
                    "*.dist-info/direct_url.json",
                ):
                    candidates.extend(site.glob(pattern))
            for path in candidates:
                if path.is_symlink() or not path.is_file():
                    continue
                before = path.read_bytes()
                if b"\x00" in before:
                    continue
                after = replace_paths(before, root, moves)
                if before != after:
                    edits[path] = after
            # Keep wheel installation records consistent with changed entry points.
            for site in (venv / "lib").glob("python*/site-packages"):
                for record in site.glob("*.dist-info/RECORD"):
                    rows = list(csv.reader(io.StringIO(record.read_text())))
                    changed = False
                    for row in rows:
                        installed = Path(os.path.normpath(site / row[0]))
                        if installed in edits:
                            content = edits[installed]
                            digest = (
                                base64.urlsafe_b64encode(hashlib.sha256(content).digest())
                                .decode()
                                .rstrip("=")
                            )
                            row[1:3] = ["sha256=" + digest, str(len(content))]
                            changed = True
                    if changed:
                        text = io.StringIO(newline="")
                        csv.writer(text).writerows(rows)
                        edits[record] = text.getvalue().encode()
    return edits


def symlink_edits(root: Path, moves=MOVES) -> list[dict]:
    changes = []
    for old, _ in moves:
        source = root / old
        if not source.is_dir():
            continue
        for parent, dirs, files in os.walk(source, followlinks=False):
            dirs[:] = [name for name in dirs if name != ".git"]
            for name in dirs + files:
                path = Path(parent) / name
                if not path.is_symlink():
                    continue
                before = os.readlink(path)
                resolved = (
                    Path(os.path.normpath(path.parent / before))
                    if not os.path.isabs(before)
                    else Path(before)
                )
                mapped = remap(resolved, root, moves)
                after = (
                    str(mapped)
                    if os.path.isabs(before)
                    else os.path.relpath(mapped, remap(path.parent, root, moves))
                )
                if before != after:
                    pending = path.with_name(path.name + ".layout-new")
                    if pending.exists() or pending.is_symlink():
                        raise ValueError(f"symlink temporary path is occupied: {pending}")
                    changes.append(
                        {
                            "path": str(remap(path, root, moves).relative_to(root)),
                            "before": before,
                            "after": after,
                        }
                    )
    return changes


def native_guards(root: Path, moves=MOVES) -> list[dict]:
    guards = {}
    for old, _ in moves:
        if old not in {f"bench_v2/{name}" for name in NATIVE}:
            continue
        records = json.loads((root / old / "manifest.json").read_text())
        for record in records:
            for key, hash_key in (("source_batch", "source_batch_sha256"), ("msa_file", "msa_sha256")):
                source = Path(record[key])
                no_symlink_parents(source, root)
                regular(source)
                digest = record[hash_key]
                if source in guards and guards[source]["sha256"] != digest:
                    raise ValueError(f"conflicting native hashes: {source}")
                if file_sha(source) != digest:
                    raise ValueError(f"native dependency hash mismatch: {source}")
                guards[source] = {
                    "source": str(source.relative_to(root)),
                    "target": str(remap(source, root, moves).relative_to(root)),
                    "sha256": digest,
                }
    return list(guards.values())


def stage_plan(root: Path, report: Path, moves=MOVES, edits=None) -> dict:
    plans = preflight(root, moves)
    if report.exists():
        raise ValueError(f"report directory already exists; inspect it before resuming: {report}")
    edits = edits if edits is not None else native_edits(root) | environment_edits(root, moves)
    links = symlink_edits(root, moves)
    unchanged = native_guards(root, moves)
    report.mkdir(parents=True)
    changed = []
    for source, after in sorted(edits.items()):
        no_symlink_parents(source, root)
        before = source.read_bytes() if source.exists() else None
        if before == after:
            continue
        target = remap(source, root, moves).relative_to(root)
        if before is not None:
            backup = report / "originals" / target
            backup.parent.mkdir(parents=True, exist_ok=True)
            backup.write_bytes(before)
        staged = report / "staged" / target
        staged.parent.mkdir(parents=True, exist_ok=True)
        staged.write_bytes(after)
        mode = stat.S_IMODE(source.stat().st_mode) if before is not None else 0o644
        staged.chmod(mode)
        changed.append(
            {
                "path": str(target),
                "before": sha(before) if before is not None else None,
                "after": sha(after),
                "mode": mode,
            }
        )
    merged = [
        [old, new]
        for old, new in moves
        if (old, new) in MERGE_MOVES and (root / old).is_dir() and (root / new).is_dir()
    ]
    plan = {
        "root": str(root),
        "moves": plans,
        "merged": merged,
        "files": changed,
        "symlinks": links,
        "unchanged": unchanged,
        "status": "prepared",
    }
    save_plan(report, plan)
    return plan


def save_plan(report: Path, plan: dict) -> None:
    pending = report / "plan.json.new"
    pending.write_text(json.dumps(plan, indent=2) + "\n")
    os.replace(pending, report / "plan.json")


def apply_plan(root: Path, report: Path, plan: dict) -> None:
    if plan["root"] != str(root):
        raise ValueError("report belongs to another data root")
    reverse = tuple((row["target"], row["source"]) for row in plan["moves"])
    # Check every pending operation before the first rename, including a resumed plan.
    planned_sources = {row["source"] for row in plan["moves"]}
    for old, new in plan.get("merged", ()):
        source_dir, target_dir = root / old, root / new
        no_symlink_parents(source_dir, root)
        no_symlink_parents(target_dir, root)
        if not source_dir.is_dir() or not target_dir.is_dir():
            raise ValueError(f"expected merge directories: {source_dir} -> {target_dir}")
        if source_dir.stat().st_dev != target_dir.stat().st_dev:
            raise ValueError(f"move crosses filesystems: {source_dir}")
        for child in sorted(source_dir.iterdir()):
            if f"{old}/{child.name}" not in planned_sources:
                raise ValueError(f"unplanned source entry after preflight: {child}")
    for guard in plan["unchanged"]:
        source, target = root / guard["source"], root / guard["target"]
        current = source if source.exists() else target
        no_symlink_parents(current, root)
        regular(current)
        if file_sha(current) != guard["sha256"]:
            raise ValueError(f"native dependency hash mismatch: {current}")
    for move in plan["moves"]:
        source, target = root / move["source"], root / move["target"]
        no_symlink_parents(source, root)
        no_symlink_parents(target, root)
        if not target.parent.is_dir():
            raise ValueError(f"missing destination parent: {target.parent}")
        current = source if source.exists() else target
        if not current.exists() or (current.stat().st_ino, current.stat().st_dev) != (
            move["inode"],
            move["device"],
        ):
            raise ValueError(f"source identity changed: {source}")
        if source.exists() and move.get("merge_child") and target.exists():
            raise ValueError(f"destination is occupied: {target}")
        if (
            source.exists()
            and target.exists()
            and not (source.is_dir() and target.is_dir() and not any(target.iterdir()))
        ):
            raise ValueError(f"destination is occupied: {target}")
    for change in plan["files"]:
        target = root / change["path"]
        source = remap(target, root, reverse)
        current = source if source.exists() else target
        no_symlink_parents(current, root)
        digest = file_sha(current) if current.exists() else None
        if digest not in (change["before"], change["after"]):
            raise ValueError(f"file changed after preflight: {current}")
        if digest != change["after"]:
            staged = report / "staged" / change["path"]
            no_symlink_parents(staged, root)
            regular(staged)
            if file_sha(staged) != change["after"]:
                raise ValueError(f"staged repair changed: {target}")
    for change in plan["symlinks"]:
        target = root / change["path"]
        source = remap(target, root, reverse)
        current = source if source.is_symlink() else target
        no_symlink_parents(current.parent, root)
        if not current.is_symlink() or os.readlink(current) not in (change["before"], change["after"]):
            raise ValueError(f"symlink changed after preflight: {current}")
        pending = current.with_name(current.name + ".layout-new")
        if (pending.exists() or pending.is_symlink()) and not (
            pending.is_symlink() and os.readlink(pending) == change["after"]
        ):
            raise ValueError(f"symlink temporary path is occupied: {pending}")
    for move in plan["moves"]:
        source, target = root / move["source"], root / move["target"]
        no_symlink_parents(source, root)
        no_symlink_parents(target, root)
        if not target.parent.is_dir():
            raise ValueError(f"missing destination parent: {target.parent}")
        current = source if source.exists() else target
        if not current.exists() or (current.stat().st_ino, current.stat().st_dev) != (
            move["inode"],
            move["device"],
        ):
            raise ValueError(f"source identity changed: {source}")
        if source.exists() and move.get("merge_child") and target.exists():
            raise ValueError(f"destination is occupied: {target}")
        if source.exists():
            if target.exists() and not (source.is_dir() and target.is_dir() and not any(target.iterdir())):
                raise ValueError(f"destination is occupied: {target}")
            source.rename(target)
            print(f"MOVED {source} -> {target}", flush=True)
        move["done"] = True
        save_plan(report, plan)
    for change in plan["files"]:
        path = root / change["path"]
        no_symlink_parents(path, root)
        current = file_sha(path) if path.exists() else None
        if current != change["after"]:
            if current != change["before"]:
                raise ValueError(f"file changed after preflight: {path}")
            staged = report / "staged" / change["path"]
            if file_sha(staged) != change["after"]:
                raise ValueError(f"staged repair changed: {staged}")
            os.replace(staged, path)
        change["done"] = True
        save_plan(report, plan)
    for change in plan["symlinks"]:
        path = root / change["path"]
        no_symlink_parents(path.parent, root)
        if not path.is_symlink():
            raise ValueError(f"symlink changed after preflight: {path}")
        current = os.readlink(path)
        if current != change["after"]:
            if current != change["before"]:
                raise ValueError(f"symlink target changed: {path}")
            pending = path.with_name(path.name + ".layout-new")
            if not pending.is_symlink():
                pending.symlink_to(change["after"])
            os.replace(pending, path)
        change["done"] = True
        save_plan(report, plan)
    plan["status"] = "moved_and_repaired"
    save_plan(report, plan)


def environment_checks(root: Path, *, moved: bool) -> list[dict]:
    checks = [
        (f"venvs/{name}" if moved else f"venvs/bench_v2/{name}", ["numpy", "torch"]) for name in ENV_NAMES
    ]
    kit = "venvs/kit_af3_torch" if moved else "envs/kit_af3_torch"
    checks += [
        (f"{kit}/torch", ["numpy", "torch"]),
        (f"{kit}/jax", ["numpy", "jax"]),
        # The launcher delegates numerical work to the separate torch and jax interpreters.
        (f"{kit}/run", ["af3_torch_opt", "opt_core"]),
    ]
    results = []
    code = (
        "import importlib,json,sys; "
        "mods=[importlib.import_module(n) for n in sys.argv[1:]]; "
        "print(json.dumps({'prefix':sys.prefix,'modules':"
        "{m.__name__:{'version':m.__version__,'file':m.__file__} for m in mods}}))"
    )
    for folder, modules in checks:
        process = subprocess.run(
            [str(root / folder / "bin/python"), "-I", "-B", "-c", code, *modules],
            text=True,
            capture_output=True,
            timeout=120,
            check=False,
        )
        print(f"ENV {folder} exit={process.returncode}", flush=True)
        if process.returncode:
            raise RuntimeError(f"environment check failed: {folder}\n{process.stdout}\n{process.stderr}")
        result = json.loads(process.stdout.splitlines()[-1])
        if Path(result["prefix"]) != root / folder:
            raise ValueError(f"environment used the wrong prefix: {result}")
        results.append(result)
    return results


def verify_native(root: Path) -> None:
    for name in NATIVE:
        records = json.loads((root / "inputs/native" / name / "manifest.json").read_text())
        for record in records:
            previous_input_identity(record)
            path = Path(record["input_file"])
            if json.loads((path.parent / "metadata.json").read_text()) != record:
                raise ValueError(f"native manifest and metadata differ after migration: {path}")
            for key, hash_key in (("source_batch", "source_batch_sha256"), ("msa_file", "msa_sha256")):
                dependency = Path(record[key])
                no_symlink_parents(dependency, root)
                regular(dependency)
                if file_sha(dependency) != record[hash_key]:
                    raise ValueError(f"native dependency hash mismatch: {dependency}")
        print(f"NATIVE {name}: {len(records)} path-only proofs verified", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/mnt/fuse4_data/tae"))
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--expect-commit", required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-envs", action="store_true")
    args = parser.parse_args()
    commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    if commit != args.expect_commit:
        raise ValueError(f"expected commit {args.expect_commit}, found {commit}")
    subprocess.run(["git", "-C", str(REPO), "diff", "--exit-code", "HEAD", "--"], check=True)
    root, report = args.root.absolute(), args.report.absolute()
    no_symlink_parents(report, root)
    if not report.is_relative_to(root / "archive"):
        raise ValueError("put the report and original text backups under the data root's archive/")
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    for key, suffix in {
        "XDG_CACHE_HOME": "cache",
        "HF_HOME": "cache/huggingface",
        "TORCH_HOME": "cache/torch",
        "TRITON_CACHE_DIR": "cache/triton-streamfold",
        "MPLCONFIGDIR": "cache/matplotlib",
        "TMPDIR": "cache/layout-tmp",
    }.items():
        os.environ[key] = str(root / suffix)
        (root / suffix).mkdir(parents=True, exist_ok=True)
    print(f"COMMIT {commit}\nROOT {root}\nAPPLY {args.apply}", flush=True)
    if args.resume:
        plan = json.loads((report / "plan.json").read_text())
        if plan.get("commit") != commit:
            raise ValueError("resume requires the same migration code commit")
        validate_resume_moves(plan.get("moves"), plan.get("merged", []))
        if args.check_envs and not plan.get("environment_before"):
            raise ValueError("resume has no pre-migration environment baseline")
    else:
        preflight(root)
        before = environment_checks(root, moved=False) if args.check_envs else []
        plan = stage_plan(root, report)
        plan.update(commit=commit, environment_before=before)
        save_plan(report, plan)
    if not args.apply:
        print(
            f"DRY RUN: {len(plan['moves'])} moves; {len(plan['files'])} text repairs; {len(plan['symlinks'])} link repairs"
        )
        return
    apply_plan(root, report, plan)
    verify_native(root)
    if args.check_envs:
        after = environment_checks(root, moved=True)
        expected = json.loads(replace_paths(json.dumps(plan["environment_before"]).encode(), root))
        if after != expected:
            raise ValueError("environment versions or module locations differ after relocation")
        plan["environment_after"] = after
    plan["status"] = "verified"
    save_plan(report, plan)
    print(
        "MIGRATION VERIFIED: no weights, arrays, CCD files or historical run records were rewritten",
        flush=True,
    )


if __name__ == "__main__":
    main()
