"""Official unmodified OpenFold3 0.4.3 preview2 baseline runner (PyTorch + cuEquivariance)."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import random
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.official_baseline._common import (  # noqa: E402
    EXIT_ERROR,
    EXIT_NONFINITE,
    EXIT_OK,
    OFFICIAL_SOURCES,
    CudaMeasurement,
    classify_exception,
    file_sha256,
    first_line_of,
    gpu_identity_from_torch,
    has_output_conflict,
    refuse_existing_dir,
    resolve_source_dir,
    restore_tensors,
    short_tmp_dir,
    snapshot_tensors,
    timing_summary,
    unified_memory_block,
    unified_record,
    unified_status,
    write_json_atomic,
)

SOURCE = OFFICIAL_SOURCES["openfold3"]
DEFAULT_OF3_REPO = Path(os.environ.get("OF3_REPO", str(REPO / "benchmarks-models" / "openfold3")))
DEFAULT_WEIGHTS_DIR = Path(os.environ.get("OF3_WEIGHTS_DIR", "/mnt/fuse4_data/tae/weights/bench_v2/openfold3"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-json", type=Path, required=True, help="Native OpenFold3 query JSON file")
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR, help="Directory holding of3-p2-155k.pt and components.bcif")
    parser.add_argument("--of3-repo", type=Path, default=None, help="Official openfold-3 0.4.3 git checkout")
    parser.add_argument("--out-dir", type=Path, required=True, help="Empty or non-existent output folder")
    parser.add_argument("--target", required=True, help="Target identifier, e.g. L1 or 8TU1_n2048")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--precision", choices=SOURCE["precisions"], default=SOURCE["default_precision"])
    parser.add_argument("--recycles", type=int, default=SOURCE["default_recycles"])
    parser.add_argument("--samples", type=int, default=SOURCE["default_samples"])
    parser.add_argument("--steps", type=int, default=SOURCE["default_steps"])
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--deepspeed", choices=("off", "on", "auto"), default="off")
    parser.add_argument("--warmup", type=int, choices=(0, 1), default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--allocator", choices=("default", "expandable"), default="default")
    parser.add_argument("--allow-unpinned", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.chunk_size < 1:
        parser.error("--repeats and --chunk-size must be >= 1")
    if args.recycles < 0 or args.samples < 1 or args.steps < 1:
        parser.error("--recycles >= 0, --samples >= 1, and --steps >= 1 are required")
    return args


def _configure_allocator_and_caches(args: argparse.Namespace, cache_root: Path) -> None:
    os.environ.pop("PYTORCH_ALLOC_CONF", None)
    if args.allocator == "default":
        os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    else:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    of3_cache = cache_root / "openfold3"
    cuda_cache = cache_root / "cuda"
    tmp_dir = short_tmp_dir(cache_root)
    for folder in (of3_cache, cuda_cache):
        folder.mkdir(parents=True, exist_ok=True)
    os.environ["OPENFOLD_CACHE"] = str(of3_cache)
    os.environ["CUDA_CACHE_PATH"] = str(cuda_cache)
    os.environ["TMPDIR"] = str(tmp_dir)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    tempfile.tempdir = str(tmp_dir)


def _deepspeed_prebuilt() -> bool:
    try:
        from deepspeed.git_version_info import accelerator_name, installed_ops, torch_info

        return bool(installed_ops.get("evoformer_attn") and accelerator_name == "cuda" and torch_info.get("version") != "0.0")
    except Exception:
        return False


def _resolve_deepspeed(mode: str) -> bool:
    if mode == "off":
        return False
    prebuilt = _deepspeed_prebuilt()
    if mode == "on" and not prebuilt:
        raise RuntimeError("DeepSpeed Evoformer attention requested (--deepspeed on) but op is not prebuilt")
    return prebuilt


def _runner_settings(args: argparse.Namespace, *, use_deepspeed: bool) -> dict[str, Any]:
    return {
        "experiment_settings": {"mode": "predict", "seeds": [args.seed], "use_msa_server": False, "use_templates": False},
        "model_update": {
            "presets": ["predict"],
            "custom": {
                "settings": {
                    "memory": {
                        "eval": {
                            "chunk_size": args.chunk_size,
                            "use_cueq_triangle_kernels": True,
                            "use_deepspeed_evo_attention": use_deepspeed,
                            "use_triton_triangle_kernels": False,
                        }
                    }
                },
                "architecture": {
                    "shared": {
                        "num_recycles": args.recycles,
                        "diffusion": {
                            "no_full_rollout_samples": args.samples,
                            "no_full_rollout_steps": args.steps,
                        },
                    }
                },
            },
        },
        "data_module_args": {"num_workers": 0},
        "pl_trainer_args": {"accelerator": "gpu", "devices": 1, "precision": args.precision},
        "output_writer_settings": {"structure_format": "cif", "write_full_confidence_scores": False},
    }


def _dry_plan(args: argparse.Namespace, of3_repo: Path, of3_identity: dict[str, Any]) -> dict[str, Any]:
    ckpt = args.weights_dir / "of3-p2-155k.pt"
    ccd = args.weights_dir / "components.bcif"
    return {
        "dry_run": True,
        "program": SOURCE["program"],
        "model": "openfold3",
        "target": args.target,
        "seed": args.seed,
        "query_json": str(args.query_json.resolve()),
        "out_dir": str(args.out_dir),
        "precision": args.precision,
        "allocator": "pytorch default" if args.allocator == "default" else "expandable_segments:True",
        "chunk_size": args.chunk_size,
        "deepspeed_mode": args.deepspeed,
        "workload": {
            "recycles": args.recycles,
            "trunk_passes": args.recycles + 1,
            "samples": args.samples,
            "steps": args.steps,
            "warmup": bool(args.warmup),
            "repeats": args.repeats,
        },
        "runner_settings_preview": _runner_settings(args, use_deepspeed=(args.deepspeed == "on")),
        "official_repo": of3_identity,
        "weights": {"checkpoint": str(ckpt), "exists": ckpt.is_file(), "ccd": str(ccd), "ccd_exists": ccd.is_file()},
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.query_json.is_file():
        print(f"ERROR: missing --query-json: {args.query_json}", file=sys.stderr)
        return EXIT_ERROR
    if has_output_conflict(args.out_dir):
        print(f"ERROR: refusing existing output path: {args.out_dir}", file=sys.stderr)
        return EXIT_ERROR

    of3_repo, of3_identity = resolve_source_dir(
        args.of3_repo,
        SOURCE["path"],
        DEFAULT_OF3_REPO,
        SOURCE["commit"],
        allow_unpinned=args.allow_unpinned,
    )

    if args.dry_run:
        print(json.dumps(_dry_plan(args, of3_repo, of3_identity), indent=2, sort_keys=True))
        return EXIT_OK

    refuse_existing_dir(args.out_dir)
    _configure_allocator_and_caches(args, args.out_dir / "cache")

    ckpt_path = (args.weights_dir / "of3-p2-155k.pt").resolve()
    ccd_path = (args.weights_dir / "components.bcif").resolve()
    input_sha = file_sha256(args.query_json)
    weights_sha: str | None = None
    tokens: int | None = None
    atoms: int | None = None
    gpu_info: dict[str, Any] = {"available": False}
    runtime_meta: dict[str, Any] = {}
    counts: dict[str, int] = {}
    structures: list[str] = []
    ranking_csv: Path | None = None
    allocator_label = "pytorch default" if args.allocator == "default" else "expandable_segments:True"
    measurement: CudaMeasurement | None = None

    try:
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing OpenFold3 checkpoint: {ckpt_path}")
        if not ccd_path.is_file():
            raise FileNotFoundError(f"Missing OpenFold3 Biotite CCD file: {ccd_path}")
        weights_sha = file_sha256(ckpt_path)

        # Put the pinned 0.4.3 checkout ahead of repository namespace directories before importing openfold3.
        if str(of3_repo) not in sys.path:
            sys.path.insert(0, str(of3_repo))

        import biotite.structure.info as info  # noqa: E402
        import gemmi  # noqa: E402
        import numpy as np  # noqa: E402
        import torch  # noqa: E402
        import yaml  # noqa: E402

        info.set_ccd_path(ccd_path)
        import openfold3  # noqa: E402

        origin = getattr(openfold3, "__file__", None)
        if (of3_repo / "openfold3").is_dir() and (
            origin is None or not Path(origin).resolve().is_relative_to(of3_repo.resolve())
        ):
            raise RuntimeError(f"OpenFold3 imported from {origin}, outside pinned checkout {of3_repo}")

        from openfold3.entry_points.experiment_runner import InferenceExperimentRunner  # noqa: E402
        from openfold3.projects.of3_all_atom.runner import OpenFold3AllAtom  # noqa: E402
        from openfold3.run_openfold import cli  # noqa: E402

        from tools.port_accuracy.relayout import relayout  # noqa: E402

        use_ds = _resolve_deepspeed(args.deepspeed)
        settings = _runner_settings(args, use_deepspeed=use_ds)
        runner_yaml = args.out_dir / "runner.yml"
        runner_yaml.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")

        raw_out = args.out_dir / "raw"
        argv_cmd = [
            "predict",
            "--query-json",
            str(args.query_json.resolve()),
            "--inference-ckpt-path",
            str(ckpt_path),
            "--runner-yaml",
            str(runner_yaml),
            "--use-msa-server",
            "false",
            "--use-templates",
            "false",
            "--output-dir",
            str(raw_out),
        ]

        gpu_info = gpu_identity_from_torch(torch)
        measurement = CudaMeasurement(warmup=bool(args.warmup), repeats=args.repeats)

        cueq_attn = importlib.import_module("cuequivariance_ops_torch.triangle_attention")
        cueq_trimul = importlib.import_module("cuequivariance_ops_torch.triangle_multiplicative_update")
        of3_trimul = importlib.import_module("openfold3.core.model.layers.triangular_multiplicative_update")
        of3_attn = importlib.import_module("openfold3.core.model.primitives.attention")

        def bump(name: str) -> None:
            counts[name] = counts.get(name, 0) + 1

        def counted(original: Any, key: str) -> Any:
            def invoke(*f_args: Any, **f_kwargs: Any) -> Any:
                out = original(*f_args, **f_kwargs)
                bump(key)
                return out

            return invoke

        def accelerated(original: Any, key: str) -> Any:
            def invoke(*f_args: Any, **f_kwargs: Any) -> Any:
                before = counts.get(f"{key}.fallback", 0)
                out = original(*f_args, **f_kwargs)
                bump(key)
                bump(f"{key}.{'accelerated' if counts.get(f'{key}.fallback', 0) == before else 'torch'}")
                return out

            return invoke

        state: dict[str, Any] = {"calls": 0, "errors": [], "query_id": None}
        original_log = OpenFold3AllAtom._log_predict_exception
        original_forward = OpenFold3AllAtom.forward

        def log_exception(self: Any, error: BaseException, query_id: Any) -> Any:
            state["errors"].append(
                {
                    "type": type(error).__name__,
                    "oom": isinstance(error, torch.OutOfMemoryError),
                    "line": first_line_of(str(error)),
                }
            )
            return original_log(self, error, query_id)

        def forward(self: Any, batch: dict[str, Any]) -> Any:
            nonlocal tokens, atoms
            state["calls"] += 1
            if state["calls"] != 1 or len(batch["query_id"]) != 1:
                raise RuntimeError(f"Expected 1 forward on 1 query, got call {state['calls']}")
            query_id = str(batch["query_id"][0])
            state["query_id"] = query_id
            tokens = int(batch["token_mask"].sum().item())
            atoms = int(batch["atom_mask"].sum().item())
            runtime_meta.update(
                {
                    "query_id": query_id,
                    "trainer_precision": str(self.trainer.precision),
                    "autocast_enabled": bool(torch.is_autocast_enabled("cuda")),
                    "float32_matmul_precision": str(torch.get_float32_matmul_precision()),
                    "use_deepspeed_evo_attention": use_ds,
                }
            )

            devices: dict[tuple[Any, ...], Any] = {}
            saved = snapshot_tensors(batch, devices, torch) if args.warmup else None
            rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
            pass_idx = 0

            def prepare() -> None:
                nonlocal pass_idx
                if pass_idx > 0:
                    batch.clear()
                    batch.update(restore_tensors(saved, devices, torch))
                random.setstate(rng[0])
                np.random.set_state(rng[1])
                torch.set_rng_state(rng[2])
                torch.cuda.set_rng_state_all(rng[3])
                torch.cuda.synchronize()
                pass_idx += 1

            def call() -> Any:
                before = dict(counts)
                res = original_forward(self, batch)
                for req in ("cueq.triangle_attention.accelerated", "cueq.triangle_multiplication.accelerated"):
                    if counts.get(req, 0) <= before.get(req, 0):
                        raise RuntimeError(f"OpenFold3 forward executed no {req}")
                return res

            def extract_coords(result: Any) -> Any:
                _, output = result
                return output.get("atom_positions_predicted")

            return measurement.run(call, extract_coords, prepare=prepare)

        cli_t0 = time.perf_counter()
        with ExitStack() as stack:
            for mod, attr, key in (
                (cueq_attn, "_triangle_attention_torch", "cueq.triangle_attention.fallback"),
                (cueq_trimul, "_tri_mul_torch", "cueq.triangle_multiplication.fallback"),
            ):
                stack.enter_context(patch.object(mod, attr, counted(getattr(mod, attr), key)))
            for mod, attr, key in (
                (of3_attn, "_cueq_triangle_attn", "cueq.triangle_attention"),
                (of3_trimul, "_cueq_triangle_mult", "cueq.triangle_multiplication"),
            ):
                stack.enter_context(patch.object(mod, attr, accelerated(getattr(mod, attr), key)))
            stack.enter_context(patch.object(OpenFold3AllAtom, "_log_predict_exception", log_exception))
            stack.enter_context(patch.object(OpenFold3AllAtom, "forward", forward))
            cli.main(args=argv_cmd, prog_name="run_openfold", standalone_mode=False)
        cli_wall_s = time.perf_counter() - cli_t0

        if state["errors"]:
            err = state["errors"][0]
            cls_err = torch.OutOfMemoryError if err["oom"] else RuntimeError
            raise cls_err(f"OpenFold3 caught exception: {err['type']}: {err['line']}")
        if state["calls"] != 1 or state["query_id"] is None:
            raise RuntimeError("Native OpenFold3 CLI skipped forward execution")

        query_id = state["query_id"]
        cif_paths = sorted(raw_out.glob(f"{query_id}/seed_{args.seed}/{query_id}_seed_{args.seed}_sample_*_model.cif"))
        if len(cif_paths) != args.samples:
            raise RuntimeError(f"Expected {args.samples} OpenFold3 CIF files under {raw_out}, found {len(cif_paths)}")
        for path in cif_paths:
            st = gemmi.read_structure(str(path))
            coords = [a.pos for m in st for c in m for r in c for a in r]
            if not all(math.isfinite(v) for p in coords for v in (p.x, p.y, p.z)):
                raise ValueError(f"Native OpenFold3 wrote non-finite coordinates in {path}")

        struct_out = args.out_dir / "structures" / query_id
        rel_rec = relayout("openfold3-p2", raw_out / query_id, args.seed, query_id, struct_out, samples=args.samples)
        structures = [entry["destination"] for entry in rel_rec["files"]]
        ranking_csv = Path(rel_rec["ranking_csv"])

        msum = measurement.summary()
        runtime_meta.update(
            {
                "cli_wall_s": cli_wall_s,
                "kernel_counts": counts,
                "forwards": msum["forwards"],
                "runner_cls": InferenceExperimentRunner.__name__,
            }
        )
        mem = unified_memory_block(
            peak_allocated_gib=msum["peak_allocated_gib"],
            peak_reserved_gib=msum["peak_reserved_gib"],
            cold_allocated_gib=msum["cold_allocated_gib"],
            warm_allocated_gib=msum["warm_allocated_gib"],
        )
        record = unified_record(
            program=SOURCE["program"],
            model="openfold3",
            target=args.target,
            seed=args.seed,
            status="fit",
            failure_class=None,
            first_error_line=None,
            precision=args.precision,
            allocator=allocator_label,
            memory_counter="PyTorch max_memory_allocated / max_memory_reserved",
            memory_region="OpenFold3AllAtom.forward isolated forward",
            gpu=gpu_info,
            workload={
                "recycles": args.recycles,
                "trunk_passes": args.recycles + 1,
                "samples": args.samples,
                "steps": args.steps,
                "warmup": bool(args.warmup),
                "repeats": args.repeats,
            },
            tokens=tokens,
            padded_tokens=tokens,
            atoms=atoms,
            input_sha256=input_sha,
            weights_path=str(ckpt_path),
            weights_sha256=weights_sha,
            repo_root=str(REPO),
            official_repo=of3_identity,
            timing_s=msum["timing"],
            memory_gib=mem,
            coords_finite=True,
            structures=structures,
            ranking_csv=str(ranking_csv),
            runtime=runtime_meta,
            caveats=[],
        )
        write_json_atomic(args.out_dir / "record.json", record)
        write_json_atomic(args.out_dir / "status.json", unified_status(record))
        print(json.dumps(unified_status(record), indent=2, sort_keys=True))
        return EXIT_OK
    except BaseException as exc:
        failure_class, err_line, exit_code = classify_exception(exc)
        status_name = "oom" if failure_class == "oom" else ("nonfinite" if exit_code == EXIT_NONFINITE else "error")
        msum = (
            measurement.summary()
            if measurement is not None
            else {
                "timing": timing_summary([], warmup=bool(args.warmup)),
                "peak_allocated_gib": None,
                "peak_reserved_gib": None,
                "cold_allocated_gib": None,
                "warm_allocated_gib": None,
                "forwards": [],
            }
        )
        runtime_meta.update({"kernel_counts": counts, "forwards": msum["forwards"]})
        mem = unified_memory_block(
            peak_allocated_gib=msum["peak_allocated_gib"],
            peak_reserved_gib=msum["peak_reserved_gib"],
            cold_allocated_gib=msum["cold_allocated_gib"],
            warm_allocated_gib=msum["warm_allocated_gib"],
        )
        record = unified_record(
            program=SOURCE["program"],
            model="openfold3",
            target=args.target,
            seed=args.seed,
            status=status_name,
            failure_class=failure_class,
            first_error_line=first_line_of(err_line),
            precision=args.precision,
            allocator=allocator_label,
            memory_counter="PyTorch max_memory_allocated / max_memory_reserved",
            memory_region="OpenFold3AllAtom.forward isolated forward",
            gpu=gpu_info,
            workload={
                "recycles": args.recycles,
                "trunk_passes": args.recycles + 1,
                "samples": args.samples,
                "steps": args.steps,
                "warmup": bool(args.warmup),
                "repeats": args.repeats,
            },
            tokens=tokens,
            padded_tokens=tokens,
            atoms=atoms,
            input_sha256=input_sha,
            weights_path=str(ckpt_path),
            weights_sha256=weights_sha,
            repo_root=str(REPO),
            official_repo=of3_identity,
            timing_s=msum["timing"],
            memory_gib=mem,
            coords_finite=False if status_name == "nonfinite" else None,
            structures=structures,
            ranking_csv=str(ranking_csv) if ranking_csv else None,
            runtime=runtime_meta,
            caveats=[],
        )
        write_json_atomic(args.out_dir / "record.json", record)
        write_json_atomic(args.out_dir / "status.json", unified_status(record))
        print(f"ERROR ({failure_class}): {err_line}", file=sys.stderr)
        return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
