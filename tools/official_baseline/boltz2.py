"""Official unmodified Boltz-2 v2.2.1 baseline runner (PyTorch Lightning + cuEquivariance)."""

from __future__ import annotations

import argparse
import importlib
import inspect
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

SOURCE = OFFICIAL_SOURCES["boltz2"]
DEFAULT_B2_REPO = Path(os.environ.get("B2_REPO", str(REPO / "benchmarks-models" / "boltz2")))
DEFAULT_WEIGHTS_DIR = Path(os.environ.get("B2_WEIGHTS_DIR", "/mnt/fuse4_data/tae/weights/bench_v2/boltz2"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-yaml", type=Path, required=True, help="Native Boltz-2 input YAML file")
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR, help="Offline Boltz-2 cache directory")
    parser.add_argument("--boltz-repo", type=Path, default=None, help="Official boltz2 git checkout")
    parser.add_argument("--out-dir", type=Path, required=True, help="Empty or non-existent output folder")
    parser.add_argument("--target", required=True, help="Target identifier, e.g. L1 or 8TU1_n2048")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--precision", choices=SOURCE["precisions"], default=SOURCE["default_precision"])
    parser.add_argument("--recycles", type=int, default=SOURCE["default_recycles"])
    parser.add_argument("--samples", type=int, default=SOURCE["default_samples"])
    parser.add_argument("--steps", type=int, default=SOURCE["default_steps"])
    parser.add_argument("--warmup", type=int, choices=(0, 1), default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--allocator", choices=("default", "expandable"), default="default")
    parser.add_argument("--allow-unpinned", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    if args.recycles < 0 or args.samples < 1 or args.steps < 1:
        parser.error("--recycles >= 0, --samples >= 1, and --steps >= 1 are required")
    return args


def _configure_allocator_and_caches(args: argparse.Namespace, cache_root: Path) -> None:
    os.environ.pop("PYTORCH_ALLOC_CONF", None)
    if args.allocator == "default":
        os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    else:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    triton_cache = cache_root / "triton"
    cuda_cache = cache_root / "cuda"
    tmp_dir = short_tmp_dir(cache_root)
    for folder in (triton_cache, cuda_cache):
        folder.mkdir(parents=True, exist_ok=True)
    os.environ["TRITON_CACHE_DIR"] = str(triton_cache)
    os.environ["CUDA_CACHE_PATH"] = str(cuda_cache)
    os.environ["TMPDIR"] = str(tmp_dir)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    tempfile.tempdir = str(tmp_dir)


def _command_args(args: argparse.Namespace, raw_out: Path) -> list[str]:
    return [
        "predict",
        str(args.input_yaml.resolve()),
        "--out_dir",
        str(raw_out),
        "--cache",
        str(args.weights_dir.resolve()),
        "--model",
        "boltz2",
        "--recycling_steps",
        str(args.recycles),
        "--sampling_steps",
        str(args.steps),
        "--diffusion_samples",
        str(args.samples),
        "--seed",
        str(args.seed),
        "--output_format",
        "mmcif",
        "--num_workers",
        "0",
    ]


def _validate_cache(cache_dir: Path) -> Path:
    cache = cache_dir.resolve()
    for name in ("boltz2_conf.ckpt", "boltz2_aff.ckpt", "mols.tar", "mols"):
        path = cache / name
        if not path.exists() or (path.is_file() and path.stat().st_size == 0):
            raise FileNotFoundError(f"Offline Boltz-2 cache requires {path}")
    if not (cache / "mols").is_dir():
        raise NotADirectoryError(cache / "mols")
    return cache / "boltz2_conf.ckpt"


def _dry_plan(args: argparse.Namespace, b2_repo: Path, b2_identity: dict[str, Any]) -> dict[str, Any]:
    ckpt = args.weights_dir / "boltz2_conf.ckpt"
    return {
        "dry_run": True,
        "program": SOURCE["program"],
        "model": "boltz2",
        "target": args.target,
        "seed": args.seed,
        "input_yaml": str(args.input_yaml.resolve()),
        "out_dir": str(args.out_dir),
        "precision": args.precision,
        "allocator": "pytorch default" if args.allocator == "default" else "expandable_segments:True",
        "workload": {
            "recycles": args.recycles,
            "trunk_passes": args.recycles + 1,
            "samples": args.samples,
            "steps": args.steps,
            "warmup": bool(args.warmup),
            "repeats": args.repeats,
        },
        "native_argv": _command_args(args, args.out_dir / "raw"),
        "official_repo": b2_identity,
        "weights": {"checkpoint": str(ckpt), "exists": ckpt.is_file()},
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.input_yaml.is_file():
        print(f"ERROR: missing --input-yaml: {args.input_yaml}", file=sys.stderr)
        return EXIT_ERROR

    if has_output_conflict(args.out_dir):
        print(f"ERROR: refusing existing output path: {args.out_dir}", file=sys.stderr)
        return EXIT_ERROR

    b2_repo, b2_identity = resolve_source_dir(
        args.boltz_repo,
        SOURCE["path"],
        DEFAULT_B2_REPO,
        SOURCE["commit"],
        allow_unpinned=args.allow_unpinned,
    )

    if args.dry_run:
        print(json.dumps(_dry_plan(args, b2_repo, b2_identity), indent=2, sort_keys=True))
        return EXIT_OK

    refuse_existing_dir(args.out_dir)
    _configure_allocator_and_caches(args, args.out_dir / "cache")
    src_root = b2_repo / "src"
    if src_root.is_dir() and str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

    input_sha = file_sha256(args.input_yaml)
    ckpt_path: Path | None = None
    weights_sha: str | None = None
    tokens: int | None = None
    atoms: int | None = None
    gpu_info: dict[str, Any] = {"available": False}
    runtime_meta: dict[str, Any] = {}
    phase_seconds: dict[str, float] = {"parameter_load_s": 0.0, "featurize_s": 0.0, "write_s": 0.0}
    counts: dict[str, int] = {}
    structures: list[str] = []
    ranking_csv: Path | None = None
    allocator_label = "pytorch default" if args.allocator == "default" else "expandable_segments:True"
    measurement: CudaMeasurement | None = None

    try:
        ckpt_path = _validate_cache(args.weights_dir)
        weights_sha = file_sha256(ckpt_path)

        import boltz.main as native  # noqa: E402
        import boltz.model.modules.confidencev2 as confidence  # noqa: E402
        import cuequivariance_torch.primitives.triangle as triangle  # noqa: E402
        import gemmi  # noqa: E402
        import numpy as np  # noqa: E402
        import pytorch_lightning as pl  # noqa: E402
        import torch  # noqa: E402
        from boltz.data.write.writer import BoltzWriter  # noqa: E402
        from boltz.model.models.boltz2 import Boltz2  # noqa: E402

        from tools.port_accuracy.relayout import relayout  # noqa: E402

        if (b2_repo / "src" / "boltz" / "main.py").is_file():
            expected_main = (b2_repo / "src" / "boltz" / "main.py").resolve()
            actual_main = Path(inspect.getfile(native)).resolve()
            if actual_main != expected_main:
                raise RuntimeError(f"Boltz imported from {actual_main}, expected {expected_main}")

        gpu_info = gpu_identity_from_torch(torch)
        measurement = CudaMeasurement(warmup=bool(args.warmup), repeats=args.repeats)
        raw_out = args.out_dir / "raw"
        argv_cmd = _command_args(args, raw_out)
        results_dir = raw_out / f"boltz_results_{args.input_yaml.stem}"

        swallowed_errors: list[dict[str, str]] = []

        def hook_print(*p_args: Any, **p_kwargs: Any) -> None:
            text = " ".join(str(x) for x in p_args)
            if text.startswith("Error in compute_ptms: "):
                line = text.removeprefix("Error in compute_ptms: ").strip().splitlines()[0][:500]
                swallowed_errors.append({"function": "compute_ptms", "line": line})
            print(*p_args, **p_kwargs)

        def bump(name: str) -> None:
            counts[name] = counts.get(name, 0) + 1

        def counted_fallback(name: str, original: Any) -> Any:
            def invoke(*values: Any, **keywords: Any) -> Any:
                bump(f"cueq.{name}.torch_fallback")
                return original(*values, **keywords)

            return invoke

        def counted_kernel(name: str, original: Any) -> Any:
            def invoke(*values: Any, **keywords: Any) -> Any:
                before = counts.get(f"cueq.{name}.torch_fallback", 0)
                output = original(*values, **keywords)
                bump(f"cueq.{name}")
                path = "accelerated" if counts.get(f"cueq.{name}.torch_fallback", 0) == before else "torch_fallback"
                bump(f"cueq.{name}.{path}_dispatches")
                return output

            return invoke

        original_load = Boltz2.load_from_checkpoint

        def load_model(cls: Any, checkpoint_path: str, *values: Any, **keywords: Any) -> Any:
            t0 = time.perf_counter()
            try:
                return original_load(checkpoint_path, *values, **keywords)
            finally:
                phase_seconds["parameter_load_s"] += time.perf_counter() - t0

        def timed_phase(name: str, original: Any) -> Any:
            def invoke(*values: Any, **keywords: Any) -> Any:
                t0 = time.perf_counter()
                try:
                    return original(*values, **keywords)
                finally:
                    phase_seconds[name] += time.perf_counter() - t0

            return invoke

        original_trainer_init = pl.Trainer.__init__

        def patched_trainer_init(self: Any, *t_args: Any, **t_kwargs: Any) -> None:
            if args.precision == "32-true":
                t_kwargs["precision"] = "32-true"
            return original_trainer_init(self, *t_args, **t_kwargs)

        calls = 0
        record_id: str | None = None
        original_step = Boltz2.predict_step

        def predict_step(self: Any, batch: dict[str, Any], *values: Any, **keywords: Any) -> Any:
            nonlocal calls, tokens, atoms, record_id
            calls += 1
            if calls != 1 or len(batch["record"]) != 1:
                raise RuntimeError(f"Expected 1 predict_step with 1 record, got call {calls}")
            if not self.use_kernels or self.training:
                raise RuntimeError("Native Boltz-2 must run in eval mode with cuEquivariance kernels enabled")
            tokens = int(batch["token_pad_mask"].sum().item())
            atoms = int(batch["atom_pad_mask"].sum().item())
            record_id = str(batch["record"][0].id)
            runtime_meta.update(
                {
                    "trainer_precision": str(self.trainer.precision),
                    "autocast_enabled": bool(torch.is_autocast_enabled("cuda")),
                    "autocast_dtype": str(torch.get_autocast_dtype("cuda")),
                    "use_kernels": bool(self.use_kernels),
                    "record_id": record_id,
                }
            )
            if args.precision == "bf16-mixed" and "bf16" not in str(self.trainer.precision):
                raise RuntimeError(f"Expected bf16-mixed Trainer precision, got {self.trainer.precision!r}")
            if args.precision == "32-true" and "32" not in str(self.trainer.precision):
                raise RuntimeError(f"Expected 32-true Trainer precision, got {self.trainer.precision!r}")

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
                res = original_step(self, batch, *values, **keywords)
                if not isinstance(res, dict):
                    raise RuntimeError("Boltz2.predict_step returned no prediction dictionary")
                if res.get("exception"):
                    raise torch.cuda.OutOfMemoryError("Boltz2.predict_step caught a CUDA out-of-memory error")
                if swallowed_errors:
                    err = swallowed_errors[0]
                    cls_err = torch.OutOfMemoryError if "out of memory" in err["line"].lower() else RuntimeError
                    raise cls_err(f"{err['function']} failed: {err['line']}")
                for k_name in ("triangle_attention", "triangle_multiplicative_update"):
                    if counts.get(f"cueq.{k_name}.accelerated_dispatches", 0) <= before.get(
                        f"cueq.{k_name}.accelerated_dispatches", 0
                    ):
                        raise RuntimeError(f"Boltz-2 executed no accelerated cuEquivariance {k_name}")
                return res

            return measurement.run(call, lambda out: out.get("coords"), prepare=prepare)

        with ExitStack() as stack:
            for k_name, mod_name, fb_name in (
                ("triangle_attention", "cuequivariance_ops_torch.triangle_attention", "_triangle_attention_torch"),
                ("triangle_multiplicative_update", "cuequivariance_ops_torch.triangle_multiplicative_update", "_tri_mul_torch"),
            ):
                backend = importlib.import_module(mod_name)
                orig_fb = getattr(backend, fb_name)
                stack.enter_context(patch.object(backend, fb_name, counted_fallback(k_name, orig_fb)))
            for k_name in ("triangle_attention", "triangle_multiplicative_update"):
                orig_k = getattr(triangle, k_name)
                stack.enter_context(patch.object(triangle, k_name, counted_kernel(k_name, orig_k)))
            stack.enter_context(patch.object(pl.Trainer, "__init__", patched_trainer_init))
            stack.enter_context(patch.object(Boltz2, "load_from_checkpoint", classmethod(load_model)))
            stack.enter_context(patch.object(Boltz2, "predict_step", predict_step))
            stack.enter_context(patch.object(confidence, "print", hook_print, create=True))
            stack.enter_context(patch.object(native, "process_inputs", timed_phase("featurize_s", native.process_inputs)))
            stack.enter_context(patch.object(BoltzWriter, "write_on_batch_end", timed_phase("write_s", BoltzWriter.write_on_batch_end)))
            native.cli.main(args=argv_cmd, prog_name="boltz", standalone_mode=False)

        if calls != 1 or record_id is None:
            raise RuntimeError("Native Boltz-2 CLI did not execute predict_step")

        pred_dir = results_dir / "predictions" / record_id
        for idx in range(args.samples):
            cif_path = pred_dir / f"{record_id}_model_{idx}.cif"
            if not cif_path.is_file() or cif_path.stat().st_size == 0:
                raise RuntimeError(f"Missing native structure output: {cif_path}")
            st = gemmi.read_structure(str(cif_path))
            coords = [a.pos for m in st for c in m for r in c for a in r]
            if not all(math.isfinite(v) for p in coords for v in (p.x, p.y, p.z)):
                raise ValueError(f"Native Boltz-2 wrote non-finite coordinates in {cif_path}")

        struct_out = args.out_dir / "structures" / record_id
        rel_rec = relayout("boltz2", pred_dir, args.seed, record_id, struct_out, samples=args.samples)
        structures = [entry["destination"] for entry in rel_rec["files"]]
        ranking_csv = Path(rel_rec["ranking_csv"])

        msum = measurement.summary()
        runtime_meta.update({"phases": phase_seconds, "kernel_counts": counts, "forwards": msum["forwards"]})
        mem = unified_memory_block(
            peak_allocated_gib=msum["peak_allocated_gib"],
            peak_reserved_gib=msum["peak_reserved_gib"],
            cold_allocated_gib=msum["cold_allocated_gib"],
            warm_allocated_gib=msum["warm_allocated_gib"],
        )
        record = unified_record(
            program=SOURCE["program"],
            model="boltz2",
            target=args.target,
            seed=args.seed,
            status="fit",
            failure_class=None,
            first_error_line=None,
            precision=args.precision,
            allocator=allocator_label,
            memory_counter="PyTorch max_memory_allocated / max_memory_reserved",
            memory_region="Boltz2.predict_step isolated forward",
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
            official_repo=b2_identity,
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
        runtime_meta.update({"phases": phase_seconds, "kernel_counts": counts, "forwards": msum["forwards"]})
        mem = unified_memory_block(
            peak_allocated_gib=msum["peak_allocated_gib"],
            peak_reserved_gib=msum["peak_reserved_gib"],
            cold_allocated_gib=msum["cold_allocated_gib"],
            warm_allocated_gib=msum["warm_allocated_gib"],
        )
        record = unified_record(
            program=SOURCE["program"],
            model="boltz2",
            target=args.target,
            seed=args.seed,
            status=status_name,
            failure_class=failure_class,
            first_error_line=first_line_of(err_line),
            precision=args.precision,
            allocator=allocator_label,
            memory_counter="PyTorch max_memory_allocated / max_memory_reserved",
            memory_region="Boltz2.predict_step isolated forward",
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
            weights_path=str(ckpt_path) if ckpt_path else str(args.weights_dir / "boltz2_conf.ckpt"),
            weights_sha256=weights_sha,
            repo_root=str(REPO),
            official_repo=b2_identity,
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
