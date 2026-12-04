"""Official unmodified AlphaFold 3 baseline runner (JAX/Haiku, XLA memory & timing)."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime as dt
import importlib.util
import inspect
import json
import os
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.official_baseline._common import (  # noqa: E402
    EXIT_ERROR,
    EXIT_NONFINITE,
    EXIT_OK,
    GIB,
    OFFICIAL_SOURCES,
    classify_exception,
    file_sha256,
    first_line_of,
    has_output_conflict,
    refuse_existing_dir,
    resolve_source_dir,
    short_tmp_dir,
    timing_summary,
    unified_memory_block,
    unified_record,
    unified_status,
    write_json_atomic,
)

SOURCE = OFFICIAL_SOURCES["af3"]
DEFAULT_AF3_REPO = Path(os.environ.get("AF3_REPO", str(REPO / "benchmarks-models" / "alphafold3")))
DEFAULT_MODEL_DIR = Path(os.environ.get("AF3_MODEL_DIR", "/mnt/fuse4_data/tae/alphafold3-weights"))
DEFAULT_REF_MAX_DATE = dt.date(2021, 9, 30)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold-input", type=Path, required=True, help="AF3 fold_input JSON file")
    parser.add_argument(
        "--example-pklzst",
        type=Path,
        default=None,
        help="Optional pre-featurized *_seed-<s>_example.pkl.zst from prep_target.py featurise",
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Directory holding af3.bin.zst")
    parser.add_argument("--af3-repo", type=Path, default=None, help="Official alphafold3 git checkout")
    parser.add_argument("--out-dir", type=Path, required=True, help="Empty or non-existent output folder")
    parser.add_argument("--target", required=True, help="Target identifier, e.g. L1 or 8TU1_n2048")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--precision", choices=SOURCE["precisions"], default=SOURCE["default_precision"])
    parser.add_argument("--recycles", type=int, default=SOURCE["default_recycles"])
    parser.add_argument("--samples", type=int, default=SOURCE["default_samples"])
    parser.add_argument("--steps", type=int, default=SOURCE["default_steps"])
    parser.add_argument("--warmup", type=int, choices=(0, 1), default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--flash-attention", choices=("triton", "xla", "cudnn"), default="triton")
    parser.add_argument("--memory", choices=("docker", "unified-docker"), default="docker")
    parser.add_argument("--allow-unpinned", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    if args.recycles < 0 or args.samples < 1 or args.steps < 1:
        parser.error("--recycles >= 0, --samples >= 1, and --steps >= 1 are required")
    return args


def _configure_xla_env(args: argparse.Namespace, cache_root: Path) -> dict[str, str]:
    for key in list(os.environ):
        if key.startswith(("XLA_", "TF_")) or key == "JAX_PLATFORMS":
            os.environ.pop(key, None)
    if args.memory == "docker":
        mem_env = {"XLA_PYTHON_CLIENT_PREALLOCATE": "true", "XLA_CLIENT_MEM_FRACTION": "0.95"}
    else:
        mem_env = {
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            "TF_FORCE_UNIFIED_MEMORY": "true",
            "XLA_CLIENT_MEM_FRACTION": "6.0",
        }
    jax_cache = cache_root / "jax"
    xdg_cache = cache_root / "xdg"
    cuda_cache = cache_root / "cuda"
    tmp_dir = short_tmp_dir(cache_root)
    for folder in (jax_cache, xdg_cache, cuda_cache):
        folder.mkdir(parents=True, exist_ok=True)
    env_updates = {
        **mem_env,
        "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false",
        "JAX_COMPILATION_CACHE_DIR": str(jax_cache),
        "XDG_CACHE_HOME": str(xdg_cache),
        "CUDA_CACHE_PATH": str(cuda_cache),
        "TMPDIR": str(tmp_dir),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    os.environ.update(env_updates)
    tempfile.tempdir = str(tmp_dir)
    return env_updates


def _parse_absl_flags_without_cli_args(prog: str) -> None:
    """Parse absl.flags on argv0 only so alphafold3/JAX never chokes on af3.py argparse flags."""
    try:
        from absl import flags as absl_flags
    except ImportError:
        return
    if not absl_flags.FLAGS.is_parsed():
        absl_flags.FLAGS([prog])


@contextlib.contextmanager
def _ensure_af3_terms_of_use_path(af3_repo: Path) -> Iterator[None]:
    """Point run_alphafold.write_outputs at repo-root OUTPUT_TERMS_OF_USE.md when src/ lacks a copy."""
    import alphafold3.cpp as af3_cpp

    orig_file = getattr(af3_cpp, "__file__", None)
    if orig_file and (Path(orig_file).parent / "OUTPUT_TERMS_OF_USE.md").is_file():
        yield
        return
    if not (af3_repo / "OUTPUT_TERMS_OF_USE.md").is_file():
        yield
        return
    af3_cpp.__file__ = str(af3_repo / "__cpp_terms_proxy__.so")
    try:
        yield
    finally:
        if orig_file is None:
            delattr(af3_cpp, "__file__")
        else:
            af3_cpp.__file__ = orig_file


def _find_weight_file(model_dir: Path) -> tuple[Path, list[Path]]:
    if not model_dir.is_dir():
        raise FileNotFoundError(f"AF3 model directory does not exist: {model_dir}")
    files = sorted(p for p in model_dir.iterdir() if p.is_file() and ".bin" in p.name)
    if len(files) != 1:
        raise RuntimeError(f"Expected exactly 1 weight file (*.bin*) in {model_dir}, found {len(files)}: {files}")
    return files[0], files


def _load_or_featurise_example(args: argparse.Namespace, af3_repo: Path, fold_input_sha: str) -> tuple[Any, dict, int, int, int, list[str]]:
    import pickle

    import numpy as np
    import zstandard
    from alphafold3.common import folding_input
    from alphafold3.constants import chemical_components
    from alphafold3.data import featurisation

    sys.dont_write_bytecode = True
    if str(af3_repo) not in sys.path:
        sys.path.insert(0, str(af3_repo))
    import run_alphafold  # noqa: E402

    loaded_inputs = list(folding_input.load_fold_inputs_from_path(args.fold_input))
    if len(loaded_inputs) != 1:
        raise ValueError(f"{args.fold_input} holds {len(loaded_inputs)} fold inputs, expected 1")
    fold_input = dataclasses.replace(loaded_inputs[0], rng_seeds=[args.seed])
    featurisation.validate_fold_input(fold_input)
    caveats: list[str] = []

    if args.example_pklzst is not None:
        with zstandard.open(args.example_pklzst, "rb") as handle:
            payload = pickle.load(handle)
        if int(payload.get("seed", -1)) != args.seed:
            raise ValueError(f"{args.example_pklzst} holds seed {payload.get('seed')}, not {args.seed}")
        if payload.get("fold_input_sha256") and payload.get("fold_input_sha256") != fold_input_sha:
            raise ValueError(
                f"{args.example_pklzst} fold_input_sha256={payload.get('fold_input_sha256')} != {fold_input_sha}"
            )
        example = payload["example"]
    else:
        buckets = tuple(int(b) for b in run_alphafold._BUCKETS.default)
        token_count = sum(
            len(chain.sequence) if getattr(chain, "sequence", None) is not None else len(getattr(chain, "ccd_ids", []) or [])
            for chain in fold_input.chains
        )
        if token_count > max(buckets):
            extra_bucket = ((token_count + 1023) // 1024) * 1024
            buckets = (*buckets, extra_bucket)
            caveats.append(f"extended AF3 token buckets up to {extra_bucket} for {token_count} tokens")
        ccd = chemical_components.Ccd(user_ccd=fold_input.user_ccd)
        ref_date_flag = getattr(run_alphafold, "_MAX_TEMPLATE_DATE", None)
        ref_max_date = (
            dt.date.fromisoformat(ref_date_flag.default) if ref_date_flag is not None else DEFAULT_REF_MAX_DATE
        )
        examples = featurisation.featurise_input(
            fold_input=fold_input,
            ccd=ccd,
            buckets=buckets,
            ref_max_modified_date=ref_max_date,
            conformer_max_iterations=run_alphafold._CONFORMER_MAX_ITERATIONS.default,
            resolve_msa_overlaps=run_alphafold._RESOLVE_MSA_OVERLAPS.default,
            fix_standalone_glycans=run_alphafold._FIX_STANDALONE_GLYCANS.default,
            verbose=False,
        )
        example = examples[0]

    padded_tokens = int(np.asarray(example["seq_mask"]).shape[0])
    tokens = int(np.asarray(example["seq_length"])) if "seq_length" in example else int(np.asarray(example["seq_mask"]).sum())
    atoms = int(np.asarray(example["pred_dense_atom_mask"]).sum())
    return fold_input, example, tokens, padded_tokens, atoms, caveats


def _tree_block_until_ready(tree: Any) -> Any:
    import jax

    return jax.tree.map(lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else x, tree)


def _coords_finite(output: Any) -> bool:
    import numpy as np

    pos = np.asarray(output["diffusion_samples"]["atom_positions"])
    return bool(pos.size > 0 and np.isfinite(pos).all())


def _dry_plan(args: argparse.Namespace, af3_repo: Path, af3_identity: dict[str, Any]) -> dict[str, Any]:
    weight_info: dict[str, Any] = {"dir": str(args.model_dir)}
    if args.model_dir.is_dir():
        bins = sorted(p.name for p in args.model_dir.iterdir() if p.is_file() and ".bin" in p.name)
        weight_info["files"] = bins
    return {
        "dry_run": True,
        "program": SOURCE["program"],
        "model": "af3",
        "target": args.target,
        "seed": args.seed,
        "fold_input": str(args.fold_input.resolve()),
        "example_pklzst": str(args.example_pklzst.resolve()) if args.example_pklzst else None,
        "out_dir": str(args.out_dir),
        "precision": args.precision,
        "bfloat16_config": "all" if args.precision == "official" else "none",
        "memory_mode": args.memory,
        "flash_attention": args.flash_attention,
        "workload": {
            "recycles": args.recycles,
            "trunk_passes": args.recycles + 1,
            "samples": args.samples,
            "steps": args.steps,
            "warmup": bool(args.warmup),
            "repeats": args.repeats,
        },
        "official_repo": af3_identity,
        "weights": weight_info,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.fold_input.is_file():
        print(f"ERROR: missing --fold-input: {args.fold_input}", file=sys.stderr)
        return EXIT_ERROR
    if args.example_pklzst is not None and not args.example_pklzst.is_file():
        print(f"ERROR: missing --example-pklzst: {args.example_pklzst}", file=sys.stderr)
        return EXIT_ERROR

    if has_output_conflict(args.out_dir):
        print(f"ERROR: refusing existing output path: {args.out_dir}", file=sys.stderr)
        return EXIT_ERROR

    af3_repo, af3_identity = resolve_source_dir(
        args.af3_repo,
        SOURCE["path"],
        DEFAULT_AF3_REPO,
        SOURCE["commit"],
        allow_unpinned=args.allow_unpinned,
    )

    if args.dry_run:
        print(json.dumps(_dry_plan(args, af3_repo, af3_identity), indent=2, sort_keys=True))
        return EXIT_OK

    refuse_existing_dir(args.out_dir)
    prev_argv = sys.argv
    prog_name = prev_argv[0] if prev_argv else "af3.py"
    sys.argv = [prog_name]
    try:
        input_sha = file_sha256(args.fold_input)
        weight_file, _ = _find_weight_file(args.model_dir)
        weights_sha = file_sha256(weight_file)

        env_updates = _configure_xla_env(args, args.out_dir / "cache")
        if str(af3_repo) not in sys.path:
            sys.path.insert(0, str(af3_repo))
        af3_spec = importlib.util.find_spec("alphafold3")
        af3_origin = Path(af3_spec.origin).resolve() if af3_spec and af3_spec.origin else None
        if af3_origin is None or not af3_origin.is_relative_to(af3_repo.resolve()):
            sys.path.insert(0, str(af3_repo / "src"))

        import haiku as hk  # noqa: E402
        import jax  # noqa: E402
        import numpy as np  # noqa: E402
        import run_alphafold  # noqa: E402
        from alphafold3.model import model as af3_model  # noqa: E402
        from alphafold3.model import model_config  # noqa: E402
        from alphafold3.model import params as af3_params  # noqa: E402
        from alphafold3.model.components import utils  # noqa: E402

        _parse_absl_flags_without_cli_args(prog_name)

        if (af3_repo / "src" / "alphafold3").is_dir():
            resolved_af3 = af3_repo.resolve()
            for mod_label, mod_obj in (("alphafold3.model.model", af3_model), ("run_alphafold", run_alphafold)):
                mod_path = Path(inspect.getfile(mod_obj)).resolve()
                if not mod_path.is_relative_to(resolved_af3):
                    raise RuntimeError(
                        f"AlphaFold 3 module {mod_label} imported from {mod_path}, outside pinned checkout {resolved_af3}"
                    )

        tokens: int | None = None
        padded_tokens: int | None = None
        atoms: int | None = None
        gpu_info: dict[str, Any] = {"available": False}
        param_load_s: float | None = None
        featurize_s: float | None = None
        compile_s: float | None = None
        write_s: float | None = None
        executions: list[float] = []
        before_in_use_gib: float | None = None
        peak_in_use_gib: float | None = None
        reserved_pool_gib: float | None = None
        reserved_source: str | None = None
        caveats: list[str] = [
            "XLA BFC peak_bytes_in_use is allocator-internal live peak and is not directly comparable to PyTorch max_memory_allocated."
        ]
        if args.warmup:
            caveats.append("XLA peak_bytes_in_use is cumulative across executions in one process and never resets between warm repeats.")

        structures: list[str] = []
        ranking_csv: Path | None = None
        runtime_meta: dict[str, Any] = {"env": env_updates}

        try:
            if jax.default_backend() != "gpu":
                raise RuntimeError(f"official af3 baseline requires GPU JAX backend, got {jax.default_backend()}")
            devices = jax.local_devices(backend="gpu")
            if len(devices) < 1:
                raise RuntimeError("no GPU devices visible to JAX")
            device = devices[0]
            gpu_info = {
                "available": True,
                "backend": jax.default_backend(),
                "name": str(device.device_kind),
                "device_kind": str(device.device_kind),
                "pci_bus_id": os.environ.get("SF_CARD_BUS"),
                "platform_version": str(getattr(device, "platform_version", "")),
                "jax_version": str(jax.__version__),
            }

            t_feat = time.perf_counter()
            fold_input, example, tokens, padded_tokens, atoms, feat_caveats = _load_or_featurise_example(
                args, af3_repo, input_sha
            )
            featurize_s = time.perf_counter() - t_feat
            caveats.extend(feat_caveats)
            batch = utils.remove_invalidly_typed_feats(example)

            bfloat16_setting = "all" if args.precision == "official" else "none"
            config = af3_model.Model.Config(
                global_config=model_config.GlobalConfig(
                    bfloat16=bfloat16_setting,
                    flash_attention_implementation=args.flash_attention,
                ),
            )
            config.num_recycles = args.recycles
            config.heads.diffusion.eval.num_samples = args.samples
            config.heads.diffusion.eval.steps = args.steps

            forward_fn = hk.transform(lambda b: af3_model.Model(config, name="diffuser")(b))
            rng_key = jax.random.PRNGKey(args.seed)

            t_param = time.perf_counter()
            raw_params = af3_params.get_model_haiku_params(str(args.model_dir))
            identifier_bytes = b""
            if "__meta__" in raw_params and "__identifier__" in raw_params["__meta__"]:
                identifier_bytes = bytes(np.asarray(raw_params["__meta__"]["__identifier__"]).tobytes())
            model_params = {k: v for k, v in raw_params.items() if k != "__meta__"}
            param_load_s = time.perf_counter() - t_param

            t_compile = time.perf_counter()
            jitted = jax.jit(forward_fn.apply, device=device)
            compiled = jitted.lower(model_params, rng_key, batch).compile()
            compile_s = time.perf_counter() - t_compile

            device_params, device_key, device_batch = jax.device_put((model_params, rng_key, batch), device)
            _tree_block_until_ready((device_params, device_key, device_batch))
            stats_before = device.memory_stats() or {}
            if "bytes_in_use" in stats_before:
                before_in_use_gib = float(stats_before["bytes_in_use"]) / GIB

            total_runs = 1 + args.repeats if args.warmup else 1
            last_output = None
            for idx in range(total_runs):
                last_output = None
                t0 = time.perf_counter()
                out_dev = compiled(device_params, device_key, device_batch)
                _tree_block_until_ready(out_dev)
                executions.append(time.perf_counter() - t0)
                last_output = out_dev

            stats_after = device.memory_stats() or {}
            if "peak_bytes_in_use" in stats_after:
                peak_in_use_gib = float(stats_after["peak_bytes_in_use"]) / GIB
            for src_key in ("peak_pool_bytes", "pool_bytes", "bytes_limit"):
                if src_key in stats_after:
                    reserved_source = src_key
                    reserved_pool_gib = float(stats_after[src_key]) / GIB
                    break

            result_np = jax.tree.map(np.asarray, last_output)
            if not _coords_finite(result_np):
                raise ValueError("official AF3 produced non-finite coordinates")
            if identifier_bytes:
                result_np["__identifier__"] = identifier_bytes

            t_write = time.perf_counter()
            name = fold_input.sanitised_name()
            struct_dir = args.out_dir / "structures" / name
            inference_results = list(
                af3_model.Model.get_inference_result(batch=example, result=result_np, target_name=fold_input.name)
            )
            run_alphafold.write_fold_input_json(fold_input, struct_dir)
            with _ensure_af3_terms_of_use_path(af3_repo):
                run_alphafold.write_outputs(
                    all_inference_results=[
                        run_alphafold.ResultsForSeed(
                            seed=args.seed, inference_results=inference_results, full_fold_input=fold_input
                        )
                    ],
                    output_dir=struct_dir,
                    job_name=name,
                    compress_large_output_files=run_alphafold._COMPRESS_LARGE_OUTPUT_FILES.default,
                    save_terms_of_use=run_alphafold._SAVE_TERMS_OF_USE.default,
                )
            write_s = time.perf_counter() - t_write

            structures = [
                str(struct_dir / f"seed-{args.seed}_sample-{i}" / f"{name}_seed-{args.seed}_sample-{i}_model.cif")
                for i in range(args.samples)
            ]
            ranking_csv = struct_dir / f"{name}_ranking_scores.csv"
            runtime_meta.update(
                {
                    "bfloat16": bfloat16_setting,
                    "flash_attention": args.flash_attention,
                    "memory_mode": args.memory,
                    "featurize_s": featurize_s,
                    "param_load_s": param_load_s,
                    "compile_s": compile_s,
                    "write_s": write_s,
                    "xla_stats_before": {k: int(v) for k, v in stats_before.items() if isinstance(v, (int, float))},
                    "xla_stats_after": {k: int(v) for k, v in stats_after.items() if isinstance(v, (int, float))},
                }
            )

            ts = timing_summary(executions, warmup=bool(args.warmup))
            mem = unified_memory_block(
                xla_peak_in_use_gib=peak_in_use_gib,
                xla_before_in_use_gib=before_in_use_gib,
                xla_reserved_pool_gib=reserved_pool_gib,
                xla_reserved_source=reserved_source,
            )
            record = unified_record(
                program=SOURCE["program"],
                model="af3",
                target=args.target,
                seed=args.seed,
                status="fit",
                failure_class=None,
                first_error_line=None,
                precision=args.precision,
                allocator=f"XLA BFC ({args.memory})",
                memory_counter="XLA peak_bytes_in_use",
                memory_region="compiled full forward after device_put",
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
                padded_tokens=padded_tokens,
                atoms=atoms,
                input_sha256=input_sha,
                weights_path=str(weight_file),
                weights_sha256=weights_sha,
                repo_root=str(REPO),
                official_repo=af3_identity,
                timing_s=ts,
                memory_gib=mem,
                coords_finite=True,
                structures=structures,
                ranking_csv=str(ranking_csv),
                runtime=runtime_meta,
                caveats=caveats,
            )
            write_json_atomic(args.out_dir / "record.json", record)
            write_json_atomic(args.out_dir / "status.json", unified_status(record))
            print(json.dumps(unified_status(record), indent=2, sort_keys=True))
            return EXIT_OK
        except BaseException as exc:
            failure_class, err_line, exit_code = classify_exception(exc)
            status_name = "oom" if failure_class == "oom" else ("nonfinite" if exit_code == EXIT_NONFINITE else "error")
            ts = timing_summary(executions, warmup=bool(args.warmup))
            mem = unified_memory_block(
                xla_peak_in_use_gib=peak_in_use_gib,
                xla_before_in_use_gib=before_in_use_gib,
                xla_reserved_pool_gib=reserved_pool_gib,
                xla_reserved_source=reserved_source,
            )
            record = unified_record(
                program=SOURCE["program"],
                model="af3",
                target=args.target,
                seed=args.seed,
                status=status_name,
                failure_class=failure_class,
                first_error_line=first_line_of(err_line),
                precision=args.precision,
                allocator=f"XLA BFC ({args.memory})",
                memory_counter="XLA peak_bytes_in_use",
                memory_region="compiled full forward after device_put",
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
                padded_tokens=padded_tokens,
                atoms=atoms,
                input_sha256=input_sha,
                weights_path=str(weight_file),
                weights_sha256=weights_sha,
                repo_root=str(REPO),
                official_repo=af3_identity,
                timing_s=ts,
                memory_gib=mem,
                coords_finite=False if status_name == "nonfinite" else None,
                structures=structures,
                ranking_csv=str(ranking_csv) if ranking_csv else None,
                runtime=runtime_meta,
                caveats=caveats,
            )
            write_json_atomic(args.out_dir / "record.json", record)
            write_json_atomic(args.out_dir / "status.json", unified_status(record))
            print(f"ERROR ({failure_class}): {err_line}", file=sys.stderr)
            return exit_code
    finally:
        sys.argv = prev_argv


if __name__ == "__main__":
    raise SystemExit(main())
