"""Combined Whole-Model E2E Split-Mantissa Accuracy Benchmark on AlphaFold 3 (L1).

Runs Trunk ``Z`` split-mantissa AND Diffusion ``L`` split-mantissa TOGETHER in the same real
AlphaFold 3 fold (zero edits to ``src/``), directly through production ``Model.sample_diffusion``
and ``Model.confidence_heads``:

  1. ``control_bf16``                 : Exact BF16 Trunk (``base_ops``) +
                                        ``cache_dtype=torch.bfloat16, offload_whole=True, batch_samples=True, cuda_graph=True``
  2. ``e2e_mxfp8_i4ef__diff_int4``    : Trunk ``z_mxfp8_i4lo_sub_ef`` +
                                        ``packed_cache="int4", offload_whole=True, batch_samples=True, cuda_graph=True``
  3. ``e2e_mxfp8_i4ef__diff_u2max3d`` : Trunk ``z_mxfp8_i4lo_sub_ef`` +
                                        ``packed_cache="u2max-3d", offload_whole=True, batch_samples=True, cuda_graph=False``
  4. ``e2e_i4_i8res__diff_u2max3d``   : Trunk ``z_i4hi_i8lo_sub_restore`` +
                                        ``packed_cache="u2max-3d", offload_whole=True, batch_samples=True, cuda_graph=False``

Arms sharing a trunk spec (``z_mxfp8_i4lo_sub_ef``) execute the 11-pass trunk ONCE, move the trunk
pair to a single page-locked ``HostGrid`` via ``pair_to_host_grid``, and serve every diffusion arm
in that group with identical trunk embeddings, distogram, and post-trunk RNG state before calling
``close_pair`` in ``finally``. Records full timing, separate diffusion/heads memory peaks,
US-align TM-score, OpenStructure lDDT, ranking confidence, and pinned CCP4 covalent geometry.
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

    if not any(name in os.environ for name in VARIABLES):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections.abc import Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

_BENCH_RUN_DIR = str(Path(__file__).resolve().parents[1] / "run")
if _BENCH_RUN_DIR not in sys.path:
    sys.path.insert(0, _BENCH_RUN_DIR)

from official_model import load_batch as load_af3_batch  # noqa: E402
from official_model import padded_batch  # noqa: E402

from benchmarks.accuracy.gate50_full_blackwell_mx_probe import TARGET_SPECS  # noqa: E402
from benchmarks.accuracy.gate56_e2e_decdec_diffusion_poc import _score_arm_outputs  # noqa: E402
from benchmarks.accuracy.gate57_trunk_split_mantissa_probe import (  # noqa: E402
    GATE57_ARMS,
    _build_gate57_trunk_ops,
    estimate_pcie_bits_per_block,
)
from benchmarks.accuracy.pair_outlier_precision_probe import _repo_clean_state  # noqa: E402
from benchmarks.kernels.gate53_cpu_gpu_coexec_probe import (  # noqa: E402
    configure_and_verify_cpu_threads,
    read_cpu_info,
    read_gpu_hw_state,
)
from src.kernels.constants import PACKED_BIAS_TILE, QUERY_BLOCK_ROWS  # noqa: E402
from src.models.af3 import OfficialAF3Config, PrecisionPolicy, load_official_params  # noqa: E402
from src.models.af3 import diffusion as af3_diffusion  # noqa: E402
from src.models.af3.features import batch_from_arrays  # noqa: E402
from src.models.af3.model import Model  # noqa: E402
from src.runtime.constants import DEFAULT_BAND_ROWS  # noqa: E402
from src.runtime.host_grid import HostGrid  # noqa: E402
from src.runtime.memory import close_pair, pair_to_host_grid  # noqa: E402
from src.runtime.packed_logits import PACKED_LOGIT_FORMATS  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402

GIB = float(1024**3)


@dataclass(frozen=True)
class E2ESplitMantissaArm:
    """Paired trunk + production diffusion configuration for one combined E2E arm."""

    name: str
    trunk_arm: str  # key in GATE57_ARMS
    packed_cache: str | None = None  # None (BF16 cache) | "int4" | "u2max-3d"
    cache_dtype: torch.dtype = torch.float32  # torch.bfloat16 only when packed_cache is None
    offload_whole: bool = True
    batch_samples: bool = True
    cuda_graph: bool = True


ARMS: dict[str, E2ESplitMantissaArm] = {
    "control_bf16": E2ESplitMantissaArm(
        name="control_bf16",
        trunk_arm="control_bf16",
        packed_cache=None,
        cache_dtype=torch.bfloat16,
        offload_whole=True,
        batch_samples=True,
        cuda_graph=True,
    ),
    "e2e_mxfp8_i4ef__diff_int4": E2ESplitMantissaArm(
        name="e2e_mxfp8_i4ef__diff_int4",
        trunk_arm="z_mxfp8_i4lo_sub_ef",
        packed_cache="int4",
        cache_dtype=torch.float32,
        offload_whole=True,
        batch_samples=True,
        cuda_graph=True,
    ),
    "e2e_mxfp8_i4ef__diff_u2max3d": E2ESplitMantissaArm(
        name="e2e_mxfp8_i4ef__diff_u2max3d",
        trunk_arm="z_mxfp8_i4lo_sub_ef",
        packed_cache="u2max-3d",
        cache_dtype=torch.float32,
        offload_whole=True,
        batch_samples=True,
        cuda_graph=False,
    ),
    "e2e_i4_i8res__diff_u2max3d": E2ESplitMantissaArm(
        name="e2e_i4_i8res__diff_u2max3d",
        trunk_arm="z_i4hi_i8lo_sub_restore",
        packed_cache="u2max-3d",
        cache_dtype=torch.float32,
        offload_whole=True,
        batch_samples=True,
        cuda_graph=False,
    ),
}
ARM_NAMES: tuple[str, ...] = tuple(ARMS.keys())


def validate_arm(
    arm: E2ESplitMantissaArm,
    *,
    band_rows: int = DEFAULT_BAND_ROWS,
    attention_backend: str = "triton",
) -> None:
    """Enforce trunk existence and ``src/models/af3/diffusion.py`` sampling invariants."""
    if arm.trunk_arm not in GATE57_ARMS:
        raise ValueError(f"unknown trunk_arm {arm.trunk_arm!r}; choices: {sorted(GATE57_ARMS)}")
    if band_rows < 1:
        raise ValueError(f"band_rows must be positive, got {band_rows}")
    if arm.offload_whole and attention_backend == "triton" and band_rows % QUERY_BLOCK_ROWS != 0:
        raise ValueError(
            f"offload_whole on Triton requires band_rows divisible by {QUERY_BLOCK_ROWS}, got {band_rows}"
        )
    if arm.packed_cache is not None:
        if arm.packed_cache not in PACKED_LOGIT_FORMATS:
            raise ValueError(f"packed_cache must be one of {PACKED_LOGIT_FORMATS}, got {arm.packed_cache!r}")
        if arm.cache_dtype != torch.float32:
            raise ValueError("packed_cache cannot be combined with non-default cache_dtype (diffusion.py:1346)")
        if arm.cuda_graph and arm.packed_cache == "u2max-3d":
            raise ValueError("packed_cache='u2max-3d' refuses cuda_graph=True (diffusion.py:1356)")
        if arm.packed_cache == "u2max-3d" and band_rows % PACKED_BIAS_TILE != 0:
            raise ValueError(
                f"packed_cache='u2max-3d' requires band_rows divisible by {PACKED_BIAS_TILE}, got {band_rows}"
            )
    elif arm.cache_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"unsupported cache_dtype {arm.cache_dtype!r}")


def diffusion_sampling_kwargs(
    arm: E2ESplitMantissaArm,
    *,
    band_rows: int = DEFAULT_BAND_ROWS,
    attention_backend: str = "triton",
) -> dict[str, object]:
    """Return validated ``Model.sample_diffusion`` keywords for ``arm``."""
    validate_arm(arm, band_rows=band_rows, attention_backend=attention_backend)
    kw: dict[str, object] = {
        "cache_pair_logits": True,
        "cache_pair_cond": True,
        "cache_static": True,
        "offload_whole": arm.offload_whole,
        "batch_samples": arm.batch_samples,
        "cuda_graph": arm.cuda_graph,
    }
    if arm.packed_cache is not None:
        kw["packed_cache"] = arm.packed_cache
    else:
        kw["cache_dtype"] = arm.cache_dtype
    return kw


def arm_config_record(arm: E2ESplitMantissaArm, *, band_rows: int = DEFAULT_BAND_ROWS) -> dict[str, object]:
    """JSON-serializable record of every arm setting affecting trunk or diffusion."""
    return {
        "name": arm.name,
        "trunk_arm": arm.trunk_arm,
        "packed_cache": arm.packed_cache,
        "cache_dtype": None if arm.packed_cache is not None else str(arm.cache_dtype).removeprefix("torch."),
        "offload_whole": arm.offload_whole,
        "batch_samples": arm.batch_samples,
        "cuda_graph": arm.cuda_graph,
        "band_rows": band_rows,
    }


def group_arms_by_trunk(
    arm_names: Sequence[str],
    *,
    band_rows: int = DEFAULT_BAND_ROWS,
    attention_backend: str = "triton",
) -> list[tuple[str, list[E2ESplitMantissaArm]]]:
    """Group requested E2E arms by shared trunk spec, preserving first-seen trunk order."""
    if not arm_names:
        raise ValueError("at least one arm must be requested")
    seen_arms: set[str] = set()
    trunk_order: list[str] = []
    buckets: dict[str, list[E2ESplitMantissaArm]] = {}
    for name in arm_names:
        if name not in ARMS:
            raise ValueError(f"unknown arm {name!r}; expected one of {ARM_NAMES}")
        if name in seen_arms:
            raise ValueError(f"duplicate arm requested: {name!r}")
        seen_arms.add(name)
        arm = ARMS[name]
        validate_arm(arm, band_rows=band_rows, attention_backend=attention_backend)
        if arm.trunk_arm not in buckets:
            trunk_order.append(arm.trunk_arm)
            buckets[arm.trunk_arm] = []
        buckets[arm.trunk_arm].append(arm)
    return [(trunk_name, buckets[trunk_name]) for trunk_name in trunk_order]


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _compute_deltas_vs_control(arms_records: dict[str, dict]) -> dict[str, dict[str, float | int]]:
    if "control_bf16" not in arms_records:
        return {}
    ctrl = arms_records["control_bf16"]
    ctrl_geom = ctrl.get("geometry") or {}
    deltas: dict[str, dict[str, float | int]] = {}
    for arm_name, rec in arms_records.items():
        if arm_name == "control_bf16":
            continue
        row: dict[str, float | int] = {
            "d_top_tm": round(rec["top_tm_score"] - ctrl["top_tm_score"], 5),
            "d_mean_tm": round(rec["mean_tm_score"] - ctrl["mean_tm_score"], 5),
            "d_top_lddt": round(rec["top_lddt"] - ctrl["top_lddt"], 5),
            "d_mean_lddt": round(rec["mean_lddt"] - ctrl["mean_lddt"], 5),
            "d_top_rank_conf": round(rec["top_ranking_score"] - ctrl["top_ranking_score"], 5),
        }
        rec_geom = rec.get("geometry") or {}
        if "mean_clashes" in rec_geom and "mean_clashes" in ctrl_geom:
            row["d_mean_clashes"] = round(rec_geom["mean_clashes"] - ctrl_geom["mean_clashes"], 2)
            row["d_max_bond_outliers"] = int(rec_geom["max_bond_outliers"] - ctrl_geom["max_bond_outliers"])
            row["d_max_angle_outliers"] = int(rec_geom["max_angle_outliers"] - ctrl_geom["max_angle_outliers"])
        deltas[arm_name] = row
    return deltas


def _run_shared_trunk(
    model: Model,
    base_ops,
    fast_pol: FastPolicy,
    batch: dict,
    valid_2d: torch.Tensor,
    *,
    trunk_arm_name: str,
    seed: int,
    num_recycles: int,
    gathers,
) -> tuple[dict, dict, torch.Tensor, dict[str, object]]:
    """Run trunk + distogram once, move trunk pair to one shared HostGrid, and restore ``base_ops``."""
    device = batch["seq_mask"].device
    gate57_arm = GATE57_ARMS[trunk_arm_name]
    trunk_stats: dict = {}
    custom_ops = _build_gate57_trunk_ops(base_ops, fast_pol, gate57_arm, valid_2d, trunk_stats)

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    g = torch.Generator(device=device).manual_seed(seed)
    model.trunk_ops = custom_ops
    try:
        t0 = time.perf_counter()
        embeddings = model.run_trunk(batch, num_recycles=num_recycles, generator=g, gathers=gathers)
        rng_after_trunk = g.get_state().clone()
    finally:
        model.trunk_ops = base_ops

    distogram = model.distogram_head(batch, embeddings, return_distogram=False)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    trunk_s = round(time.perf_counter() - t0, 2)
    trunk_peak_alloc = round(torch.cuda.max_memory_allocated(device) / GIB, 3) if device.type == "cuda" else 0.0
    trunk_peak_res = round(torch.cuda.max_memory_reserved(device) / GIB, 3) if device.type == "cuda" else 0.0

    # Offload GPU trunk pair once into a page-locked HostGrid shared read-only by all diffusion arms and
    # read in row bands by confidence_heads (heads.py:543-554 supports HostGrid with offload_whole_trunk=False).
    pair_to_host_grid(embeddings)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    trunk_meta: dict[str, object] = {
        "trunk_arm": trunk_arm_name,
        "trunk_s": trunk_s,
        "trunk_peak_allocated_gib": trunk_peak_alloc,
        "trunk_peak_reserved_gib": trunk_peak_res,
        "pair_is_host_grid": isinstance(embeddings["pair"], HostGrid),
        "trunk_split_stats": trunk_stats,
        "trunk_analytic_budget": estimate_pcie_bits_per_block(gate57_arm),
    }
    return embeddings, distogram, rng_after_trunk, trunk_meta


def _run_diffusion_and_heads_arm(
    model: Model,
    batch: dict,
    *,
    embeddings: dict,
    distogram: dict,
    gathers,
    rng_after_trunk: torch.Tensor,
    draws: dict,
    num_samples: int,
    num_steps: int,
    arm: E2ESplitMantissaArm,
    band_rows: int = DEFAULT_BAND_ROWS,
    attention_backend: str = "triton",
) -> tuple[dict, dict[str, object]]:
    """Run real ``Model.sample_diffusion`` -> ``Model.confidence_heads`` with separate peak tracking."""
    device = batch["seq_mask"].device
    g_arm = torch.Generator(device=device)
    g_arm.set_state(rng_after_trunk)
    emb_arm = dict(embeddings)
    sampling = {
        "num_samples": num_samples,
        "num_steps": num_steps,
        "gathers": gathers,
        **diffusion_sampling_kwargs(arm, band_rows=band_rows, attention_backend=attention_backend),
        **draws,
    }
    if sampling.get("draws") is None and sampling.get("generator") is None:
        sampling["generator"] = g_arm

    static_timing: dict[str, object] = {"static_build_s": 0.0, "packed_closed": None}
    orig_static = af3_diffusion.diffusion_static

    def _timed_diffusion_static(*s_args, **s_kwargs):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        res = orig_static(*s_args, **s_kwargs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        static_timing["static_build_s"] = round(time.perf_counter() - t0, 3)
        static_timing["packed_ref"] = res.token_logits_packed
        return res

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    try:
        af3_diffusion.diffusion_static = _timed_diffusion_static
        try:
            t_diff0 = time.perf_counter()
            samples = model.sample_diffusion(batch, emb_arm, **sampling)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            total_diff_s = round(time.perf_counter() - t_diff0, 2)
        finally:
            af3_diffusion.diffusion_static = orig_static

        packed_ref = static_timing.pop("packed_ref", None)
        if packed_ref is not None:
            static_timing["packed_closed"] = bool(packed_ref.closed)
            del packed_ref

        diff_peak_alloc = round(torch.cuda.max_memory_allocated(device) / GIB, 3) if device.type == "cuda" else 0.0
        diff_peak_res = round(torch.cuda.max_memory_reserved(device) / GIB, 3) if device.type == "cuda" else 0.0

        # No manual packed-cache release: real src/models/af3/diffusion.py finally: must have freed it.
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        t_heads0 = time.perf_counter()
        confidence = model.confidence_heads(batch, emb_arm, samples["atom_positions"])
        output = {"diffusion_samples": samples, "distogram": distogram, **confidence}
        output.update(model.confidence_scores(batch, confidence))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        heads_s = round(time.perf_counter() - t_heads0, 2)
        heads_peak_alloc = round(torch.cuda.max_memory_allocated(device) / GIB, 3) if device.type == "cuda" else 0.0
        heads_peak_res = round(torch.cuda.max_memory_reserved(device) / GIB, 3) if device.type == "cuda" else 0.0
    finally:
        # Only close emb_arm["pair"] if sample_diffusion created a fresh HostGrid distinct from the shared one.
        if isinstance(emb_arm.get("pair"), HostGrid) and emb_arm["pair"] is not embeddings.get("pair"):
            close_pair(emb_arm)

    static_build_s = float(static_timing["static_build_s"])
    denoise_s = round(max(total_diff_s - static_build_s, 0.0), 2)
    metrics: dict[str, object] = {
        "static_build_s": static_build_s,
        "denoise_s": denoise_s,
        "diffusion_total_s": total_diff_s,
        "heads_s": heads_s,
        "diff_and_heads_s": round(total_diff_s + heads_s, 2),
        "diff_peak_allocated_gib": diff_peak_alloc,
        "diff_peak_reserved_gib": diff_peak_res,
        "heads_peak_allocated_gib": heads_peak_alloc,
        "heads_peak_reserved_gib": heads_peak_res,
        "packed_closed_after_diffusion": static_timing["packed_closed"],
    }
    return output, metrics


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("run", "dry-run"), default="run")
    ap.add_argument("--data", type=Path, default=Path("/mnt/fuse4_data/tae"))
    ap.add_argument("--weights", type=Path, default=Path("/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst"))
    ap.add_argument("--monlib", type=Path, default=Path("/mnt/fuse4_data/tae/runs/output/bf16_pair_016_geometry/monomers"))
    ap.add_argument("--monlib-sha256", default="5d8548eb9ad8d57650044c1a2b907ba918d87b06b0b75fb9de37cd24bd4c8e9c")
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--target", type=str, default="L1")
    ap.add_argument("--arms", type=str, default=":".join(ARM_NAMES))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--matmul-precision", choices=("high", "highest"), default="high")
    ap.add_argument("--num-recycles", type=int, default=10)
    ap.add_argument("--num-samples", type=int, default=5)
    ap.add_argument("--num-steps", type=int, default=200)
    ap.add_argument("--band-rows", type=int, default=DEFAULT_BAND_ROWS)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/e2e_split_mantissa"))
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--unclean", action="store_true")
    args = ap.parse_args(argv)

    if args.target not in TARGET_SPECS:
        raise ValueError(f"unknown target {args.target!r}; choices: {sorted(TARGET_SPECS)}")
    arm_list = [x.strip() for x in args.arms.replace(",", ":").split(":") if x.strip()]
    groups = group_arms_by_trunk(arm_list, band_rows=args.band_rows, attention_backend="triton")
    trunk_group_summary = [
        {
            "trunk_arm": trunk_name,
            "arms": [arm.name for arm in group_arms],
            "trunk_analytic_budget": estimate_pcie_bits_per_block(GATE57_ARMS[trunk_name]),
        }
        for trunk_name, group_arms in groups
    ]
    arm_configs = {
        arm.name: arm_config_record(arm, band_rows=args.band_rows)
        for _, group_arms in groups
        for arm in group_arms
    }

    commit, dirty = _repo_clean_state()
    if args.mode == "dry-run":
        payload = {
            "benchmark": "e2e_split_mantissa_L1",
            "mode": "dry-run",
            "commit": commit,
            "unclean": dirty,
            "target": args.target,
            "seed": args.seed,
            "matmul_precision": args.matmul_precision,
            "num_recycles": args.num_recycles,
            "num_samples": args.num_samples,
            "num_steps": args.num_steps,
            "band_rows": args.band_rows,
            "arms_requested": arm_list,
            "trunk_groups": trunk_group_summary,
            "arm_configs": arm_configs,
        }
        _write_json(args.out_json, payload)
        print(
            f"[e2e_split_mantissa dry-run] ok commit={commit} target={args.target} "
            f"arms={len(arm_list)} unique_trunks={len(groups)} out={args.out_json}",
            flush=True,
        )
        return 0

    if dirty and not args.unclean:
        raise SystemExit(f"refusing dirty repo at {commit}; commit cleanly or pass --unclean")
    if not torch.cuda.is_available():
        raise SystemExit("e2e_split_mantissa_L1 --mode run requires a CUDA GPU")

    device = torch.device("cuda")
    torch.set_float32_matmul_precision(args.matmul_precision)
    thr_info = configure_and_verify_cpu_threads(None)
    cpu_info = read_cpu_info()
    gpu_info = read_gpu_hw_state()

    tid = args.target
    spec = TARGET_SPECS[tid]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    t_load = time.perf_counter()
    params = load_official_params(args.weights).to(device=device)
    print(
        f"[e2e_split_mantissa] loaded AF3 weights on {gpu_info.get('gpu_name')} "
        f"in {time.perf_counter() - t_load:.2f}s (matmul_precision={args.matmul_precision})",
        flush=True,
    )
    fast_pol = FastPolicy(dtype=torch.bfloat16, backend="triton", band_rows=args.band_rows)
    model = Model(params, config=OfficialAF3Config(), policy=PrecisionPolicy("official"), fast_policy=fast_pol)
    base_ops = model.trunk_ops
    monlib = args.monlib if args.monlib.is_dir() else None

    batch_path = args.data / spec["bundle"] / spec["batch_tpl"].format(seed=args.seed)
    raw_payload = load_af3_batch(batch_path)
    padded_arrays, bucket, run_b, draws = padded_batch(raw_payload["batch"])
    batch = batch_from_arrays(padded_arrays, device=device)
    seq_mask = batch["seq_mask"].to(torch.bool)
    valid_2d = seq_mask[:, None] & seq_mask[None, :]
    n_valid = int(seq_mask.sum().item())
    gathers = model.atom_gathers(batch)

    payload: dict = {
        "benchmark": "e2e_split_mantissa_L1",
        "level": (
            "Level-3 Combined Whole-Model E2E (11/11 Trunk Z split-mantissa + "
            "production 5x200 Diffusion L split-mantissa, US-align TM, OST lDDT, pinned CCP4 geometry)"
        ),
        "mode": "run",
        "commit": commit,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "sf_card_bus": os.environ.get("SF_CARD_BUS"),
        "cpu_info": cpu_info,
        "gpu_hw_state": gpu_info,
        "thread_audit": thr_info,
        "torch": torch.__version__,
        "matmul_precision": args.matmul_precision,
        "target": tid,
        "batch": str(batch_path),
        "features_sha256": raw_payload.get("features_sha256"),
        "n_valid": n_valid,
        "bucket": bucket,
        "run_bucket": run_b,
        "seed": args.seed,
        "num_recycles": args.num_recycles,
        "num_samples": args.num_samples,
        "num_steps": args.num_steps,
        "band_rows": args.band_rows,
        "arms_requested": arm_list,
        "trunk_groups": trunk_group_summary,
        "trunks": {},
        "arms": {},
        "deltas_vs_control": {},
    }

    for trunk_name, group_arms in groups:
        arm_names_in_group = [arm.name for arm in group_arms]
        print(
            f"\n=== trunk={trunk_name} (serving {arm_names_in_group}, N={n_valid}, bucket={run_b}) ===",
            flush=True,
        )
        embeddings, distogram, rng_after_trunk, trunk_meta = _run_shared_trunk(
            model,
            base_ops,
            fast_pol,
            batch,
            valid_2d,
            trunk_arm_name=trunk_name,
            seed=args.seed,
            num_recycles=args.num_recycles,
            gathers=gathers,
        )
        payload["trunks"][trunk_name] = trunk_meta
        print(
            f"  [TRUNK DONE] {trunk_name}: trunk={trunk_meta['trunk_s']}s "
            f"peak={trunk_meta['trunk_peak_allocated_gib']}/{trunk_meta['trunk_peak_reserved_gib']}GiB "
            f"host_grid={trunk_meta['pair_is_host_grid']}",
            flush=True,
        )

        try:
            for arm in group_arms:
                print(f"--- arm={arm.name} (trunk={arm.trunk_arm}, packed={arm.packed_cache}, graph={arm.cuda_graph}) ---", flush=True)
                outputs, diff_metrics = _run_diffusion_and_heads_arm(
                    model,
                    batch,
                    embeddings=embeddings,
                    distogram=distogram,
                    gathers=gathers,
                    rng_after_trunk=rng_after_trunk,
                    draws=draws,
                    num_samples=args.num_samples,
                    num_steps=args.num_steps,
                    arm=arm,
                    band_rows=args.band_rows,
                    attention_backend="triton",
                )
                scored = _score_arm_outputs(
                    outputs=outputs,
                    model=model,
                    tid=tid,
                    spec=spec,
                    arm_name=arm.name,
                    bucket=bucket,
                    run_bucket=run_b,
                    seed=args.seed,
                    features_sha256=raw_payload.get("features_sha256"),
                    diff_and_heads_s=float(diff_metrics["diff_and_heads_s"]),
                    out_dir=args.out_dir,
                    repo=args.repo,
                    data=args.data,
                    monlib=monlib,
                    monlib_sha=args.monlib_sha256,
                )
                del outputs
                gc.collect()
                torch.cuda.empty_cache()

                rec = {
                    "arm": arm.name,
                    "trunk_arm": arm.trunk_arm,
                    "diffusion_config": arm_configs[arm.name],
                    "trunk_s": trunk_meta["trunk_s"],
                    "trunk_peak_allocated_gib": trunk_meta["trunk_peak_allocated_gib"],
                    "trunk_peak_reserved_gib": trunk_meta["trunk_peak_reserved_gib"],
                    **diff_metrics,
                    "total_e2e_s": round(float(trunk_meta["trunk_s"]) + float(diff_metrics["diff_and_heads_s"]), 2),
                    "trunk_split_stats": trunk_meta["trunk_split_stats"],
                    "trunk_analytic_budget": trunk_meta["trunk_analytic_budget"],
                    **scored,
                }
                payload["arms"][arm.name] = rec
                payload["deltas_vs_control"] = _compute_deltas_vs_control(payload["arms"])
                _write_json(args.out_json, payload)

                geom = rec.get("geometry") or {}
                print(
                    f"  [ARM DONE] {arm.name}: trunk={rec['trunk_s']}s static={rec['static_build_s']}s "
                    f"denoise={rec['denoise_s']}s diff={rec['diffusion_total_s']}s heads={rec['heads_s']}s "
                    f"diffPeak={rec['diff_peak_allocated_gib']}/{rec['diff_peak_reserved_gib']}GiB "
                    f"headsPeak={rec['heads_peak_allocated_gib']}/{rec['heads_peak_reserved_gib']}GiB "
                    f"closed={rec['packed_closed_after_diffusion']} "
                    f"topTM={rec['top_tm_score']} mTM={rec['mean_tm_score']} mLDDT={rec['mean_lddt']} "
                    f"conf={rec['top_ranking_score']} "
                    f"geom={geom.get('mean_clashes')}/{geom.get('max_bond_outliers')}/{geom.get('max_angle_outliers')}",
                    flush=True,
                )
        finally:
            close_pair(embeddings)
            del embeddings, distogram, rng_after_trunk
            gc.collect()
            torch.cuda.empty_cache()

    print(f"\n=== e2e_split_mantissa_L1 DONE: wrote {args.out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
