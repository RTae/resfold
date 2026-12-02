"""End-to-end GPU verification of Phase 1 + Phase 2 packed diffusion caches in real StreamFold AF3.

Runs paired L1 folds (N=1,872, bucket=2,048, seed=1, cached 11-pass BF16 trunk, 5x200 steps)
directly through ``Model.sample_diffusion`` with ZERO monkey-patching of attention or packing:

  1. ``control_bf16_eager``   : ``cache_dtype=torch.bfloat16, cuda_graph=False``
  2. ``control_bf16_graphed`` : ``cache_dtype=torch.bfloat16, cuda_graph=True``
  3. ``src_int4_graphed``     : ``packed_cache="int4", cuda_graph=True``
  4. ``src_u2max_3d_eager``   : ``packed_cache="u2max-3d", cuda_graph=False``

Separately records static build (including fused GPU tile packing), denoising time, diffusion-only
allocated/reserved peak memory, confidence-heads peak memory (proving zero packed-cache leak),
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
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

_BENCH_RUN_DIR = str(Path(__file__).resolve().parents[1] / "run")
if _BENCH_RUN_DIR not in sys.path:
    sys.path.insert(0, _BENCH_RUN_DIR)

from official_model import load_batch as load_af3_batch  # noqa: E402
from official_model import padded_batch  # noqa: E402

from benchmarks.accuracy.gate50_full_blackwell_mx_probe import TARGET_SPECS  # noqa: E402
from benchmarks.accuracy.gate56_e2e_decdec_diffusion_poc import _score_arm_outputs  # noqa: E402
from benchmarks.accuracy.pair_outlier_precision_probe import _repo_clean_state  # noqa: E402
from benchmarks.kernels.gate53_cpu_gpu_coexec_probe import (  # noqa: E402
    configure_and_verify_cpu_threads,
    read_cpu_info,
    read_gpu_hw_state,
)
from src.kernels.flash_attention import flash_attention  # noqa: E402
from src.kernels.packed_bias_attention import (  # noqa: E402
    PackedBlockBias,
    SparseResidualTiles,
    pack_int4_bias,
    pack_u2max_and_residuals,
    packed_bias_attention,
)
from src.models.af3 import OfficialAF3Config, PrecisionPolicy, load_official_params  # noqa: E402
from src.models.af3 import diffusion as af3_diffusion  # noqa: E402
from src.models.af3.features import batch_from_arrays  # noqa: E402
from src.models.af3.model import Model  # noqa: E402
from src.runtime.host_grid import HostTensor  # noqa: E402
from src.runtime.packed_logits import (  # noqa: E402
    PackedLogitCache,
    PackedLogitSession,
    build_sparse_tile_tables,
    compute_3d_contact_tiles,
)
from src.runtime.policy import FastPolicy  # noqa: E402

GIB = float(1024**3)
ARMS = (
    "control_bf16_eager",
    "control_bf16_graphed",
    "src_int4_graphed",
    "src_u2max_3d_eager",
)


def _arm_kwargs(arm_name: str) -> dict:
    if arm_name == "control_bf16_eager":
        return {"cache_dtype": torch.bfloat16, "cuda_graph": False}
    if arm_name == "control_bf16_graphed":
        return {"cache_dtype": torch.bfloat16, "cuda_graph": True}
    if arm_name == "src_int4_graphed":
        return {"packed_cache": "int4", "cuda_graph": True}
    if arm_name == "src_u2max_3d_eager":
        return {"packed_cache": "u2max-3d", "cuda_graph": False}
    raise ValueError(f"unknown arm {arm_name!r}; expected one of {ARMS}")


def _run_real_arm(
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
    arm_name: str,
) -> tuple[dict, dict[str, float]]:
    """Run real Model.sample_diffusion -> Model.confidence_heads with timed static build and clean peaks."""
    device = batch["seq_mask"].device
    g_arm = torch.Generator(device=device)
    g_arm.set_state(rng_after_trunk)
    emb_arm = dict(embeddings)
    sampling = {
        "num_samples": num_samples,
        "num_steps": num_steps,
        "cache_pair_logits": True,
        "cache_pair_cond": True,
        "cache_static": True,
        "gathers": gathers,
        **_arm_kwargs(arm_name),
        **draws,
    }
    if sampling.get("draws") is None and sampling.get("generator") is None:
        sampling["generator"] = g_arm

    static_timing = {"static_build_s": 0.0, "packed_closed": None}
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

    # No manual cache release here: real src/models/af3/diffusion.py finally: must have freed packed caches!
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

    denoise_s = round(max(total_diff_s - static_timing["static_build_s"], 0.0), 2)
    metrics = {
        "static_build_s": static_timing["static_build_s"],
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


def _run_kernel_diag(device: torch.device) -> dict[str, dict[str, float]]:
    """Paired kernel timing on L1 diffusion attention shape (B=1, H=16, N=2048, D=48, FP32)."""
    kernel_diag: dict[str, dict[str, float]] = {}
    q_d = torch.randn((1, 16, 2048, 48), device=device, dtype=torch.float32)
    k_d = torch.randn((1, 16, 2048, 48), device=device, dtype=torch.float32)
    v_d = torch.randn((1, 16, 2048, 48), device=device, dtype=torch.float32)
    b_d = torch.randn((16, 2048, 2048), device=device, dtype=torch.bfloat16)
    m_d = torch.ones((1, 2048), device=device, dtype=torch.bool)
    p_i4 = PackedBlockBias(pack_int4_bias(b_d, valid_k=m_d[0], backend="triton"))
    u2_base, rc_full, rs_full = pack_u2max_and_residuals(b_d, valid_k=m_d[0], backend="triton")
    p_u2 = PackedBlockBias(u2_base)
    # Build ~12% active 16x16 tiles (diagonal band |ti - tj| <= 7 -> ~11.9% active at NT=128) matching L1.
    nt = 128
    coords = torch.arange(nt)
    active_ids = torch.nonzero(((coords[:, None] - coords[None, :]).abs() <= 7).reshape(-1), as_tuple=False).squeeze(-1)
    slot_cpu, blk_cpu = build_sparse_tile_tables(active_ids, nt=nt)
    active_gpu = active_ids.to(device=device)
    sp_res = SparseResidualTiles(
        codes=rc_full.index_select(0, active_gpu).contiguous(),
        scales=rs_full.index_select(0, active_gpu).contiguous(),
        slot_map=slot_cpu.to(device=device),
        blk_has_res=blk_cpu.to(device=device),
        k_active=int(active_ids.numel()),
        nt=nt,
    )
    p_u2_res = PackedBlockBias(u2_base, sp_res)
    for mode_name, tf32_flag in (("ieee", False), ("tf32", True)):
        row_ms: dict[str, float] = {}
        calls = (
            ("flash_bf16", lambda tf=tf32_flag: flash_attention(
                q_d, k_d, v_d, bias=b_d[None], key_mask=m_d, scale=1.0,
                mask_mode="additive", backend="triton", allow_tf32=tf,
            )),
            ("packed_int4", lambda tf=tf32_flag: packed_bias_attention(
                q_d, k_d, v_d, p_i4, key_mask=m_d, scale=1.0,
                mask_mode="additive", backend="triton", allow_tf32=tf, rows=1,
            )),
            ("packed_u2max", lambda tf=tf32_flag: packed_bias_attention(
                q_d, k_d, v_d, p_u2, key_mask=m_d, scale=1.0,
                mask_mode="additive", backend="triton", allow_tf32=tf, rows=1,
            )),
            ("packed_u2max_res12", lambda tf=tf32_flag: packed_bias_attention(
                q_d, k_d, v_d, p_u2_res, key_mask=m_d, scale=1.0,
                mask_mode="additive", backend="triton", allow_tf32=tf, rows=1,
            )),
        )
        for kname, fn in calls:
            for _ in range(3):
                fn()
            torch.cuda.synchronize(device)
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            samples_ms: list[float] = []
            for _ in range(9):
                ev0.record()
                fn()
                ev1.record()
                torch.cuda.synchronize(device)
                samples_ms.append(float(ev0.elapsed_time(ev1)))
            samples_ms.sort()
            row_ms[kname] = round(samples_ms[len(samples_ms) // 2], 3)
        kernel_diag[mode_name] = row_ms
        print(
            f"[verify_packed_diffusion kernel_diag {mode_name}] "
            f"flash_bf16={row_ms['flash_bf16']}ms packed_int4={row_ms['packed_int4']}ms "
            f"packed_u2max={row_ms['packed_u2max']}ms packed_u2max_res12={row_ms['packed_u2max_res12']}ms",
            flush=True,
        )
    return kernel_diag


def _run_session_diag(device: torch.device) -> dict:
    """Profile CPU index_select thread scaling + 24-block PackedLogitSession step latency on N=2048."""
    n, h, nt, num_blocks = 2048, 16, 128, 24
    coords = torch.arange(nt)
    active_ids = torch.nonzero(((coords[:, None] - coords[None, :]).abs() <= 7).reshape(-1), as_tuple=False).squeeze(-1)
    k_act = int(active_ids.numel())
    host_c = torch.randint(0, 255, (nt * nt, h, 16, 8), dtype=torch.uint8)
    host_s = torch.randn((nt * nt, h, 16), dtype=torch.float16)
    pin_c = HostTensor(k_act * h * 16 * 8, torch.uint8, pin=True)
    pin_s = HostTensor(k_act * h * 16, torch.float16, pin=True)
    saved_threads = torch.get_num_threads()
    gather_by_threads: dict[str, float] = {}
    try:
        pc_v = pin_c.data.view(k_act, h, 16, 8)
        ps_v = pin_s.data.view(k_act, h, 16)
        for n_thr in (1, 4, 8, 16, saved_threads):
            key = str(n_thr)
            if key in gather_by_threads:
                continue
            torch.set_num_threads(n_thr)
            for _ in range(3):
                torch.index_select(host_c, 0, active_ids, out=pc_v)
                torch.index_select(host_s, 0, active_ids, out=ps_v)
            ts = []
            for _ in range(11):
                t0 = time.perf_counter()
                torch.index_select(host_c, 0, active_ids, out=pc_v)
                torch.index_select(host_s, 0, active_ids, out=ps_v)
                ts.append((time.perf_counter() - t0) * 1000.0)
            ts.sort()
            gather_by_threads[key] = round(ts[len(ts) // 2], 3)
    finally:
        torch.set_num_threads(saved_threads)
        pin_c.close()
        pin_s.close()

    # Time 3D contact selection on realistic folded-like centroids + 24-block PackedLogitSession step.
    t_3d_list = []
    pos_c = torch.cumsum(torch.randn((n, 3), device=device) * 1.5, dim=0)
    vmask = torch.arange(n, device=device) < 1872
    for _ in range(7):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        ids = compute_3d_contact_tiles(pos_c, vmask, r_cut=12.0)
        build_sparse_tile_tables(ids, nt=nt)
        t_3d_list.append((time.perf_counter() - t0) * 1000.0)
    t_3d_list.sort()
    t_3d_ms = round(t_3d_list[len(t_3d_list) // 2], 3)

    q_d = torch.randn((1, h, n, 48), device=device, dtype=torch.float32)
    k_d = torch.randn((1, h, n, 48), device=device, dtype=torch.float32)
    v_d = torch.randn((1, h, n, 48), device=device, dtype=torch.float32)
    b_d = torch.randn((h, n, n), device=device, dtype=torch.bfloat16)
    m_d = vmask[None]
    u2_one, _, _ = pack_u2max_and_residuals(b_d, valid_k=vmask, backend="triton")
    cache = PackedLogitCache(
        num_blocks, h, n, "u2max-3d", device,
        bases=[u2_one for _ in range(num_blocks)],
        host_res_codes=[host_c for _ in range(num_blocks)],
        host_res_scales=[host_s for _ in range(num_blocks)],
    )
    sess = PackedLogitSession(cache)
    sess.update_centroids(pos_c, vmask, slot=0)
    try:
        for _ in range(2):
            for pb in sess.blocks_for_step(8.0, slot=0):
                packed_bias_attention(
                    q_d, k_d, v_d, pb, key_mask=m_d, scale=1.0,
                    mask_mode="additive", backend="triton", allow_tf32=True, rows=1,
                )
        torch.cuda.synchronize(device)
        step_ms = []
        for _ in range(7):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for pb in sess.blocks_for_step(8.0, slot=0):
                packed_bias_attention(
                    q_d, k_d, v_d, pb, key_mask=m_d, scale=1.0,
                    mask_mode="additive", backend="triton", allow_tf32=True, rows=1,
                )
            torch.cuda.synchronize(device)
            step_ms.append((time.perf_counter() - t0) * 1000.0)
        step_ms.sort()
        pipe_24blk_ms = round(step_ms[len(step_ms) // 2], 3)
    finally:
        sess.close()
        cache.close()

    diag = {
        "k_active_diag": k_act,
        "cpu_gather_ms_by_threads": gather_by_threads,
        "select_3d_ms": t_3d_ms,
        "session_24blk_ms": pipe_24blk_ms,
        "per_blk_effective_ms": round(pipe_24blk_ms / num_blocks, 3),
    }
    print(f"[verify_packed_diffusion session_diag] {diag}", flush=True)
    return diag


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("run", "diag", "dry-run"), default="run")
    ap.add_argument("--data", type=Path, default=Path("/mnt/fuse4_data/tae"))
    ap.add_argument("--weights", type=Path, default=Path("/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst"))
    ap.add_argument("--monlib", type=Path, default=Path("/mnt/fuse4_data/tae/runs/output/bf16_pair_016_geometry/monomers"))
    ap.add_argument("--monlib-sha256", default="5d8548eb9ad8d57650044c1a2b907ba918d87b06b0b75fb9de37cd24bd4c8e9c")
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--target", type=str, default="L1")
    ap.add_argument("--arms", type=str, default=":".join(ARMS))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--matmul-precision", choices=("high", "highest"), default="high")
    ap.add_argument("--num-recycles", type=int, default=10)
    ap.add_argument("--num-samples", type=int, default=5)
    ap.add_argument("--num-steps", type=int, default=200)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/verify_packed_diffusion"))
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args(argv)

    arm_list = [x.strip() for x in args.arms.replace(",", ":").split(":") if x.strip()]
    for name in arm_list:
        _arm_kwargs(name)

    commit, dirty = _repo_clean_state()
    if args.mode == "dry-run":
        print(f"[verify_packed_diffusion dry-run] commit={commit} target={args.target} arms={arm_list}")
        return 0

    device = torch.device("cuda")
    torch.set_float32_matmul_precision(args.matmul_precision)
    thr_info = configure_and_verify_cpu_threads(None)
    cpu_info = read_cpu_info()
    gpu_info = read_gpu_hw_state()
    tid = args.target
    spec = TARGET_SPECS[tid]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    # Paired kernel microbenchmark on L1 diffusion attention shape (B=1, H=16, N=2048, D=48, FP32)
    # under both IEEE (allow_tf32=False) and TF32 (allow_tf32=True) to guard against register spills.
    kernel_diag = _run_kernel_diag(device)
    session_diag = _run_session_diag(device)
    torch.cuda.empty_cache()
    if args.mode == "diag":
        args.out_json.write_text(
            json.dumps(
                {
                    "check": "verify_packed_diffusion_diag",
                    "commit": commit,
                    "unclean": dirty,
                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                    "cpu_info": cpu_info,
                    "gpu_hw_state": gpu_info,
                    "thread_audit": thr_info,
                    "matmul_precision": args.matmul_precision,
                    "kernel_diag_ms": kernel_diag,
                    "session_diag": session_diag,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return 0

    print(
        f"[verify_packed_diffusion] loading AF3 weights on {gpu_info.get('gpu_name')} "
        f"(matmul_precision={args.matmul_precision}) ...",
        flush=True,
    )
    params = load_official_params(args.weights).to(device=device)
    model = Model(
        params,
        config=OfficialAF3Config(),
        policy=PrecisionPolicy("official"),
        fast_policy=FastPolicy(dtype=torch.bfloat16, backend="triton"),
    )

    batch_path = args.data / spec["bundle"] / spec["batch_tpl"].format(seed=args.seed)
    raw_payload = load_af3_batch(batch_path)
    padded_arrays, bucket, run_b, draws = padded_batch(raw_payload["batch"])
    batch = batch_from_arrays(padded_arrays, device=device)
    seq_mask = batch["seq_mask"].to(torch.bool)
    n_valid = int(seq_mask.sum().item())

    torch.cuda.synchronize(device)
    t_trunk0 = time.perf_counter()
    gathers = model.atom_gathers(batch)
    g = torch.Generator(device=device).manual_seed(args.seed)
    embeddings = model.run_trunk(batch, num_recycles=args.num_recycles, generator=g, gathers=gathers)
    rng_after_trunk = g.get_state().clone()
    distogram = model.distogram_head(batch, embeddings, return_distogram=False)
    torch.cuda.synchronize(device)
    trunk_s = round(time.perf_counter() - t_trunk0, 2)
    print(f"[verify_packed_diffusion {tid}] trunk N={n_valid} bucket={int(seq_mask.shape[0])} in {trunk_s}s", flush=True)

    payload: dict = {
        "check": "verify_packed_diffusion_L1",
        "commit": commit,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cpu_info": cpu_info,
        "gpu_hw_state": gpu_info,
        "thread_audit": thr_info,
        "target": tid,
        "matmul_precision": args.matmul_precision,
        "kernel_diag_ms": kernel_diag,
        "session_diag": session_diag,
        "n_valid": n_valid,
        "bucket": int(seq_mask.shape[0]),
        "trunk_s": trunk_s,
        "arms": {},
    }

    for arm_name in arm_list:
        print(f"=== arm={arm_name} ===", flush=True)
        outputs, metrics = _run_real_arm(
            model,
            batch,
            embeddings=embeddings,
            distogram=distogram,
            gathers=gathers,
            rng_after_trunk=rng_after_trunk,
            draws=draws,
            num_samples=args.num_samples,
            num_steps=args.num_steps,
            arm_name=arm_name,
        )
        scored = _score_arm_outputs(
            outputs=outputs,
            model=model,
            tid=tid,
            spec=spec,
            arm_name=arm_name,
            bucket=bucket,
            run_bucket=run_b,
            seed=args.seed,
            features_sha256=raw_payload.get("features_sha256"),
            diff_and_heads_s=metrics["diff_and_heads_s"],
            out_dir=args.out_dir,
            repo=args.repo,
            data=args.data,
            monlib=args.monlib,
            monlib_sha=args.monlib_sha256,
        )
        del outputs
        gc.collect()
        torch.cuda.empty_cache()

        rec = {**metrics, **scored}
        payload["arms"][arm_name] = rec
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        geom = rec.get("geometry") or {}
        print(
            f"  [DONE] {arm_name}: static={rec['static_build_s']}s diff={rec['diffusion_total_s']}s "
            f"diffPeak={rec['diff_peak_allocated_gib']}/{rec['diff_peak_reserved_gib']}GiB "
            f"headsPeak={rec['heads_peak_allocated_gib']}/{rec['heads_peak_reserved_gib']}GiB "
            f"closed={rec['packed_closed_after_diffusion']} "
            f"topTM={rec['top_tm_score']} mTM={rec['mean_tm_score']} mLDDT={rec['mean_lddt']} "
            f"conf={rec['top_ranking_score']} "
            f"geom={geom.get('mean_clashes')}/{geom.get('max_bond_outliers')}/{geom.get('max_angle_outliers')}",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
