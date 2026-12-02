"""Gate 56: Real End-to-End Whole-Diffusion 200-Step DecDEC PoC on AlphaFold 3 (+ Trunk p1..p8 MXFP8 Check).

Moves our Diffusion split-mantissa + 3D-contact residual architecture from emulated accuracy
(Gates 51-52) and synthetic kernel timing (Gate 54/54b) to **REAL END-TO-END EXECUTION INSIDE
ALPHAFOLD 3** (zero ``src/`` edits):

  - Wires Gate 54b's real bit-packed ``PackedInt4Bias`` (4.5 b/entry, 0% PCIe) and
    ``PackedU2MaxBias`` (3.0 b/entry) + real host ``PackedSparseResidualHost`` (16x16 packed
    4-bit tiles) + real CPU 3D centroid indexing (``r_cut=12 A``, ``t_hat <= 16 A``) + real
    double-buffered pinned CPU gather & async CUDA ``copy_stream`` DMA + real fused Triton
    ``decdec_diffusion_attention_v2(..., rows=1)`` directly into AF3's 24-block x 200-step
    ``diffusion_transformer``.
  - Frees the dense ``[24, 16, N, N]`` BF16 logits off GPU before timing each packed arm so
    ``torch.cuda.max_memory_allocated()`` measures the TRUE end-to-end GPU VRAM savings.
  - Evaluates paired whole-model Level-3 accuracy (US-align TM-score, OpenStructure lDDT,
    pinned CCP4 clashes / bond / angle outliers), real diffusion wall-clock time, and real
    allocated/reserved GPU memory peaks against ``control_bf16_resident`` on identical trunk
    outputs and RNG draws.
  - Optionally runs ``z_mxfp8_p1_8_no_ef_blk`` (Trunk passes p1..p8 block-cadence MXFP8 with
    ZERO CPU error-feedback + p9..p10 clean BF16 polish) to test whether 2 clean BF16 passes
    preserve full ``rank_conf`` alongside 0/0 covalent geometry.
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

    if not any(name in os.environ for name in VARIABLES):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import contextlib  # noqa: E402
import dataclasses  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

_BENCH_RUN_DIR = str(Path(__file__).resolve().parents[1] / "run")
if _BENCH_RUN_DIR not in sys.path:
    sys.path.insert(0, _BENCH_RUN_DIR)

from official_model import load_batch as load_af3_batch  # noqa: E402
from official_model import output_arrays, padded_batch, save_outputs  # noqa: E402

from benchmarks.accuracy import gate51_mx_decdec_diff_probe as g51  # noqa: E402
from benchmarks.accuracy import gate52_split_mantissa_probe as g52  # noqa: E402
from benchmarks.accuracy.gate45_level3_folds import (  # noqa: E402
    Gate45Arm,
    _fold_and_score_arm,
)
from benchmarks.accuracy.gate50_full_blackwell_mx_probe import TARGET_SPECS  # noqa: E402
from benchmarks.accuracy.pair_outlier_precision_probe import _repo_clean_state  # noqa: E402
from benchmarks.kernels.gate53_cpu_gpu_coexec_probe import (  # noqa: E402
    configure_and_verify_cpu_threads,
    read_cpu_info,
    read_gpu_hw_state,
)
from benchmarks.kernels.gate54_decdec_diff_attn import (  # noqa: E402
    BLOCK_K,
    BLOCK_Q,
    GIB,
    TILE_SIZE,
    PackedInt4Bias,
    PackedSparseResidualHost,
    PackedU2MaxBias,
    SparseResidualGPU,
    build_sparse_residual_tables_cpu,
    pack_int4_1x32,
    pack_sparse_residual_16x16_host,
    pack_u2_max_1x32,
    unpack_u2_max_1x32,
)
from benchmarks.kernels.gate54b_decdec_v2_kernel import decdec_diffusion_attention_v2  # noqa: E402
from benchmarks.kernels.triattn_mp_fold_check import (  # noqa: E402
    _read_accuracy_csv,
    _run_cmd,
    _score_geometry_rows,
)
from src.kernels.constants import ADDITIVE_MASK_VALUE  # noqa: E402
from src.models.af3 import OfficialAF3Config, PrecisionPolicy, load_official_params  # noqa: E402
from src.models.af3 import blocks as af3_blocks  # noqa: E402
from src.models.af3 import diffusion as af3_diffusion  # noqa: E402
from src.models.af3.features import batch_from_arrays  # noqa: E402
from src.models.af3.model import Model  # noqa: E402
from src.ops import attention as attention_ops  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402

MIB = float(1024**2)

ARMS = (
    "control_bf16_resident",
    "real_v2_int4_tf32",
    "real_v2_u2max_3d_tf32",
    "real_v2_int4_bf16qkv",
    "real_v2_u2max_3d_bf16qkv",
)


def build_real_packed_diffusion_cache(
    dense_superblocks_cpu: list[torch.Tensor],
    seq_mask_gpu: torch.Tensor,
    *,
    mode: str,
    device: torch.device,
) -> dict:
    """Pack AF3's 24 diffusion pair-logit blocks into REAL bit-packed GPU bases (+ host 16x16 residual)."""
    t0 = time.perf_counter()
    bases: list[PackedInt4Bias | PackedU2MaxBias] = []
    host_res_list: list[PackedSparseResidualHost] | None = [] if mode == "u2max_3d" else None
    gpu_bytes = 0
    host_bytes = 0
    vk = seq_mask_gpu.to(device=device, dtype=torch.bool)

    for sb in dense_superblocks_cpu:
        for b_idx in range(sb.shape[0]):
            blk = sb[b_idx].to(device=device, dtype=torch.bfloat16)
            if mode == "int4":
                pb = pack_int4_1x32(blk, valid_k=vk)
                bases.append(pb)
                gpu_bytes += pb.nbytes
            elif mode == "u2max_3d":
                pb_u2 = pack_u2_max_1x32(blk, valid_k=vk)
                bases.append(pb_u2)
                gpu_bytes += pb_u2.nbytes
                res_exact = blk.float() - unpack_u2_max_1x32(pb_u2)
                hr = pack_sparse_residual_16x16_host(res_exact, valid_k=vk)
                assert host_res_list is not None
                host_res_list.append(hr)
                host_bytes += int(hr.codes.nbytes + hr.scales.nbytes)
                del res_exact
            else:
                raise ValueError(f"unsupported pack mode {mode!r}")
            del blk
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    pack_s = time.perf_counter() - t0
    return {
        "bases": bases,
        "host_res": host_res_list,
        "gpu_bytes": gpu_bytes,
        "host_bytes": host_bytes,
        "pack_s": round(pack_s, 3),
    }


@contextlib.contextmanager
def patch_real_decdec_diffusion(
    *,
    arm_name: str,
    static_override: af3_diffusion.DiffusionStatic,
    packed_cache: dict | None,
    seq_mask: torch.Tensor,
    num_samples: int,
    sigma_cut: float = 16.0,
    r_cut: float = 12.0,
    bf16_qkv: bool = False,
    backend: str = "triton",
    telemetry: dict,
):
    """Patch AF3's real diffusion loop to execute Gate 54b's real fused Triton v2_r1 kernels.

    Zero edits to ``src/``. For ``u2max_3d`` arms, runs real 3D token centroids on live denoised
    coordinates, real CPU ``torch.index_select`` tile gather into double-buffered pinned slabs,
    and async CUDA ``copy_stream`` H2D DMA overlapped with real GPU attention across all 24 blocks.
    """
    orig_static = af3_diffusion.diffusion_static
    orig_head = af3_diffusion.diffusion_head
    orig_dtrans = af3_diffusion.diffusion_transformer
    orig_flash_self = attention_ops.flash_self_attention

    n = int(seq_mask.shape[0])
    nt = math.ceil(n / TILE_SIZE)
    nq_b = math.ceil(n / BLOCK_Q)
    nk_b = math.ceil(n / BLOCK_K)
    device = seq_mask.device
    use_cuda = device.type == "cuda"
    seq_mask_bool = seq_mask.to(dtype=torch.bool)
    v2 = seq_mask_bool[:, None] & seq_mask_bool[None, :]
    vt_grid = g51.valid_tile_grid(v2, TILE_SIZE)
    n_valid_tiles = int(vt_grid.sum().item())

    is_u2_3d = packed_cache is not None and packed_cache["host_res"] is not None
    copy_stream = torch.cuda.Stream(device=device) if (use_cuda and is_u2_3d) else None

    stage_bufs: dict[str, object] = {
        "cap": 0,
        "pin_codes": None,
        "pin_scales": None,
        "gpu_codes": None,
        "gpu_scales": None,
        "pin_slot": torch.empty((nt, nt), dtype=torch.int32, pin_memory=use_cuda) if is_u2_3d else None,
        "pin_blk": torch.empty((nq_b, nk_b), dtype=torch.uint8, pin_memory=use_cuda) if is_u2_3d else None,
        "gpu_slot": torch.empty((nt, nt), dtype=torch.int32, device=device) if is_u2_3d else None,
        "gpu_blk": torch.empty((nq_b, nk_b), dtype=torch.uint8, device=device) if is_u2_3d else None,
    }

    def _ensure_slab_capacity(k_need: int, num_head: int) -> None:
        k_alloc = max(k_need, 1)
        if int(stage_bufs["cap"]) >= k_alloc:
            return
        new_cap = max(k_alloc, int(k_alloc * 1.25) + 64)
        stage_bufs["cap"] = new_cap
        stage_bufs["pin_codes"] = [
            torch.empty((new_cap, num_head, TILE_SIZE, TILE_SIZE // 2), dtype=torch.uint8, pin_memory=use_cuda)
            for _ in range(2)
        ]
        stage_bufs["pin_scales"] = [
            torch.empty((new_cap, num_head, TILE_SIZE), dtype=torch.float16, pin_memory=use_cuda)
            for _ in range(2)
        ]
        stage_bufs["gpu_codes"] = [
            torch.empty((new_cap, num_head, TILE_SIZE, TILE_SIZE // 2), dtype=torch.uint8, device=device)
            for _ in range(2)
        ]
        stage_bufs["gpu_scales"] = [
            torch.empty((new_cap, num_head, TILE_SIZE), dtype=torch.float16, device=device)
            for _ in range(2)
        ]

    state: dict[str, object] = {
        "call_idx": 0,
        "prev_centroids": {},
        "tok_valid": None,
        "active_idx_cpu": None,
        "current_base": None,
        "current_sparse": None,
    }
    high_sigma_calls = 0
    low_sigma_calls = 0
    low_sigma_tile_fracs: list[float] = []
    max_active_tiles = 0

    def _wrapped_static(*args, **kwargs):
        return static_override

    def _wrapped_head(p, positions_noisy, noise_level, batch, embeddings, *args, **kwargs):
        nonlocal high_sigma_calls, low_sigma_calls, max_active_tiles
        sigma = float(noise_level.item()) if isinstance(noise_level, torch.Tensor) else float(noise_level)
        cidx = int(state["call_idx"])
        state["call_idx"] = cidx + 1
        slot = 0 if positions_noisy.ndim == 4 else (cidx % max(1, num_samples))

        if packed_cache is None:
            return orig_head(p, positions_noisy, noise_level, batch, embeddings, *args, **kwargs)

        if not is_u2_3d or sigma > sigma_cut:
            high_sigma_calls += 1
            state["active_idx_cpu"] = None
        else:
            low_sigma_calls += 1
            prev_map: dict[int, torch.Tensor] = state["prev_centroids"]  # type: ignore[assignment]
            if slot in prev_map and state["tok_valid"] is not None:
                centroids = prev_map[slot]
                tok_valid = state["tok_valid"]
            else:
                centroids, tok_valid = g51.token_centroids_3d(
                    positions_noisy, batch["pred_dense_atom_mask"], seq_mask_bool
                )
                state["tok_valid"] = tok_valid
            tmask = g51.compute_3d_contact_tile_mask(centroids, tok_valid, r_cut=r_cut, tile_size=TILE_SIZE)
            active_grid = tmask & vt_grid
            k_act = int(active_grid.sum().item())
            low_sigma_tile_fracs.append(float(k_act) / max(1, n_valid_tiles))
            max_active_tiles = max(max_active_tiles, k_act)
            active_idx_cpu = torch.nonzero(active_grid.reshape(-1), as_tuple=False).squeeze(-1).to(device="cpu", dtype=torch.long)
            state["active_idx_cpu"] = active_idx_cpu

        denoised = orig_head(p, positions_noisy, noise_level, batch, embeddings, *args, **kwargs)
        if is_u2_3d:
            c_den, tv = g51.token_centroids_3d(denoised, batch["pred_dense_atom_mask"], seq_mask_bool)
            prev_map = state["prev_centroids"]  # type: ignore[assignment]
            prev_map[slot] = c_den.detach()
            state["tok_valid"] = tv
        state["active_idx_cpu"] = None
        return denoised

    def _wrapped_flash_self(q, k, v, mask, pair_logits, attn_backend: str, *, mask_mode: str,
                            bias_rows=None, query_band_rows: int | None = None):
        cur_base = state["current_base"]
        if cur_base is None:
            return orig_flash_self(
                q, k, v, mask, pair_logits, attn_backend, mask_mode=mask_mode,
                bias_rows=bias_rows, query_band_rows=query_band_rows,
            )
        cur_sparse = state["current_sparse"]
        lead, tokens, heads = q.shape[:-3], q.shape[-3], q.shape[-2]
        out_dtype = v.dtype
        to_bhtd = lambda t: t.reshape(-1, tokens, heads, t.shape[-1]).permute(0, 2, 1, 3)  # noqa: E731
        if bf16_qkv:
            qh = to_bhtd(q.to(torch.bfloat16))
            kh = to_bhtd(k.to(torch.bfloat16))
            vh = to_bhtd(v.to(torch.bfloat16))
        else:
            qh = to_bhtd(q.float())
            kh = to_bhtd(k.float())
            vh = to_bhtd(v.float())
        batch_sz = qh.shape[0]
        key_mask = (mask != 0).reshape(-1, tokens).expand(batch_sz, tokens).contiguous()
        # blocks.self_attention already multiplied q by key_dim ** (-0.5), so scale=1.0!
        out_bhtd = decdec_diffusion_attention_v2(
            qh, kh, vh, cur_base,
            sparse_res=cur_sparse,
            key_mask=key_mask,
            scale=1.0,
            mask_value=ADDITIVE_MASK_VALUE,
            rows=1,
            backend=backend,
        )
        return out_bhtd.permute(0, 2, 1, 3).reshape(*lead, tokens, heads * vh.shape[-1]).to(out_dtype)

    def _wrapped_dtrans(p, act, mask, single_cond, pair_cond, **kwargs):
        if packed_cache is None:
            return orig_dtrans(p, act, mask, single_cond, pair_cond, **kwargs)
        num_blocks = int(kwargs.get("num_blocks", 24))
        super_block_size = int(kwargs.get("super_block_size", 4))
        num_head = int(kwargs.get("num_head", 16))
        num_intermediate_factor = int(kwargs.get("num_intermediate_factor", 2))
        attn_backend = kwargs.get("attention_backend")
        name = p.scope.rsplit("/", 1)[-1]
        bases = packed_cache["bases"]
        host_res_list = packed_cache["host_res"]
        active_idx_cpu: torch.Tensor | None = state["active_idx_cpu"]  # type: ignore[assignment]
        use_sparse = is_u2_3d and active_idx_cpu is not None and int(active_idx_cpu.numel()) > 0

        if not use_sparse:
            for blk_idx in range(num_blocks):
                sb, b_in = divmod(blk_idx, super_block_size)
                layer = p.child("__layer_stack_with_per_layer/__layer_stack_with_per_layer", layer=(sb, b_in))
                state["current_base"] = bases[blk_idx]
                state["current_sparse"] = None
                try:
                    act = act + af3_blocks.self_attention(
                        layer, act, mask, None, num_head=num_head, single_cond=single_cond,
                        name=name, attention_backend=attn_backend,
                    )
                finally:
                    state["current_base"] = None
                    state["current_sparse"] = None
                act = act + af3_blocks.transition_block(layer, act, num_intermediate_factor, single_cond, name=name)
            return act

        # Real 3-way pipelined execution over all 24 blocks for low-sigma steps!
        assert host_res_list is not None and active_idx_cpu is not None
        k_act = int(active_idx_cpu.numel())
        _ensure_slab_capacity(k_act, num_head)
        pin_codes_pair: list[torch.Tensor] = stage_bufs["pin_codes"]  # type: ignore[assignment]
        pin_scales_pair: list[torch.Tensor] = stage_bufs["pin_scales"]  # type: ignore[assignment]
        gpu_codes_pair: list[torch.Tensor] = stage_bufs["gpu_codes"]  # type: ignore[assignment]
        gpu_scales_pair: list[torch.Tensor] = stage_bufs["gpu_scales"]  # type: ignore[assignment]
        pin_slot: torch.Tensor = stage_bufs["pin_slot"]  # type: ignore[assignment]
        pin_blk: torch.Tensor = stage_bufs["pin_blk"]  # type: ignore[assignment]
        gpu_slot: torch.Tensor = stage_bufs["gpu_slot"]  # type: ignore[assignment]
        gpu_blk: torch.Tensor = stage_bufs["gpu_blk"]  # type: ignore[assignment]

        slot_cpu, blk_cpu = build_sparse_residual_tables_cpu(active_idx_cpu, nt=nt, n=n)
        pin_slot.copy_(slot_cpu)
        pin_blk.copy_(blk_cpu)

        if use_cuda and copy_stream is not None:
            compute_stream = torch.cuda.current_stream(device)
            with torch.cuda.stream(copy_stream):
                gpu_slot.copy_(pin_slot, non_blocking=True)
                gpu_blk.copy_(pin_blk, non_blocking=True)
            copy_done = [torch.cuda.Event(), torch.cuda.Event()]
            pin_free = [torch.cuda.Event(), torch.cuda.Event()]
            gpu_free = [torch.cuda.Event(), torch.cuda.Event()]
            for s_id in (0, 1):
                pin_free[s_id].record(copy_stream)
                gpu_free[s_id].record(compute_stream)

            def _stage(blk_i: int, slot_id: int) -> None:
                hr = host_res_list[blk_i]
                pin_free[slot_id].synchronize()
                torch.index_select(hr.codes, 0, active_idx_cpu, out=pin_codes_pair[slot_id][:k_act])
                torch.index_select(hr.scales, 0, active_idx_cpu, out=pin_scales_pair[slot_id][:k_act])
                with torch.cuda.stream(copy_stream):
                    copy_stream.wait_event(gpu_free[slot_id])
                    gpu_codes_pair[slot_id][:k_act].copy_(pin_codes_pair[slot_id][:k_act], non_blocking=True)
                    gpu_scales_pair[slot_id][:k_act].copy_(pin_scales_pair[slot_id][:k_act], non_blocking=True)
                    pin_free[slot_id].record(copy_stream)
                    copy_done[slot_id].record(copy_stream)

            _stage(0, 0)
            for blk_idx in range(num_blocks):
                cur = blk_idx & 1
                nxt = cur ^ 1
                compute_stream.wait_event(copy_done[cur])
                sp_gpu = SparseResidualGPU(
                    codes_slab=gpu_codes_pair[cur][:k_act],
                    scales_slab=gpu_scales_pair[cur][:k_act],
                    slot_map=gpu_slot,
                    blk_has_res=gpu_blk,
                    k_active=k_act,
                    nt=nt,
                )
                sb, b_in = divmod(blk_idx, super_block_size)
                layer = p.child("__layer_stack_with_per_layer/__layer_stack_with_per_layer", layer=(sb, b_in))
                state["current_base"] = bases[blk_idx]
                state["current_sparse"] = sp_gpu
                try:
                    act = act + af3_blocks.self_attention(
                        layer, act, mask, None, num_head=num_head, single_cond=single_cond,
                        name=name, attention_backend=attn_backend,
                    )
                finally:
                    state["current_base"] = None
                    state["current_sparse"] = None
                gpu_free[cur].record(compute_stream)
                if blk_idx + 1 < num_blocks:
                    _stage(blk_idx + 1, nxt)
                act = act + af3_blocks.transition_block(layer, act, num_intermediate_factor, single_cond, name=name)
            return act

        # CPU fallback path for local unit tests
        gpu_slot.copy_(pin_slot)
        gpu_blk.copy_(pin_blk)
        for blk_idx in range(num_blocks):
            hr = host_res_list[blk_idx]
            torch.index_select(hr.codes, 0, active_idx_cpu, out=gpu_codes_pair[0][:k_act])
            torch.index_select(hr.scales, 0, active_idx_cpu, out=gpu_scales_pair[0][:k_act])
            sp_cpu = SparseResidualGPU(
                codes_slab=gpu_codes_pair[0][:k_act],
                scales_slab=gpu_scales_pair[0][:k_act],
                slot_map=gpu_slot,
                blk_has_res=gpu_blk,
                k_active=k_act,
                nt=nt,
            )
            sb, b_in = divmod(blk_idx, super_block_size)
            layer = p.child("__layer_stack_with_per_layer/__layer_stack_with_per_layer", layer=(sb, b_in))
            state["current_base"] = bases[blk_idx]
            state["current_sparse"] = sp_cpu
            try:
                act = act + af3_blocks.self_attention(
                    layer, act, mask, None, num_head=num_head, single_cond=single_cond,
                    name=name, attention_backend=attn_backend,
                )
            finally:
                state["current_base"] = None
                state["current_sparse"] = None
            act = act + af3_blocks.transition_block(layer, act, num_intermediate_factor, single_cond, name=name)
        return act

    af3_diffusion.diffusion_static = _wrapped_static  # type: ignore[assignment]
    af3_diffusion.diffusion_head = _wrapped_head  # type: ignore[assignment]
    af3_diffusion.diffusion_transformer = _wrapped_dtrans  # type: ignore[assignment]
    attention_ops.flash_self_attention = _wrapped_flash_self  # type: ignore[assignment]
    try:
        yield
    finally:
        af3_diffusion.diffusion_static = orig_static  # type: ignore[assignment]
        af3_diffusion.diffusion_head = orig_head  # type: ignore[assignment]
        af3_diffusion.diffusion_transformer = orig_dtrans  # type: ignore[assignment]
        attention_ops.flash_self_attention = orig_flash_self  # type: ignore[assignment]
        mean_lo = (sum(low_sigma_tile_fracs) / len(low_sigma_tile_fracs)) if low_sigma_tile_fracs else 0.0
        telemetry.update({
            "arm": arm_name,
            "high_sigma_calls": high_sigma_calls,
            "low_sigma_calls": low_sigma_calls,
            "mean_low_sigma_active_tile_frac": round(mean_lo, 5),
            "max_active_tiles": max_active_tiles,
            "slab_gpu_mib": round(
                2.0 * int(stage_bufs["cap"]) * 16 * TILE_SIZE * (TILE_SIZE // 2 + 2) / MIB, 2
            ) if is_u2_3d else 0.0,
        })


def _score_arm_outputs(
    *,
    outputs: dict,
    model: Model,
    tid: str,
    spec: dict[str, str],
    arm_name: str,
    bucket: int,
    run_bucket: int,
    seed: int,
    features_sha256: str | None,
    diff_and_heads_s: float,
    out_dir: Path,
    repo: Path,
    data: Path,
    monlib: Path | None,
    monlib_sha: str | None,
) -> dict:
    """Write mmCIF and run US-align / OST lDDT / pinned CCP4 geometry scoring (matching Gate 51)."""
    af3_repo = repo / "benchmarks-models/alphafold3"
    af3_py = af3_repo / ".venv/bin/python"
    usalign = data / "tools/USalign/USalign"
    bundle = data / spec["bundle"]
    fold_input = data / spec["fold_input"]
    targets_tsv = data / spec["targets_tsv"]

    arm_dir = out_dir / f"{tid}_seed{seed}" / arm_name
    prog_dir = arm_dir / "streamfold" / tid
    raw_dir = prog_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_npz = raw_dir / f"{spec['name']}_seed-{seed}_output.npz"

    arrays = output_arrays(outputs, run_bucket, bucket, model.params.identifier)
    save_outputs(out_npz, arrays)
    pos_key = "diffusion_samples/atom_positions"
    pos_finite = bool(np.isfinite(arrays[pos_key]).all()) if pos_key in arrays else True
    meta_sidecar = {
        "fold_input_sha256": hashlib.sha256(fold_input.read_bytes()).hexdigest(),
        "seed": seed,
        "bucket": bucket,
        "positions_finite": pos_finite,
        "arm": arm_name,
        "diff_and_heads_s": diff_and_heads_s,
    }
    if features_sha256:
        meta_sidecar["features_sha256"] = features_sha256
    out_npz.with_suffix(".json").write_text(json.dumps(meta_sidecar, indent=2) + "\n", encoding="utf-8")

    (prog_dir / "job.txt").write_text(f"slurm_job={os.environ.get('SLURM_JOB_ID', 'local')}\n", encoding="utf-8")
    cpu_env = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(af3_repo / "src"),
        "JAX_PLATFORMS": "cpu",
        "CUDA_VISIBLE_DEVICES": "",
    }
    _run_cmd(
        [
            str(af3_py), str(repo / "benchmarks/fuse/write_mmcif.py"),
            "--af3-repo", str(af3_repo), "--fold-input", str(fold_input),
            "--features", str(bundle), "--results", str(raw_dir),
            "--output-dir", str(prog_dir), "--seeds", str(seed),
        ],
        cwd=repo, env=cpu_env, log=arm_dir / "write.log",
    )
    acc_csv = arm_dir / "accuracy.csv"
    single_tsv = arm_dir / f"{tid}.tsv"
    matched_lines = [ln for ln in targets_tsv.read_text(encoding="utf-8").splitlines() if ln.split() and ln.split()[0] == tid]
    single_tsv.write_text("\n".join(matched_lines) + "\n", encoding="utf-8")
    _run_cmd(
        [
            str(af3_py), str(repo / "benchmarks/accuracy/score_structures.py"),
            "--root", str(arm_dir), "--targets", str(single_tsv),
            "--programs", "streamfold", "--residue-match", "align",
            "--reference-numbering", "label", "--usalign", str(usalign),
            "--csv", str(acc_csv), "--all-samples",
        ],
        cwd=repo, env=cpu_env, log=arm_dir / "score.log",
    )
    rows = _read_accuracy_csv(acc_csv)
    geom = None
    geom_error = None
    if monlib is not None and monlib.is_dir():
        try:
            geom = _score_geometry_rows(rows, repo=repo, data=data, monlib=monlib, monlib_sha=monlib_sha, out_dir=arm_dir)
        except RuntimeError as exc:
            lines = [ln for ln in str(exc).splitlines() if ln.strip()]
            geom_error = lines[-1] if lines else str(exc)

    top = next((r for r in rows if r["top_ranked"]), rows[0])
    geom_summary = None
    if geom:
        clashes = [geom[r["sample"]]["atom_pair_clashes"]["affected"] for r in rows]
        bonds = [geom[r["sample"]]["bond_distance_outliers"]["affected"] for r in rows]
        angles = [geom[r["sample"]]["bond_angle_outliers"]["affected"] for r in rows]
        geom_summary = {
            "mean_clashes": round(statistics.mean(clashes), 2),
            "max_clashes": max(clashes),
            "max_bond_outliers": max(bonds),
            "max_angle_outliers": max(angles),
            "per_sample": geom,
        }
    elif geom_error:
        geom_summary = {"skipped_reason": geom_error}

    return {
        "positions_finite": pos_finite,
        "top_tm_score": top["tm_score"],
        "mean_tm_score": round(statistics.mean(r["tm_score"] for r in rows), 5),
        "top_lddt": top["lddt"],
        "mean_lddt": round(statistics.mean(r["lddt"] for r in rows), 5),
        "top_ranking_score": top["ranking_score"],
        "top_sample": top["sample"],
        "samples": rows,
        "geometry": geom_summary,
    }


def make_trunk_p1_8_no_ef_arm() -> g52.Gate52TrunkArm:
    """Return Gate 52 Trunk arm for p1..p8 block-cadence MXFP8 without error-feedback + p9..p10 BF16 polish."""
    return g52.Gate52TrunkArm(
        name="z_mxfp8_p1_8_no_ef_blk",
        kind="z_split",
        z_fmt="mxfp8_e4m3_1x32",
        cadence="block",
        error_feedback=False,
        active_passes=tuple(range(1, 9)),
    )


def run_diffusion_then_heads_from_cache(
    model: Model,
    batch: dict,
    trunk_cache: dict,
    *,
    num_samples: int,
    num_steps: int,
    draws: dict,
    patch_ctx_factory,
    release_diffusion_cache,
) -> tuple[dict, dict[str, float]]:
    """Run diffusion (inside ``patch_ctx_factory()``), release diffusion caches, then run confidence heads.

    Measures diffusion-only and confidence-heads peak GPU memory separately so live diffusion logit
    caches are never left resident during ``confidence_heads``.
    """
    device = batch["seq_mask"].device
    g_arm = torch.Generator(device=device)
    g_arm.set_state(trunk_cache["rng_after_trunk"])
    emb_arm = dict(trunk_cache["embeddings"])
    sampling = {
        "num_samples": num_samples,
        "num_steps": num_steps,
        "cache_pair_logits": True,
        "cache_pair_cond": True,
        "cache_static": True,
        **draws,
    }
    if trunk_cache["gathers"] is not None:
        sampling.setdefault("gathers", trunk_cache["gathers"])
    if sampling.get("draws") is None and sampling.get("generator") is None:
        sampling["generator"] = g_arm

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t_diff0 = time.perf_counter()
    with patch_ctx_factory():
        samples = model.sample_diffusion(batch, emb_arm, **sampling)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    diffusion_s = round(time.perf_counter() - t_diff0, 2)
    diff_peak_alloc_gib = round(torch.cuda.max_memory_allocated(device) / GIB, 3) if device.type == "cuda" else 0.0
    diff_peak_res_gib = round(torch.cuda.max_memory_reserved(device) / GIB, 3) if device.type == "cuda" else 0.0

    # Release diffusion-only logit caches before confidence_heads so peak counters reflect true phase footprints.
    release_diffusion_cache()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    t_heads0 = time.perf_counter()
    confidence = model.confidence_heads(batch, emb_arm, samples["atom_positions"])
    output = {"diffusion_samples": samples, "distogram": trunk_cache["distogram"], **confidence}
    output.update(model.confidence_scores(batch, confidence))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    heads_s = round(time.perf_counter() - t_heads0, 2)
    heads_peak_alloc_gib = round(torch.cuda.max_memory_allocated(device) / GIB, 3) if device.type == "cuda" else 0.0
    heads_peak_res_gib = round(torch.cuda.max_memory_reserved(device) / GIB, 3) if device.type == "cuda" else 0.0

    metrics = {
        "diffusion_s": diffusion_s,
        "heads_s": heads_s,
        "diff_and_heads_s": round(diffusion_s + heads_s, 2),
        "diff_peak_allocated_gib": diff_peak_alloc_gib,
        "diff_peak_reserved_gib": diff_peak_res_gib,
        "heads_peak_allocated_gib": heads_peak_alloc_gib,
        "heads_peak_reserved_gib": heads_peak_res_gib,
        "peak_allocated_gib": max(diff_peak_alloc_gib, heads_peak_alloc_gib),
        "peak_reserved_gib": max(diff_peak_res_gib, heads_peak_res_gib),
    }
    return output, metrics


def prepare_arm_diffusion_cache(
    arm_name: str,
    dense_superblocks_cpu: list[torch.Tensor],
    static_no_logits: af3_diffusion.DiffusionStatic,
    seq_mask: torch.Tensor,
    *,
    device: torch.device,
) -> tuple[dict, float, float, bool]:
    """Build per-arm diffusion cache inside a sole-owner dict so clearing it frees all GPU tensors."""
    if arm_name == "control_bf16_resident":
        dense_gpu = [t.to(device=device, copy=True) for t in dense_superblocks_cpu]
        dense_bytes = sum(int(t.nbytes) for t in dense_gpu)
        holder = {
            "arm_static": dataclasses.replace(static_no_logits, token_pair_logits=dense_gpu),
            "packed_cache": None,
            "dense_gpu": dense_gpu,
        }
        return holder, round(dense_bytes / MIB, 2), 0.0, False

    mode = "int4" if "int4" in arm_name else "u2max_3d"
    bf16_qkv = "bf16qkv" in arm_name
    packed_cache = build_real_packed_diffusion_cache(
        dense_superblocks_cpu, seq_mask, mode=mode, device=device,
    )
    holder = {
        "arm_static": static_no_logits,
        "packed_cache": packed_cache,
        "dense_gpu": None,
    }
    return holder, round(packed_cache["gpu_bytes"] / MIB, 2), float(packed_cache["pack_s"]), bf16_qkv


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("run", "dry-run"), default="run")
    ap.add_argument("--data", type=Path, default=Path("/mnt/fuse4_data/tae"))
    ap.add_argument("--weights", type=Path, default=Path("/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst"))
    ap.add_argument("--monlib", type=Path, default=Path("/mnt/fuse4_data/tae/runs/output/bf16_pair_016_geometry/monomers"))
    ap.add_argument("--monlib-sha256", default="5d8548eb9ad8d57650044c1a2b907ba918d87b06b0b75fb9de37cd24bd4c8e9c")
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--target", type=str, default="L1")
    ap.add_argument("--arms", type=str, default=":".join(ARMS))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--num-recycles", type=int, default=10)
    ap.add_argument("--num-samples", type=int, default=5)
    ap.add_argument("--num-steps", type=int, default=200)
    ap.add_argument("--with-trunk-p1-8-no-ef", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/gate56"))
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args(argv)

    commit, dirty = _repo_clean_state()

    if args.mode == "dry-run":
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        g = torch.Generator().manual_seed(5600)
        dense_sb = [torch.randn((4, 4, 64, 64), generator=g, dtype=torch.bfloat16) * 2.0]
        seq_m = torch.ones((64,), dtype=torch.bool)
        c_i4 = build_real_packed_diffusion_cache(dense_sb, seq_m, mode="int4", device=torch.device("cpu"))
        c_u2 = build_real_packed_diffusion_cache(dense_sb, seq_m, mode="u2max_3d", device=torch.device("cpu"))
        payload = {
            "gate": "gate56_e2e_decdec_diffusion_poc",
            "mode": "dry-run",
            "commit": commit,
            "int4_gpu_bytes": c_i4["gpu_bytes"],
            "u2max_gpu_bytes": c_u2["gpu_bytes"],
            "u2max_host_bytes": c_u2["host_bytes"],
            "dense_bytes": dense_sb[0].nbytes,
        }
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[Gate 56 dry-run] ok i4={c_i4['gpu_bytes']}B u2={c_u2['gpu_bytes']}B dense={dense_sb[0].nbytes}B")
        return 0

    device = torch.device("cuda")
    thr_info = configure_and_verify_cpu_threads(None)
    cpu_info = read_cpu_info()
    gpu_info = read_gpu_hw_state()
    tid = args.target
    spec = TARGET_SPECS[tid]
    arm_list = [x.strip() for x in args.arms.replace(",", ":").split(":") if x.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    print(f"[Gate 56] loading AF3 weights on {gpu_info.get('gpu_name')} ...", flush=True)
    params = load_official_params(args.weights).to(device=device)
    fast_pol = FastPolicy(dtype=torch.bfloat16, backend="triton")
    model = Model(params, config=OfficialAF3Config(), policy=PrecisionPolicy("official"), fast_policy=fast_pol)
    base_ops = model.trunk_ops

    batch_path = args.data / spec["bundle"] / spec["batch_tpl"].format(seed=args.seed)
    raw_payload = load_af3_batch(batch_path)
    padded_arrays, bucket, run_b, draws = padded_batch(raw_payload["batch"])
    batch = batch_from_arrays(padded_arrays, device=device)
    seq_mask = batch["seq_mask"].to(torch.bool)
    valid_2d = seq_mask[:, None] & seq_mask[None, :]
    n_valid = int(seq_mask.sum().item())

    # 1. Run clean BF16 trunk + DiffusionStatic ONCE, move dense BF16 logits to CPU so packed arms measure true VRAM!
    torch.cuda.synchronize(device)
    t_trunk0 = time.perf_counter()
    trunk_cache = g51.run_cached_trunk_once(model, batch, num_recycles=args.num_recycles, seed=args.seed)
    torch.cuda.synchronize(device)
    trunk_s = round(time.perf_counter() - t_trunk0, 2)
    print(f"[Gate 56 {tid}] cached clean BF16 trunk (N={n_valid}, bucket={int(seq_mask.shape[0])}) in {trunk_s}s", flush=True)

    full_static = trunk_cache["static"]
    assert full_static.token_pair_logits is not None
    # Round reference logits to BF16 (matching --diffusion-cache bf16) and park backup on CPU
    dense_superblocks_cpu = [t.detach().to(device="cpu", dtype=torch.bfloat16) for t in full_static.token_pair_logits]
    dense_bf16_bytes = sum(int(t.nbytes) for t in dense_superblocks_cpu)
    # Use empty list [] (0 GPU bytes, not None) so diffusion_head's static check passes cleanly.
    static_no_logits = dataclasses.replace(full_static, token_pair_logits=[])
    trunk_cache["static"] = static_no_logits
    del full_static
    torch.cuda.empty_cache()

    payload: dict = {
        "gate": "gate56_e2e_decdec_diffusion_poc",
        "mode": "run",
        "commit": commit,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cpu_info": cpu_info,
        "gpu_hw_state": gpu_info,
        "thread_audit": thr_info,
        "target": tid,
        "n_valid": n_valid,
        "bucket": int(seq_mask.shape[0]),
        "trunk_s": trunk_s,
        "dense_bf16_cache_mib": round(dense_bf16_bytes / MIB, 2),
        "arms": {},
        "deltas_vs_control": {},
        "trunk_p1_8_no_ef_blk": None,
    }

    monlib = args.monlib if args.monlib.is_dir() else None
    ctrl_ref = None

    for arm_name in arm_list:
        gc.collect()
        torch.cuda.empty_cache()
        cache_holder, live_cache_mib, pack_s, bf16_qkv = prepare_arm_diffusion_cache(
            arm_name,
            dense_superblocks_cpu,
            static_no_logits,
            seq_mask,
            device=device,
        )

        telemetry: dict = {}

        def _make_patch():
            return patch_real_decdec_diffusion(
                arm_name=arm_name,
                static_override=cache_holder["arm_static"],
                packed_cache=cache_holder["packed_cache"],
                seq_mask=seq_mask,
                num_samples=args.num_samples,
                bf16_qkv=bf16_qkv,
                backend="triton",
                telemetry=telemetry,
            )

        def _release_cache():
            cache_holder.clear()

        outputs, phase_metrics = run_diffusion_then_heads_from_cache(
            model,
            batch,
            trunk_cache,
            num_samples=args.num_samples,
            num_steps=args.num_steps,
            draws=draws,
            patch_ctx_factory=_make_patch,
            release_diffusion_cache=_release_cache,
        )
        diff_and_heads_s = phase_metrics["diff_and_heads_s"]
        peak_alloc_gib = phase_metrics["peak_allocated_gib"]
        peak_res_gib = phase_metrics["peak_reserved_gib"]

        scores = _score_arm_outputs(
            outputs=outputs, model=model, tid=tid, spec=spec, arm_name=arm_name,
            bucket=bucket, run_bucket=run_b, seed=args.seed,
            features_sha256=raw_payload.get("features_sha256"),
            diff_and_heads_s=diff_and_heads_s,
            out_dir=args.out_dir, repo=args.repo, data=args.data,
            monlib=monlib, monlib_sha=args.monlib_sha256,
        )
        row = {
            "arm": arm_name,
            "pack_s": pack_s,
            "diffusion_s": phase_metrics["diffusion_s"],
            "heads_s": phase_metrics["heads_s"],
            "diff_and_heads_s": diff_and_heads_s,
            "live_cache_gpu_mib": live_cache_mib,
            "diff_peak_allocated_gib": phase_metrics["diff_peak_allocated_gib"],
            "diff_peak_reserved_gib": phase_metrics["diff_peak_reserved_gib"],
            "heads_peak_allocated_gib": phase_metrics["heads_peak_allocated_gib"],
            "heads_peak_reserved_gib": phase_metrics["heads_peak_reserved_gib"],
            "peak_allocated_gib": peak_alloc_gib,
            "peak_reserved_gib": peak_res_gib,
            "telemetry": telemetry,
            **scores,
        }
        payload["arms"][arm_name] = row
        if arm_name == "control_bf16_resident":
            ctrl_ref = row
        elif ctrl_ref is not None:
            payload["deltas_vs_control"][arm_name] = {
                "d_top_tm": round(row["top_tm_score"] - ctrl_ref["top_tm_score"], 5),
                "d_mean_tm": round(row["mean_tm_score"] - ctrl_ref["mean_tm_score"], 5),
                "d_mean_lddt": round(row["mean_lddt"] - ctrl_ref["mean_lddt"], 5),
                "d_top_rank_conf": round(row["top_ranking_score"] - ctrl_ref["top_ranking_score"], 5),
                "diff_speedup_vs_ctrl_x": round(ctrl_ref["diffusion_s"] / max(phase_metrics["diffusion_s"], 1e-9), 3),
                "speedup_vs_ctrl_x": round(ctrl_ref["diff_and_heads_s"] / max(diff_and_heads_s, 1e-9), 3),
                "cache_vram_saved_mib": round(ctrl_ref["live_cache_gpu_mib"] - live_cache_mib, 2),
                "diff_peak_alloc_saved_gib": round(
                    ctrl_ref["diff_peak_allocated_gib"] - phase_metrics["diff_peak_allocated_gib"], 3
                ),
                "diff_peak_res_saved_gib": round(
                    ctrl_ref["diff_peak_reserved_gib"] - phase_metrics["diff_peak_reserved_gib"], 3
                ),
                "peak_alloc_saved_gib": round(ctrl_ref["peak_allocated_gib"] - peak_alloc_gib, 3),
            }
        g_str = ""
        if row.get("geometry") and "mean_clashes" in row["geometry"]:
            gm = row["geometry"]
            g_str = f" clash={gm['mean_clashes']:.1f} b/a={gm['max_bond_outliers']}/{gm['max_angle_outliers']}"
        print(
            f"  [Gate 56 {tid}] {arm_name:24s} topTM={row['top_tm_score']:.4f} mTM={row['mean_tm_score']:.4f} "
            f"lDDT={row['mean_lddt']:.4f} conf={row['top_ranking_score']:.4f}{g_str} "
            f"cache={live_cache_mib:.0f}MiB diffPeak={phase_metrics['diff_peak_allocated_gib']:.2f}GiB "
            f"headsPeak={phase_metrics['heads_peak_allocated_gib']:.2f}GiB diff={phase_metrics['diffusion_s']:.1f}s "
            f"wall={diff_and_heads_s:.1f}s",
            flush=True,
        )
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        del outputs
        torch.cuda.empty_cache()

    if args.with_trunk_p1_8_no_ef:
        del trunk_cache, dense_superblocks_cpu, static_no_logits
        torch.cuda.empty_cache()
        trunk_arm = make_trunk_p1_8_no_ef_arm()
        trunk_stats: dict = {}
        custom_ops = g52._build_gate52_trunk_ops(base_ops, fast_pol, trunk_arm, valid_2d, seq_mask, trunk_stats)
        dummy_g45 = Gate45Arm(name=trunk_arm.name, kind="control", fmt="mxfp8_e4m3")
        rec = _fold_and_score_arm(
            model=model, base_ops=custom_ops, fast_pol=fast_pol,
            batch=batch, valid_2d=valid_2d, bucket=bucket, run_bucket=run_b, draws=draws,
            features_sha256=raw_payload.get("features_sha256"), arm=dummy_g45,
            tid=tid, spec=spec, seed=args.seed, num_recycles=args.num_recycles,
            num_samples=args.num_samples, num_steps=args.num_steps,
            out_dir=args.out_dir / "trunk_bonus", repo=args.repo, data=args.data,
            monlib=monlib, monlib_sha=args.monlib_sha256,
        )
        rec["trunk_split_stats"] = trunk_stats
        if ctrl_ref is not None:
            rec["d_top_tm"] = round(rec["top_tm_score"] - ctrl_ref["top_tm_score"], 5)
            rec["d_mean_tm"] = round(rec["mean_tm_score"] - ctrl_ref["mean_tm_score"], 5)
            rec["d_mean_lddt"] = round(rec["mean_lddt"] - ctrl_ref["mean_lddt"], 5)
            rec["d_top_rank_conf"] = round(rec["top_ranking_score"] - ctrl_ref["top_ranking_score"], 5)
        payload["trunk_p1_8_no_ef_blk"] = rec
        g_str = ""
        if rec.get("geometry") and "mean_clashes" in rec["geometry"]:
            gm = rec["geometry"]
            g_str = f" clash={gm['mean_clashes']:.1f} b/a={gm['max_bond_outliers']}/{gm['max_angle_outliers']}"
        print(
            f"  [Gate 56 {tid}] z_mxfp8_p1_8_no_ef_blk   topTM={rec['top_tm_score']:.4f} mTM={rec['mean_tm_score']:.4f} "
            f"lDDT={rec['mean_lddt']:.4f} conf={rec['top_ranking_score']:.4f}{g_str} wall={rec['wall_s']:.1f}s",
            flush=True,
        )
        model.trunk_ops = base_ops
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== Gate 56 DONE: wrote {args.out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
