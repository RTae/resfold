"""Gate 53: Real CPU + PCIe + GPU Co-Execution Hardware Micro-Probe (Step 2).

Measures actual wall-clock latency, DDR5 bandwidth, PCIe DMA throughput, and CPU thread scaling on
cluster hardware for the three building blocks of our unified Split-Mantissa GPU+CPU architecture:

  1. Trunk Split-Mantissa CPU Error-Feedback (N = 2048, 4096, 8192):
       - CPU FP32 master accumulation Z_master = Z_lo + dZ -> compact 1B MXFP8 Z_hi + updated Z_lo
       - Banded pinned async D2H (BF16/INT8 dZ) + H2D (1B MXFP8 Z_hi) vs full BF16 HostGrid round-trip
  2. Diffusion 3D-Contact Residual Offload (1 block [16, N, N], T=16x16 tiles, p in {0.12, 0.06}):
       - Alternating A/B rounds comparing:
           (A) Dense BF16 HostStack block H2D DMA (100% of [16, N, N] BF16)
           (B) CPU 3D centroid distance + 16x16 tile index + contiguous 4-bit tile gather + pinned H2D DMA
       - Reports both single-block ratio (low-sigma step) and 200-step effective ratio (34% low-sigma steps)
  3. Diffusion Near-Field Split-K Attention on CPU (S=1 and S=5, p in {0.12, 0.06}):
       - Real CPU BF16/FP32 batched attention on active 16x16 3D contact tiles + 1D Q/K/V/O PCIe transfer
       - Directly compares CPU Split-K compute vs sparse 4-bit tile DMA to settle the hardware crossover

Follows cpu-benchmark-thread-count-check (verifies os.sched_getaffinity, torch.get_num_threads, live
/proc/self/status thread bounds, and 1-thread vs N-thread scaling) and gpu-ab-kernel-timing (per-case
untimed warm-up, alternating A/B order, CUDA sync, median + spread, SM clock & PCIe link provenance).
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

    if not any(name in os.environ for name in VARIABLES):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy.pair_outlier_precision_probe import _repo_clean_state  # noqa: E402

GIB = float(2**30)
THREAD_MARGIN = 8  # cpu-benchmark-thread-count-check upper-bound margin after team warm-up


# ------------------------------------------------------------------ Process Thread & Hardware Audit


def read_proc_thread_count() -> int | None:
    """Read live thread count of current process from ``/proc/self/status`` (Linux), or None on macOS."""
    status = Path("/proc/self/status")
    if not status.is_file():
        return None
    for line in status.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("Threads:"):
            return int(line.split()[1])
    return None


def read_cpu_affinity() -> list[int] | None:
    """Return sorted CPU indices from ``os.sched_getaffinity(0)`` if supported (Linux), else None."""
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    return None


def read_cpu_info() -> dict:
    """Collect CPU model name and relevant SIMD/matrix ISA flags without claiming unprobed AMX use."""
    info: dict[str, object] = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "os_cpu_count": os.cpu_count(),
        "amx_execution_status": "not_probed",
    }
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        text = cpuinfo.read_text(encoding="utf-8", errors="ignore")
        for line in text.splitlines():
            if line.startswith("model name") and "model_name" not in info:
                info["model_name"] = line.split(":", 1)[1].strip()
            elif line.startswith("flags") and "isa_flags_subset" not in info:
                flags = set(line.split(":", 1)[1].split())
                wanted = ("avx2", "avx512f", "avx512_bf16", "amx_tile", "amx_bf16", "amx_int8")
                info["isa_flags_subset"] = [f for f in wanted if f in flags]
    return info


def read_gpu_hw_state() -> dict:
    """Query live GPU PCIe link, SM clock, and power state via nvidia-smi when CUDA is available."""
    if not torch.cuda.is_available():
        return {"cuda": False}
    out: dict[str, object] = {
        "cuda": True,
        "gpu_name": torch.cuda.get_device_name(0),
        "sf_card_bus": os.environ.get("SF_CARD_BUS"),
    }
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=pci.bus_id,name,pcie.link.gen.current,pcie.link.gen.max,"
                "pcie.link.width.current,clocks.sm,power.draw,power.limit",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        out["nvidia_smi_rows"] = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    except Exception as exc:
        out["nvidia_smi_error"] = str(exc)
    return out


def configure_and_verify_cpu_threads(requested_threads: int | None) -> dict:
    """Configure PyTorch CPU threads from runtime affinity and enforce cpu-benchmark-thread-count-check."""
    affinity = read_cpu_affinity()
    avail = len(affinity) if affinity is not None else int(os.cpu_count() or 1)
    target = avail if requested_threads is None else min(avail, int(requested_threads))
    if target < 1:
        raise ValueError(f"target thread count must be >= 1, got {target}")

    torch.set_num_threads(target)
    actual = int(torch.get_num_threads())
    if target > 1 and actual == 1:
        raise RuntimeError(
            f"refusing pinned 1-thread CPU run: affinity allows {avail} CPUs (requested {target}), "
            f"but torch.get_num_threads() == 1"
        )
    if actual != target:
        raise RuntimeError(f"torch.get_num_threads()={actual} != target={target} (affinity={avail})")

    # Warm OpenMP thread team with one parallel op before recording upper-bound baseline.
    a = torch.randn((1024, 1024), dtype=torch.float32)
    _ = a + a * 0.5
    proc_threads_base = read_proc_thread_count()
    return {
        "affinity_count": avail,
        "affinity_cpus": affinity[:32] if affinity is not None and len(affinity) > 32 else affinity,
        "affinity_truncated": bool(affinity is not None and len(affinity) > 32),
        "requested_threads": requested_threads,
        "configured_threads": actual,
        "proc_threads_after_team_start": proc_threads_base,
        "proc_threads_upper_bound": None if proc_threads_base is None else proc_threads_base + THREAD_MARGIN,
    }


def _stats_ms(samples_ms: list[float]) -> dict:
    med = statistics.median(samples_ms)
    lo = min(samples_ms)
    hi = max(samples_ms)
    spread = (hi - lo) / med if med > 0.0 else 0.0
    return {
        "median_ms": round(med, 3),
        "min_ms": round(lo, 3),
        "max_ms": round(hi, 3),
        "spread_pct": round(100.0 * spread, 2),
        "repeats": len(samples_ms),
        "drop_first_median_ms": round(statistics.median(samples_ms[1:]), 3) if len(samples_ms) >= 3 else round(med, 3),
    }


# ------------------------------------------------------------------ Core Timed Building Blocks


def cpu_error_feedback_mxfp8_band(
    z_lo: torch.Tensor,
    dz_bf16: torch.Tensor,
    out_u8: torch.Tensor,
    out_scale_u8: torch.Tensor,
) -> None:
    """CPU FP32 master accumulation + 1x32 UE8M0 MXFP8 pack on one ``[rows, N, 128]`` band.

    Computes ``z_master = z_lo + dz``, quantizes to 1-byte MXFP8 E4M3 codes + 1-byte UE8M0 scale per 32
    channels into pinned ``out_u8`` / ``out_scale_u8``, and writes the remaining mantissa tail back into ``z_lo``.
    """
    z_lo.add_(dz_bf16.float())
    # Group last dim 128 -> (..., 4, 32)
    g = z_lo.unflatten(-1, (-1, 32))
    amax = g.abs().amax(dim=-1, keepdim=True)
    # UE8M0 scale: smallest power-of-2 >= amax / 448
    raw = (amax / 448.0).clamp_min(2.0**-126)
    exp = torch.ceil(torch.log2(raw)).clamp(-126.0, 127.0)
    scale = torch.where(amax > 0.0, torch.pow(2.0, exp), torch.ones_like(amax))
    out_scale_u8.copy_((exp.squeeze(-1) + 127.0).to(torch.uint8))
    q_scaled = (g / scale).clamp(-448.0, 448.0)
    if hasattr(torch, "float8_e4m3fn"):
        q_fp8 = q_scaled.to(torch.float8_e4m3fn)
        out_u8.copy_(q_fp8.view(torch.uint8).flatten(-2))
        q_dec = (q_fp8.float() * scale).flatten(-2)
    else:
        q_int = torch.round(q_scaled * (127.0 / 448.0)).clamp(-127.0, 127.0)
        out_u8.copy_(q_int.to(torch.int8).view(torch.uint8).flatten(-2))
        q_dec = (q_int * (448.0 / 127.0) * scale).flatten(-2)
    # Mantissa residual stays on CPU in z_lo
    z_lo.sub_(q_dec)


def cpu_3d_contact_tile_indices(
    centroids: torch.Tensor,
    *,
    r_cut: float,
    tile_size: int = 16,
) -> torch.Tensor:
    """Compute flat indices of active ``tile_size x tile_size`` 3D contact tiles on CPU from ``[N, 3]`` centroids."""
    n = centroids.shape[0]
    nt = math.ceil(n / tile_size)
    dist = torch.cdist(centroids, centroids)
    if nt * tile_size > n:
        pad = nt * tile_size - n
        dist = torch.nn.functional.pad(dist, (0, pad, 0, pad), value=float("inf"))
    tile_min = dist.view(nt, tile_size, nt, tile_size).amin(dim=(1, 3))
    return torch.nonzero(tile_min.reshape(-1) < r_cut, as_tuple=False).squeeze(-1)


def cpu_gather_packed_residual_tiles(
    host_tiles: torch.Tensor,
    active_idx: torch.Tensor,
    pinned_slab: torch.Tensor,
) -> int:
    """Gather ``K`` active packed 4-bit residual tiles ``[num_tiles, H, T, T//2 + meta]`` into a contiguous pinned slab."""
    k = int(active_idx.numel())
    if k == 0:
        return 0
    dst = pinned_slab[:k]
    torch.index_select(host_tiles, 0, active_idx, out=dst)
    return k


def cpu_splitk_nearfield_attention(
    q_tiles: torch.Tensor,
    k_tiles: torch.Tensor,
    v_tiles: torch.Tensor,
    bias_tiles: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run exact CPU near-field attention on ``K`` active ``T x T`` contact tiles.

    Shapes:
      q_tiles: ``[K, S*H, T, D]``
      k_tiles: ``[K, S*H, T, D]``
      v_tiles: ``[K, S*H, T, D]``
      bias_tiles: ``[K, 1, H, T, T]`` (broadcast over S)
    Returns ``(o_tiles, m_tiles, l_tiles)`` for exact online-softmax merge with GPU far-field.
    """
    k_cnt, sh, t, d = q_tiles.shape
    h = bias_tiles.shape[1]
    s = sh // h
    scale = d**-0.5
    qf = q_tiles.float()
    kf = k_tiles.float()
    vf = v_tiles.float()
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale
    scores = scores.view(k_cnt, s, h, t, t) + bias_tiles.float()[:, None]
    scores = scores.view(k_cnt, sh, t, t)
    m = scores.amax(dim=-1)
    p = torch.exp(scores - m[..., None])
    l_sum = p.sum(dim=-1)
    o = torch.matmul(p, vf)
    return o.to(q_tiles.dtype), m, l_sum


def make_realistic_chain_centroids(n: int, *, seed: int = 5301) -> torch.Tensor:
    """Generate a compact 3D globular random-walk polymer of ``n`` tokens (~3.8 A step) for realistic contact sparsity."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    # Constrained folded walk inside a globular sphere of radius ~ 2.6 * N^(1/3) A
    radius = 2.6 * (n ** (1.0 / 3.0))
    steps = torch.randn((n, 3), generator=g, dtype=torch.float32)
    steps = steps / steps.norm(dim=-1, keepdim=True).clamp_min(1e-6) * 3.8
    pos = torch.zeros((n, 3), dtype=torch.float32)
    cur = torch.zeros(3, dtype=torch.float32)
    for i in range(1, n):
        nxt = cur + steps[i]
        nr = float(nxt.norm().item())
        if nr > radius:
            nxt = nxt * (radius / nr)
        pos[i] = nxt
        cur = nxt
    return pos


# ------------------------------------------------------------------ Benchmark Runners


def run_thread_scaling_sanity(full_threads: int) -> dict:
    """Verify CPU time drops substantially from 1 thread to ``full_threads`` (catches pinned-to-1-core bugs)."""
    n_elems = 16_777_216  # 64 MiB FP32 vector
    x = torch.randn(n_elems, dtype=torch.float32)
    y = torch.randn(n_elems, dtype=torch.float32)

    def _time_at(n_thr: int) -> float:
        torch.set_num_threads(n_thr)
        _ = x + y * 0.5  # warm-up
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            z = x + y * 0.5
            _ = z[0].item()
            times.append((time.perf_counter() - t0) * 1000.0)
        return statistics.median(times)

    t1 = _time_at(1)
    t_full = _time_at(full_threads)
    torch.set_num_threads(full_threads)
    speedup = t1 / max(t_full, 1e-9)
    return {
        "n_elems": n_elems,
        "threads_1_median_ms": round(t1, 3),
        "threads_full": full_threads,
        "threads_full_median_ms": round(t_full, 3),
        "speedup_1_to_full": round(speedup, 2),
        "thread_scaling_ok": bool(full_threads == 1 or speedup > 1.5),
    }


def bench_probe1_trunk_ef(
    sizes: list[int],
    *,
    device: torch.device,
    repeats: int,
    band_rows: int = 512,
    channels: int = 128,
) -> list[dict]:
    """Probe 1: Trunk Split-Mantissa CPU Error-Feedback + Banded Pinned PCIe DMA vs Full BF16 HostGrid."""
    rows: list[dict] = []
    use_cuda = device.type == "cuda"

    for n in sizes:
        br = min(band_rows, n)
        n_bands = math.ceil(n / br)
        # Allocate 1 band on CPU/GPU and scale cleanly to full N x N (all bands are identical size br x N x 128)
        z_lo_band = torch.randn((br, n, channels), dtype=torch.float32) * 0.05
        dz_cpu = torch.randn((br, n, channels), dtype=torch.bfloat16) * 0.1
        if use_cuda:
            dz_pin = torch.empty((br, n, channels), dtype=torch.bfloat16, pin_memory=True)
            zhi_pin = torch.empty((br, n, channels), dtype=torch.uint8, pin_memory=True)
            zsc_pin = torch.empty((br, n, channels // 32), dtype=torch.uint8, pin_memory=True)
            bf16_pin = torch.empty((br, n, channels), dtype=torch.bfloat16, pin_memory=True)
            dz_gpu = torch.randn((br, n, channels), device=device, dtype=torch.bfloat16)
            zhi_gpu = torch.empty((br, n, channels), device=device, dtype=torch.uint8)
            zsc_gpu = torch.empty((br, n, channels // 32), device=device, dtype=torch.uint8)
            bf16_gpu = torch.empty((br, n, channels), device=device, dtype=torch.bfloat16)
        else:
            dz_pin = dz_cpu
            zhi_pin = torch.empty((br, n, channels), dtype=torch.uint8)
            zsc_pin = torch.empty((br, n, channels // 32), dtype=torch.uint8)
            bf16_pin = torch.empty((br, n, channels), dtype=torch.bfloat16)
            dz_gpu = zhi_gpu = zsc_gpu = bf16_gpu = None

        # Per-case untimed warm-up
        cpu_error_feedback_mxfp8_band(z_lo_band, dz_cpu, zhi_pin, zsc_pin)
        if use_cuda:
            assert dz_gpu is not None and zhi_gpu is not None and zsc_gpu is not None and bf16_gpu is not None
            dz_pin.copy_(dz_gpu, non_blocking=False)
            zhi_gpu.copy_(zhi_pin, non_blocking=False)
            zsc_gpu.copy_(zsc_pin, non_blocking=False)
            bf16_gpu.copy_(bf16_pin, non_blocking=False)
            bf16_pin.copy_(bf16_gpu, non_blocking=False)
            torch.cuda.synchronize(device)

        cpu_ms: list[float] = []
        ef_pcie_ms: list[float] = []
        bf16_rt_ms: list[float] = []

        for r in range(repeats):
            t0 = time.perf_counter()
            cpu_error_feedback_mxfp8_band(z_lo_band, dz_cpu, zhi_pin, zsc_pin)
            cpu_ms.append((time.perf_counter() - t0) * 1000.0 * n_bands)

            if use_cuda:
                assert dz_gpu is not None and zhi_gpu is not None and zsc_gpu is not None and bf16_gpu is not None
                order = ("ef", "bf16") if (r % 2 == 0) else ("bf16", "ef")
                for tag in order:
                    torch.cuda.synchronize(device)
                    t_s = time.perf_counter()
                    if tag == "ef":
                        dz_pin.copy_(dz_gpu, non_blocking=True)
                        zhi_gpu.copy_(zhi_pin, non_blocking=True)
                        zsc_gpu.copy_(zsc_pin, non_blocking=True)
                        torch.cuda.synchronize(device)
                        ef_pcie_ms.append((time.perf_counter() - t_s) * 1000.0 * n_bands)
                    else:
                        bf16_gpu.copy_(bf16_pin, non_blocking=True)
                        bf16_pin.copy_(bf16_gpu, non_blocking=True)
                        torch.cuda.synchronize(device)
                        bf16_rt_ms.append((time.perf_counter() - t_s) * 1000.0 * n_bands)

        cpu_st = _stats_ms(cpu_ms)
        # Bytes touched by CPU per full N x N block: read Z_lo (4B) + dZ (2B) + write Z_lo (4B) + Z_hi (1.03B) = ~11.03 B/entry
        total_cpu_bytes = float(n * n * channels) * 11.03
        cpu_gbps = round((total_cpu_bytes / 1e9) / max(cpu_st["median_ms"] / 1000.0, 1e-9), 1)
        row: dict = {
            "n": n,
            "band_rows": br,
            "n_bands": n_bands,
            "z_bf16_gib": round((n * n * channels * 2) / GIB, 3),
            "z_mxfp8_gib": round((n * n * channels * 1.03125) / GIB, 3),
            "cpu_ef_1block": {**cpu_st, "eff_ddr_gbps": cpu_gbps},
            "proc_threads_after": read_proc_thread_count(),
        }
        if use_cuda:
            ef_st = _stats_ms(ef_pcie_ms)
            bf_st = _stats_ms(bf16_rt_ms)
            # Full BF16 HostGrid does 5 sublayer round-trips per Pairformer block vs 1 block-level EF sync!
            row["pcie_ef_1block_sync"] = ef_st
            row["pcie_bf16_1sublayer_rt"] = bf_st
            row["pcie_bf16_5sublayer_block_est_ms"] = round(5.0 * bf_st["median_ms"], 3)
            row["pcie_speedup_block_ef_vs_5sub_bf16"] = round(
                (5.0 * bf_st["median_ms"]) / max(ef_st["median_ms"], 1e-6), 2
            )
        rows.append(row)
        del z_lo_band, dz_cpu, dz_pin, zhi_pin, zsc_pin, bf16_pin, dz_gpu, zhi_gpu, zsc_gpu, bf16_gpu
        if use_cuda:
            torch.cuda.empty_cache()

    return rows


def bench_probe2_diffusion_sparse_vs_dense(
    sizes: list[int],
    *,
    device: torch.device,
    repeats: int,
    tile_size: int = 16,
    num_head: int = 16,
    r_cut: float = 12.0,
) -> list[dict]:
    """Probe 2: Diffusion 1-block [16, N, N] Dense BF16 H2D vs CPU 3D-Index + Packed 4-bit Gather + Pinned H2D."""
    rows: list[dict] = []
    use_cuda = device.type == "cuda"

    for n in sizes:
        nt = math.ceil(n / tile_size)
        n_tiles = nt * nt
        # Packed 4-bit INT4 (1x32) per 16x16 tile: 16x16x0.5B = 128B nibbles + 16B scales = 144B per head -> 16*144 = 2304B/tile
        bytes_per_tile = num_head * (tile_size * tile_size // 2 + (tile_size * tile_size // 32) * 2)

        centroids = make_realistic_chain_centroids(n, seed=5300 + n)
        active_idx_real = cpu_3d_contact_tile_indices(centroids, r_cut=r_cut, tile_size=tile_size)
        real_frac = float(active_idx_real.numel()) / max(1, n_tiles)

        # Allocate host packed tiles [n_tiles, bytes_per_tile] (only ~0.58 GiB at N=8192!)
        host_tiles = torch.randint(0, 255, (n_tiles, bytes_per_tile), dtype=torch.uint8)
        k_max = max(1, int(math.ceil(max(real_frac, 0.12) * n_tiles)))
        if use_cuda:
            dense_pin = torch.empty((num_head, n, n), dtype=torch.bfloat16, pin_memory=True)
            dense_gpu = torch.empty((num_head, n, n), device=device, dtype=torch.bfloat16)
            sparse_pin = torch.empty((k_max, bytes_per_tile), dtype=torch.uint8, pin_memory=True)
            sparse_gpu = torch.empty((k_max, bytes_per_tile), device=device, dtype=torch.uint8)
        else:
            dense_pin = torch.empty((num_head, n, n), dtype=torch.bfloat16)
            dense_gpu = None
            sparse_pin = torch.empty((k_max, bytes_per_tile), dtype=torch.uint8)
            sparse_gpu = None

        # Test both the realistic 3D-walk tile fraction and fixed reference fractions (0.12 and 0.06)
        cases = [("real_3d_walk", active_idx_real, real_frac)]
        for fixed_p in (0.12, 0.06):
            k_fix = max(1, min(n_tiles, int(round(fixed_p * n_tiles))))
            g = torch.Generator(device="cpu").manual_seed(5350 + n + int(fixed_p * 100))
            idx_fix = torch.randperm(n_tiles, generator=g)[:k_fix].sort().values
            cases.append((f"fixed_p{int(fixed_p*100):02d}", idx_fix, k_fix / n_tiles))

        # Per-N warm-up of 3D index + dense H2D + sparse gather/H2D
        _ = cpu_3d_contact_tile_indices(centroids, r_cut=r_cut, tile_size=tile_size)
        _ = cpu_gather_packed_residual_tiles(host_tiles, active_idx_real, sparse_pin)
        if use_cuda:
            assert dense_gpu is not None and sparse_gpu is not None
            dense_gpu.copy_(dense_pin, non_blocking=False)
            sparse_gpu[: active_idx_real.numel()].copy_(sparse_pin[: active_idx_real.numel()], non_blocking=False)
            torch.cuda.synchronize(device)

        # Time 3D index once per step (shared across all 24 Diffusion blocks!)
        idx_ms: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = cpu_3d_contact_tile_indices(centroids, r_cut=r_cut, tile_size=tile_size)
            idx_ms.append((time.perf_counter() - t0) * 1000.0)
        idx_st = _stats_ms(idx_ms)

        for label, a_idx, frac in cases:
            k_act = int(a_idx.numel())
            dense_ms: list[float] = []
            gather_ms: list[float] = []
            sparse_dma_ms: list[float] = []
            sparse_tot_ms: list[float] = []

            # Per-case warm-up
            cpu_gather_packed_residual_tiles(host_tiles, a_idx, sparse_pin)
            if use_cuda:
                assert dense_gpu is not None and sparse_gpu is not None
                dense_gpu.copy_(dense_pin, non_blocking=False)
                sparse_gpu[:k_act].copy_(sparse_pin[:k_act], non_blocking=False)
                torch.cuda.synchronize(device)

            for r in range(repeats):
                d_t = 0.0
                g_t = 0.0
                s_t = 0.0
                order = ("dense", "sparse") if (r % 2 == 0) else ("sparse", "dense")
                for tag in order:
                    if tag == "dense":
                        if use_cuda:
                            assert dense_gpu is not None
                            torch.cuda.synchronize(device)
                            t0 = time.perf_counter()
                            dense_gpu.copy_(dense_pin, non_blocking=True)
                            torch.cuda.synchronize(device)
                            d_t = (time.perf_counter() - t0) * 1000.0
                    else:
                        t0 = time.perf_counter()
                        cpu_gather_packed_residual_tiles(host_tiles, a_idx, sparse_pin)
                        g_t = (time.perf_counter() - t0) * 1000.0
                        if use_cuda:
                            assert sparse_gpu is not None
                            torch.cuda.synchronize(device)
                            t1 = time.perf_counter()
                            sparse_gpu[:k_act].copy_(sparse_pin[:k_act], non_blocking=True)
                            torch.cuda.synchronize(device)
                            s_t = (time.perf_counter() - t1) * 1000.0
                dense_ms.append(d_t)
                gather_ms.append(g_t)
                sparse_dma_ms.append(s_t)
                # Total 1-block sparse time = gather + DMA + 1/24 of per-step 3D centroid indexing
                sparse_tot_ms.append(g_t + s_t + idx_st["median_ms"] / 24.0)

            d_st = _stats_ms(dense_ms)
            g_st = _stats_ms(gather_ms)
            s_st = _stats_ms(sparse_dma_ms)
            tot_st = _stats_ms(sparse_tot_ms)
            dense_mib = round((num_head * n * n * 2) / (1024**2), 2)
            sparse_mib = round((k_act * bytes_per_tile) / (1024**2), 2)

            entry: dict = {
                "n": n,
                "case": label,
                "tile_size": tile_size,
                "active_tiles": k_act,
                "total_tiles": n_tiles,
                "active_frac": round(frac, 4),
                "dense_1block_mib": dense_mib,
                "sparse_1block_mib": sparse_mib,
                "cpu_3d_index_per_step": idx_st,
                "cpu_gather_1block": g_st,
                "sparse_h2d_1block": s_st,
                "sparse_total_1block": tot_st,
                "dense_bf16_h2d_1block": d_st,
                "proc_threads_after": read_proc_thread_count(),
            }
            if use_cuda and tot_st["median_ms"] > 0.0:
                entry["dense_h2d_gibps"] = round((dense_mib / 1024.0) / max(d_st["median_ms"] / 1000.0, 1e-9), 2)
                entry["sparse_h2d_gibps"] = round((sparse_mib / 1024.0) / max(s_st["median_ms"] / 1000.0, 1e-9), 2)
                entry["low_sigma_1block_speedup_vs_dense"] = round(d_st["median_ms"] / tot_st["median_ms"], 2)
                # Across 200 steps: dense runs 200/200 steps, sparse runs ONLY 68/200 (34%) low-sigma steps!
                entry["full_200step_transfer_speedup_vs_dense"] = round(
                    (200.0 * d_st["median_ms"]) / (68.0 * tot_st["median_ms"]), 2
                )
            rows.append(entry)

        del host_tiles, dense_pin, dense_gpu, sparse_pin, sparse_gpu
        if use_cuda:
            torch.cuda.empty_cache()

    return rows


def bench_probe3_cpu_splitk_attention(
    sizes: list[int],
    *,
    device: torch.device,
    repeats: int,
    tile_size: int = 16,
    num_head: int = 16,
    head_dim: int = 48,
) -> list[dict]:
    """Probe 3: Real CPU Near-Field Split-K Attention + 1D Q/K/V/O PCIe vs Sparse Tile DMA (S=1 and S=5)."""
    rows: list[dict] = []
    use_cuda = device.type == "cuda"

    for n in sizes:
        nt = math.ceil(n / tile_size)
        n_tiles = nt * nt
        # Use realistic O(1/N) contact fraction: ~12% at 2k, ~6% at 4k, ~3% at 8k
        p_frac = min(0.25, 0.12 * (2048.0 / float(n)))
        k_act = max(1, int(round(p_frac * n_tiles)))

        for num_samples in (1, 5):
            sh = num_samples * num_head
            # Cap timed batch of tiles on CPU if huge, then scale linearly so probe finishes in seconds
            k_run = min(k_act, 256)
            scale_k = float(k_act) / float(k_run)

            q_t = torch.randn((k_run, sh, tile_size, head_dim), dtype=torch.float32) * 0.3
            k_t = torch.randn((k_run, sh, tile_size, head_dim), dtype=torch.float32) * 0.3
            v_t = torch.randn((k_run, sh, tile_size, head_dim), dtype=torch.float32) * 0.3
            b_t = torch.randn((k_run, num_head, tile_size, tile_size), dtype=torch.float32)

            # Warm-up CPU Split-K attention
            _ = cpu_splitk_nearfield_attention(q_t, k_t, v_t, b_t)
            cpu_ms: list[float] = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                o, m, l_sum = cpu_splitk_nearfield_attention(q_t, k_t, v_t, b_t)
                _ = o[0, 0, 0, 0].item() + m[0, 0, 0].item() + l_sum[0, 0, 0].item()
                cpu_ms.append((time.perf_counter() - t0) * 1000.0 * scale_k)

            # Time 1D Q,K,V D2H + O,m,l H2D PCIe transfer for 1 block
            pcie_1d_ms: list[float] = []
            qkv_mib = round((3 * num_samples * n * num_head * head_dim * 2) / (1024**2), 2)
            oml_mib = round((num_samples * n * num_head * (head_dim * 2 + 8)) / (1024**2), 2)
            if use_cuda:
                qkv_gpu = torch.randn((3, num_samples, n, num_head * head_dim), device=device, dtype=torch.bfloat16)
                qkv_pin = torch.empty_like(qkv_gpu, device="cpu", pin_memory=True)
                o_pin = torch.randn((num_samples, n, num_head * head_dim), dtype=torch.bfloat16, pin_memory=True)
                o_gpu = torch.empty_like(o_pin, device=device)
                # Warm-up
                qkv_pin.copy_(qkv_gpu, non_blocking=False)
                o_gpu.copy_(o_pin, non_blocking=False)
                torch.cuda.synchronize(device)
                for _ in range(repeats):
                    torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    qkv_pin.copy_(qkv_gpu, non_blocking=True)
                    o_gpu.copy_(o_pin, non_blocking=True)
                    torch.cuda.synchronize(device)
                    pcie_1d_ms.append((time.perf_counter() - t0) * 1000.0)
                del qkv_gpu, qkv_pin, o_pin, o_gpu
                torch.cuda.empty_cache()

            cpu_st = _stats_ms(cpu_ms)
            # Total FLOPs for K active 16x16 tiles: 4 * K * S * H * T * T * D
            flops = 4.0 * k_act * num_samples * num_head * tile_size * tile_size * head_dim
            gflops = round((flops / 1e9) / max(cpu_st["median_ms"] / 1000.0, 1e-9), 1)
            row: dict = {
                "n": n,
                "num_samples": num_samples,
                "active_frac": round(p_frac, 4),
                "active_tiles": k_act,
                "tiles_timed_per_call": k_run,
                "qkv_d2h_mib": qkv_mib,
                "oml_h2d_mib": oml_mib,
                "cpu_splitk_1block": {**cpu_st, "sustained_gflops": gflops},
                "amx_execution_status": "not_probed",
                "proc_threads_after": read_proc_thread_count(),
            }
            if pcie_1d_ms:
                p_st = _stats_ms(pcie_1d_ms)
                row["pcie_1d_qkv_oml_1block"] = p_st
                row["splitk_total_1block_ms"] = round(cpu_st["median_ms"] + p_st["median_ms"], 3)
            rows.append(row)
            del q_t, k_t, v_t, b_t

    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("run", "dry-run"), default="run")
    ap.add_argument("--sizes", type=str, default="2048,4096,8192")
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--band-rows", type=int, default=512)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args(argv)

    commit, dirty = _repo_clean_state()
    sizes = [int(x.strip()) for x in args.sizes.split(",") if x.strip()]
    device = torch.device("cuda" if (args.mode == "run" and torch.cuda.is_available()) else "cpu")

    if args.mode == "dry-run":
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        thr_info = configure_and_verify_cpu_threads(args.threads or min(4, int(os.cpu_count() or 1)))
        p1 = bench_probe1_trunk_ef([128], device=torch.device("cpu"), repeats=2, band_rows=64)
        p2 = bench_probe2_diffusion_sparse_vs_dense([128], device=torch.device("cpu"), repeats=2, tile_size=16)
        p3 = bench_probe3_cpu_splitk_attention([128], device=torch.device("cpu"), repeats=2, tile_size=16)
        payload = {
            "gate": "gate53_cpu_gpu_coexec_probe",
            "mode": "dry-run",
            "commit": commit,
            "thread_audit": thr_info,
            "probe1_trunk_ef": p1,
            "probe2_diff_sparse_vs_dense": p2,
            "probe3_cpu_splitk": p3,
        }
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[Gate 53 dry-run] ok threads={thr_info['configured_threads']} p1={len(p1)} p2={len(p2)} p3={len(p3)}")
        return 0

    thr_info = configure_and_verify_cpu_threads(args.threads)
    scaling = run_thread_scaling_sanity(thr_info["configured_threads"])
    cpu_info = read_cpu_info()
    gpu_info = read_gpu_hw_state()
    print(
        f"[Gate 53] commit={commit} device={device} threads={thr_info['configured_threads']}/{thr_info['affinity_count']} "
        f"scale_1_to_full={scaling['speedup_1_to_full']}x proc_threads={thr_info['proc_threads_after_team_start']}",
        flush=True,
    )

    p1 = bench_probe1_trunk_ef(sizes, device=device, repeats=args.repeats, band_rows=args.band_rows)
    p2 = bench_probe2_diffusion_sparse_vs_dense(sizes, device=device, repeats=args.repeats)
    p3 = bench_probe3_cpu_splitk_attention(sizes, device=device, repeats=args.repeats)

    upper = thr_info["proc_threads_upper_bound"]
    final_threads = read_proc_thread_count()
    upper_ok = True if (upper is None or final_threads is None) else (final_threads <= upper)

    payload = {
        "gate": "gate53_cpu_gpu_coexec_probe",
        "mode": "run",
        "commit": commit,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "device": str(device),
        "sizes": sizes,
        "repeats": args.repeats,
        "cpu_info": cpu_info,
        "gpu_hw_state": gpu_info,
        "thread_audit": {
            **thr_info,
            "thread_scaling_sanity": scaling,
            "proc_threads_final": final_threads,
            "thread_upper_bound_ok": upper_ok,
        },
        "probe1_trunk_ef": p1,
        "probe2_diff_sparse_vs_dense": p2,
        "probe3_cpu_splitk": p3,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print("\n--- Probe 1: Trunk Split-Mantissa CPU EF + PCIe (1 block) ---", flush=True)
    for r in p1:
        extra = ""
        if "pcie_ef_1block_sync" in r:
            extra = (
                f" pcie_ef={r['pcie_ef_1block_sync']['median_ms']:.1f}ms"
                f" pcie_5sub_bf16={r['pcie_bf16_5sublayer_block_est_ms']:.1f}ms"
                f" ({r['pcie_speedup_block_ef_vs_5sub_bf16']}x)"
            )
        print(
            f"  N={r['n']:5d} cpu_ef={r['cpu_ef_1block']['median_ms']:7.1f}ms "
            f"({r['cpu_ef_1block']['eff_ddr_gbps']:5.1f} GB/s){extra}",
            flush=True,
        )

    print("\n--- Probe 2: Diffusion 1-block Dense BF16 H2D vs CPU 3D-Gather + Sparse H2D ---", flush=True)
    for r in p2:
        sp = f" 1blk={r.get('low_sigma_1block_speedup_vs_dense', 0)}x 200st={r.get('full_200step_transfer_speedup_vs_dense', 0)}x"
        print(
            f"  N={r['n']:5d} {r['case']:12s} frac={r['active_frac']*100:5.1f}% "
            f"dense={r['dense_bf16_h2d_1block']['median_ms']:6.2f}ms "
            f"sparse={r['sparse_total_1block']['median_ms']:6.2f}ms "
            f"(gather={r['cpu_gather_1block']['median_ms']:.2f}ms dma={r['sparse_h2d_1block']['median_ms']:.2f}ms){sp}",
            flush=True,
        )

    print("\n--- Probe 3: CPU Near-Field Split-K Attention (1 block) ---", flush=True)
    for r in p3:
        p1d = r.get("pcie_1d_qkv_oml_1block", {}).get("median_ms", 0.0)
        print(
            f"  N={r['n']:5d} S={r['num_samples']} frac={r['active_frac']*100:4.1f}% "
            f"cpu_attn={r['cpu_splitk_1block']['median_ms']:7.2f}ms ({r['cpu_splitk_1block']['sustained_gflops']:6.1f} GF/s) "
            f"pcie_1d={p1d:6.2f}ms tot={r.get('splitk_total_1block_ms', r['cpu_splitk_1block']['median_ms']):7.2f}ms",
            flush=True,
        )

    print(f"\n=== Gate 53 DONE: wrote {args.out_json} (thread_upper_bound_ok={upper_ok}) ===", flush=True)
    return 0 if (scaling["thread_scaling_ok"] and upper_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
