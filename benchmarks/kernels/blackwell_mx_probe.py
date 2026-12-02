"""Gate B supplemental Blackwell SM120 probe: CuTe DSL atom inventory + MXFP8 / NVFP4 / Pairformer shape rates.

Complements the existing RTX PRO 6000 8192^3 rate probe (Job 22243) by inspecting installed CuTe DSL SM120
microscaling support (file:line) and benchmarking F.scaled_mm / Triton dot_scaled at Pairformer K=128 & OpenDDE K=384.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmarks.accuracy.pair_outlier_precision_probe import _round_e4m3, quant_mxfp8, quant_nvfp4
from benchmarks.run.gate_status import commit as git_commit_sha

SHAPES = (
    ("cube_8192", 8192, 8192, 8192),
    ("pair_proj_k128", 16384, 512, 128),
    ("opendde_proj_k384", 16384, 1536, 384),
    ("trimul_k2048", 2048, 2048, 2048),
)


def inspect_cute_dsl(max_hits: int = 40) -> dict:
    """Locate installed ``cutlass.cute`` files and report SM120 / FP4 / UE8M0 / block_scale symbols with file:line."""
    out: dict[str, object] = {"installed": False, "version": "", "hits": {}}
    try:
        from importlib import metadata
        for pkg in ("nvidia-cutlass-dsl", "nvidia-cutlass-dsl-libs-cu13", "cutlass"):
            try:
                out["version"] = metadata.version(pkg)
                break
            except metadata.PackageNotFoundError:
                pass
        import cutlass  # noqa: PLC0415
        out["installed"] = True
        root = Path(inspect.getfile(cutlass)).resolve().parent
        out["root"] = str(root)
    except Exception as exc:
        out["reason"] = f"{type(exc).__name__}: {exc}"
        return out

    patterns = {
        "fp4_e2m1": re.compile(r"Float4E2M1|e2m1", re.IGNORECASE),
        "ue8m0": re.compile(r"Float8E8M0|ue8m0", re.IGNORECASE),
        "sm120": re.compile(r"sm_?120", re.IGNORECASE),
        "block_scale_mma": re.compile(r"block_scale|mxf4nvf4|mxf8f6f4|tcgen05", re.IGNORECASE),
    }
    hits: dict[str, list[str]] = {k: [] for k in patterns}
    for pyfile in sorted(root.rglob("*.py")):
        try:
            text = pyfile.read_text(errors="replace")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            for key, pat in patterns.items():
                if len(hits[key]) < max_hits and pat.search(line):
                    hits[key].append(f"{pyfile.relative_to(root)}:{lineno}: {line.strip()[:120]}")
    out["hits"] = hits
    out["counts"] = {k: len(v) for k, v in hits.items()}
    return out


class _ClockSampler:
    def __init__(self, bus: str | None) -> None:
        self.cmd = ["nvidia-smi", *([f"--id={bus}"] if bus else []), "--query-gpu=clocks.sm",
                    "--format=csv,noheader,nounits"]
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                lines = subprocess.check_output(self.cmd, text=True, timeout=5).split()
                if len(lines) == 1:
                    self.samples.append(float(lines[0]))
            except Exception:
                pass
            self._stop.wait(0.2)

    def __enter__(self) -> _ClockSampler:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def median(self) -> float | None:
        return statistics.median(self.samples) if self.samples else None


def _time_fn(fn, *, warm_s: float = 1.0, repeats: int = 20, bus: str | None = None) -> tuple[float, float | None]:
    with _ClockSampler(bus) as samp:
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        while time.perf_counter() - t0 < warm_s:
            fn()
            torch.cuda.synchronize()
        times = []
        for _ in range(repeats):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            fn()
            e1.record()
            torch.cuda.synchronize()
            times.append(e0.elapsed_time(e1))
    return statistics.median(times), samp.median()


def _bench_triton_mxfp8(m: int, n: int, k: int, device: torch.device, bus: str | None) -> dict:
    """Measure Triton ``tl.dot_scaled`` MXFP8 GEMM when Triton supports SM120 FP8 block scaling."""
    import triton
    import triton.language as tl

    @triton.jit
    def _mxfp8_gemm(a_ptr, sa_ptr, b_ptr, sb_ptr, c_ptr, M, N, K,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            rk = k0 + tl.arange(0, BK)
            rs = (k0 // 32) + tl.arange(0, BK // 32)
            a = tl.load(a_ptr + rm[:, None] * K + rk[None, :])
            b = tl.load(b_ptr + rk[:, None] * N + rn[None, :])
            sa = tl.load(sa_ptr + rm[:, None] * (K // 32) + rs[None, :])
            sb = tl.load(sb_ptr + rn[:, None] * (K // 32) + rs[None, :])
            acc = tl.dot_scaled(a, sa, "e4m3", b, sb, "e4m3", acc)
        tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16))

    a_f = (torch.randn((m, k), device=device) * 0.5)
    b_f = (torch.randn((k, n), device=device) * 0.5)
    a8 = _round_e4m3(a_f).to(torch.float8_e4m3fn)
    b8 = _round_e4m3(b_f).to(torch.float8_e4m3fn)
    sa = torch.full((m, k // 32), 127, dtype=torch.uint8, device=device)
    sb = torch.full((n, k // 32), 127, dtype=torch.uint8, device=device)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    grid = (m // 64, n // 64)
    compiled = _mxfp8_gemm[grid](a8, sa, b8, sb, out, m, n, k, BM=64, BN=64, BK=64)
    torch.cuda.synchronize()
    want = torch.matmul(a8.float(), b8.float())
    rel_err = float(((out.float() - want).abs().max() / want.abs().max().clamp_min(1e-6)).item())
    if rel_err > 5e-2:
        raise RuntimeError(f"triton mxfp8 check failed rel_err={rel_err:.4g}")
    ptx = getattr(compiled, "asm", {}).get("ptx", "")
    instr = next((ln.strip() for ln in ptx.splitlines() if "mma." in ln), "")
    ms, clk = _time_fn(lambda: _mxfp8_gemm[grid](a8, sa, b8, sb, out, m, n, k, BM=64, BN=64, BK=64), bus=bus)
    return {"status": "ok", "median_ms": ms, "sm_clock_mhz": clk, "check_rel_err": rel_err, "instruction": instr}


def _run_shape_format(shape_name: str, m: int, n: int, k: int, fmt: str, device: torch.device, bus: str | None) -> dict:
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    work = 2.0 * m * n * k
    try:
        if fmt == "bf16":
            a = torch.randn((m, k), dtype=torch.bfloat16, device=device)
            b = torch.randn((n, k), dtype=torch.bfloat16, device=device).t()
            fn = lambda: torch.mm(a, b)  # noqa: E731
            want = torch.matmul(a[:64, :k].double().cpu(), b[:k, :64].double().cpu())
            got = fn()[:64, :64].double().cpu()
            err = float(((got - want).abs().max() / want.abs().max().clamp_min(1e-6)).item())
            ms, clk = _time_fn(fn, bus=bus)
            path = "torch.mm (bf16)"
            instr = ""
        elif fmt == "fp8":
            a = torch.randn((m, k), device=device).to(torch.float8_e4m3fn)
            b = torch.randn((n, k), device=device).to(torch.float8_e4m3fn).t()
            one = torch.ones((), device=device)
            fn = lambda: torch._scaled_mm(a, b, one, one, out_dtype=torch.bfloat16, use_fast_accum=False)  # noqa: E731
            want = torch.matmul(a[:64].float(), b[:, :64].float())
            err = float(((fn()[:64, :64].float() - want).abs().max() / want.abs().max().clamp_min(1e-6)).item())
            ms, clk = _time_fn(fn, bus=bus)
            path = "torch._scaled_mm (fp8_e4m3)"
            instr = ""
        elif fmt == "mxfp8_scaled_mm":
            a = torch.randn((m, k), device=device).to(torch.float8_e4m3fn)
            b = torch.randn((n, k), device=device).to(torch.float8_e4m3fn).t()
            sa = torch.full((m, k // 32), 127, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
            sb = torch.full((k // 32, n), 127, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
            recipe = F.ScalingType.BlockWise1x32
            swz = F.SwizzleType.SWIZZLE_32_4_4
            fn = lambda: F.scaled_mm(a, b, [sa], [recipe], [sb], [recipe], swizzle_a=[swz], swizzle_b=[swz],  # noqa: E731
                                     output_dtype=torch.bfloat16)
            want = torch.matmul(a[:64].float(), b[:, :64].float())
            err = float(((fn()[:64, :64].float() - want).abs().max() / want.abs().max().clamp_min(1e-6)).item())
            ms, clk = _time_fn(fn, bus=bus)
            path = "F.scaled_mm (MXFP8 BlockWise1x32)"
            instr = ""
        elif fmt == "nvfp4_scaled_mm":
            a = torch.full((m, k // 2), 0x22, dtype=torch.uint8, device=device).view(torch.float4_e2m1fn_x2)
            b = torch.full((n, k // 2), 0x11, dtype=torch.uint8, device=device).view(torch.float4_e2m1fn_x2).t()
            sa = torch.full((m, k // 16), 0x40, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)  # 2.0
            sb = torch.full((k // 16, n), 0x38, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)  # 1.0
            recipe = F.ScalingType.BlockWise1x16
            swz = F.SwizzleType.SWIZZLE_32_4_4
            fn = lambda: F.scaled_mm(a, b, [sa], [recipe], [sb], [recipe], swizzle_a=[swz], swizzle_b=[swz],  # noqa: E731
                                     output_dtype=torch.bfloat16)
            got = fn()[:64, :64].double().cpu()
            err = float(((got - float(k)).abs().max() / float(k)).item())
            if err > 1e-3:
                raise RuntimeError(f"nvfp4 scaled check failed err={err}")
            ms, clk = _time_fn(fn, bus=bus)
            path = "F.scaled_mm (NVFP4 BlockWise1x16)"
            instr = ""
        elif fmt == "triton_mxfp8":
            res = _bench_triton_mxfp8(m, n, k, device, bus)
            ms, clk, err, instr = res["median_ms"], res["sm_clock_mhz"], res["check_rel_err"], res["instruction"]
            path = "triton tl.dot_scaled (e4m3)"
        else:
            raise ValueError(fmt)
    except Exception as exc:
        return dict(shape=shape_name, m=m, n=n, k=k, format=fmt, status="not_runnable",
                    reason=f"{type(exc).__name__}: {str(exc).splitlines()[0][:240]}")

    tflops = work / (ms * 1e-3) / 1e12
    ops_sm_clk = (work / (ms * 1e-3) / (sms * clk * 1e6)) if clk else None
    return {
        "shape": shape_name, "m": m, "n": n, "k": k, "format": fmt, "path": path, "status": "ok",
        "check_rel_err": round(err, 6), "median_ms": round(ms, 4), "tflops": round(tflops, 2),
        "sm_clock_mhz": clk, "ops_per_sm_per_clk": round(ops_sm_clk, 1) if ops_sm_clk else None,
        "instruction": instr,
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true", help="Inspect CuTe DSL & check plan without running CUDA timing")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {
        "gate": "gate42-blackwell-mx-probe",
        "commit": git_commit_sha(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "sf_card_bus": os.environ.get("SF_CARD_BUS", ""),
        "torch": torch.__version__,
        "cuda": getattr(torch.version, "cuda", None),
        "cute_dsl": inspect_cute_dsl(),
        "planned_shapes": [dict(name=s, m=m, n=n, k=k) for s, m, n, k in SHAPES],
        "rows": [],
    }
    # Quick local sanity check of quant helpers even in dry-run
    _ = quant_mxfp8(torch.randn(2, 32)), quant_nvfp4(torch.randn(2, 16))
    if args.dry_run or not torch.cuda.is_available():
        if not args.dry_run and not torch.cuda.is_available():
            print("blackwell_mx_probe.py: no CUDA device; writing CuTe inspection only", file=sys.stderr)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[dry-run] CuTe installed={report['cute_dsl']['installed']} counts={report['cute_dsl'].get('counts')} -> {args.out}")
        return 0 if args.dry_run else 2

    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    report["gpu"] = {"name": props.name, "cc": f"{props.major}.{props.minor}", "sms": props.multi_processor_count}
    bus = os.environ.get("SF_CARD_BUS") or None
    rows = []
    for sname, m, n, k in SHAPES:
        for fmt in ("bf16", "fp8", "mxfp8_scaled_mm", "triton_mxfp8", "nvfp4_scaled_mm"):
            row = _run_shape_format(sname, m, n, k, fmt, device, bus)
            rows.append(row)
            report["rows"] = rows
            args.out.write_text(json.dumps(report, indent=2) + "\n")
            print(f"{sname:18s} {fmt:16s}: {row['status']} {row.get('tflops', '')} TF "
                  f"({row.get('ops_per_sm_per_clk', '')} ops/SM/clk) {row.get('reason', '')}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
