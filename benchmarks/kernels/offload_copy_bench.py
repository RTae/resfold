"""Time BF16 pair-grid copies between host memory and one GPU.

Commands: benchmarks/kernels/README.md. Run inside an approved Slurm GPU job via benchmarks/cluster/gpu_env.sh.
Whole-grid rounds alternate pageable and pinned copies and require a bit-exact return.
The pinned implementation reproduces the unadopted path at commit fc2cbd3: first-round
page locking counts, later rounds reuse the block, and each new size starts cold.

Band trials use HostGrid's exact-size pinning, row-major or tiled host layouts and both
axes. They time each direction, both streams together, and copies beside attention.
A spin kernel holds both streams until copies are queued. CUDA events on the copy
streams give median/minimum/maximum rates after warm-up; kernel overlap is recorded
separately. Before timing, every row/column band and a band ring round-trip bit for bit.
Pageable grids are filled first so their pages exist. Preserve all synchronization.
"""

from __future__ import annotations

import argparse
import csv
import gc
import math
import os
import socket
import statistics
import subprocess
import sys
import time
import warnings
from collections.abc import MutableMapping
from pathlib import Path

import torch

from src.runtime.host_grid import AXES, LAYOUTS, BandRing, HostGrid, band_bounds
from src.runtime.memory import offload_pair_to_host, restore_pair


def commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parent, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# whole-grid copies ---------------------------------------------------------------------------------------


def offload_pinned(embeddings: MutableMapping) -> None:
    """:func:`offload_pair_to_host`, but into pinned host memory. The measured option that was not adopted.

    It locks a host block of the pair's size and copies the pair into it. If the host cannot pin that
    size, the copy goes to pageable memory and warns, and the row records ``host_copy_pinned=False``.
    """
    pair = embeddings["pair"]
    if not pair.is_cuda:
        return
    host = None
    try:
        host = torch.empty(pair.shape, dtype=pair.dtype, pin_memory=True)
    except RuntimeError as err:
        warnings.warn(f"could not pin {pair.nbytes / 2**30:.2f} GiB of host memory, so the pair "
                      f"goes to pageable memory: {err}", RuntimeWarning, stacklevel=2)
    if host is None:
        host = pair.to("cpu")
    else:
        host.copy_(pair)
    embeddings["pair"] = host
    del pair
    torch.cuda.empty_cache()


def one_round(pair: torch.Tensor, pinned: bool) -> tuple[float, float, bool, bool]:
    """Offload a copy of ``pair`` and restore it. Returns both times, the host kind and bit equality."""
    embeddings = {"pair": pair.clone()}
    torch.cuda.synchronize()
    start = time.perf_counter()
    (offload_pinned if pinned else offload_pair_to_host)(embeddings)
    torch.cuda.synchronize()
    offloaded = time.perf_counter()
    was_pinned = embeddings["pair"].is_pinned()
    restore_pair(embeddings, pair.device)
    torch.cuda.synchronize()
    restored = time.perf_counter()
    same = torch.equal(embeddings["pair"], pair)
    return offloaded - start, restored - offloaded, was_pinned, same


def whole_main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokens", type=int, nargs="+", default=[2560, 5120, 7680, 9088])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--out", required=True, help="the CSV file to write")
    args = parser.parse_args(argv)

    gpu, sha, job = torch.cuda.get_device_name(), commit(), os.environ.get("SLURM_JOB_ID")
    rows = []
    for n in args.tokens:
        if hasattr(torch._C, "_host_emptyCache"):
            torch._C._host_emptyCache()
        generator = torch.Generator(device="cuda").manual_seed(n)
        pair = torch.randn(n, n, 128, device="cuda", dtype=torch.bfloat16, generator=generator)
        gib = pair.nbytes / 2**30
        for r in range(args.rounds):
            order = (False, True) if r % 2 == 0 else (True, False)
            for pinned in order:
                offload_s, restore_s, was_pinned, same = one_round(pair, pinned)
                rows.append({"tokens": n, "pair_gib": round(gib, 4),
                             "host_memory": "pinned" if pinned else "pageable", "round": r + 1,
                             "offload_s": round(offload_s, 4), "restore_s": round(restore_s, 4),
                             "host_copy_pinned": was_pinned, "bit_identical": same,
                             "gpu": gpu, "torch": torch.__version__, "commit": sha, "job": job})
                print(f"N={n} {gib:.2f} GiB {rows[-1]['host_memory']:8s} round {r + 1}: offload {offload_s:.3f} s  "
                      f"restore {restore_s:.3f} s  pinned={was_pinned}  identical={same}", flush=True)
        del pair
        torch.cuda.empty_cache()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")


# band copies ---------------------------------------------------------------------------------------------

BAND_CASES = (("to_gpu", False), ("to_host", False), ("both", False), ("both", True))
# How each layout copies a band of each axis.
METHOD = {("rows", "rows"): "contiguous", ("rows", "columns"): "pitched",
          ("tiles", "rows"): "pitched_per_tile", ("tiles", "columns"): "whole_tiles"}
GATE_CYCLES = 200_000_000  # a spin of about 0.1 s, so the host queues every copy before the first starts
MAX_LAUNCHES = 1000  # kernel launches queued beside the copies. More would block the host at launch
BAND_FIELDS = [
    "tokens", "channels", "dtype", "band_rows", "bands", "host_memory", "layout", "tile", "axis", "method",
    "segments_per_band", "direction", "beside_kernel", "rounds",
    "to_gpu_gib_per_s", "to_gpu_min", "to_gpu_max", "to_host_gib_per_s", "to_host_min", "to_host_max",
    "both_gib_per_s", "issue_ms", "kernel_launches", "kernel_ms_alone", "kernel_ms_beside", "kernel_cover",
    "bit_identical", "host_gib", "lock_s_per_gib", "gpu", "node", "torch", "cuda", "commit", "job",
]


class TriangleAttentionBand:
    """The flash kernel of one band of triangle attention at AF3's sizes, in BF16, on the current stream.

    ``band_rows`` query rows, 4 heads of 32 channels, the ``[4, N, N]`` pair bias that every row shares, and
    a key mask, as ``src/ops/triangle.py`` launches it for one band.
    """

    def __init__(self, n: int, band_rows: int, device, heads: int = 4, head_dim: int = 32):
        from src.kernels.flash_attention import flash_attention

        g = torch.Generator(device=device).manual_seed(n)
        shape = (band_rows, heads, n, head_dim)
        self.q, self.k, self.v = (torch.randn(shape, generator=g, device=device, dtype=torch.bfloat16)
                                  for _ in range(3))
        self.bias = torch.randn((heads, n, n), generator=g, device=device, dtype=torch.bfloat16)
        self.key_mask = torch.ones((band_rows, n), dtype=torch.bool, device=device)
        self.out = torch.empty_like(self.q)
        self._attend = flash_attention
        for _ in range(2):  # compile, then warm
            self.run()
        torch.cuda.synchronize()

    def run(self) -> None:
        b, h, n, _ = self.q.shape
        self._attend(self.q, self.k, self.v, bias=self.bias[None].expand(b, h, n, n), key_mask=self.key_mask,
                     mask_mode="where", backend="triton", out=self.out)

    def time_ms(self, launches: int = 5) -> float:
        events = [torch.cuda.Event(enable_timing=True) for _ in range(launches + 1)]
        events[0].record()
        for event in events[1:]:
            self.run()
            event.record()
        torch.cuda.synchronize()
        return statistics.median(a.elapsed_time(b) for a, b in zip(events, events[1:]))


def _numel(shape) -> int:
    return shape[0] * shape[1] * shape[2]


def _as_bf16(bits: torch.Tensor) -> torch.Tensor:
    return bits.view(torch.bfloat16)


def check_grid(grid: HostGrid, device, band_rows: int) -> bool:
    """Every row and column band through the GPU and back, and one pass of a band ring, compared by bits."""
    n, bounds = grid.n, band_bounds(grid.n, band_rows)
    ref = torch.randint(-2**15, 2**15, (n, n, grid.channels), dtype=torch.int16, device=device)
    ok = True
    for start, stop in bounds:  # rows in
        grid.store("rows", start, stop, _as_bf16(ref[start:stop]))
    torch.cuda.synchronize()
    start, stop = bounds[-1]  # the CPU copies read the bytes that the GPU copies wrote
    cpu = torch.empty(grid.band_shape("columns", start, stop), dtype=grid.dtype)
    grid.load("columns", start, stop, cpu)
    ok &= torch.equal(cpu.view(torch.int16), ref[:, start:stop].cpu())
    buf = torch.empty(_numel(grid.band_shape("columns", *bounds[0])), dtype=grid.dtype, device=device)

    def band(start, stop, axis):
        return buf[:_numel(grid.band_shape(axis, start, stop))].view(grid.band_shape(axis, start, stop))

    for start, stop in bounds:  # columns out
        out = band(start, stop, "columns")
        torch.cuda.current_stream().wait_event(grid.load("columns", start, stop, out))
        ok &= torch.equal(out.view(torch.int16), ref[:, start:stop])
    ref.bitwise_not_()
    for start, stop in bounds:  # columns in
        grid.store("columns", start, stop, _as_bf16(ref[:, start:stop].contiguous()))
    torch.cuda.synchronize()

    def rows_match() -> bool:
        match = True
        for start, stop in bounds:
            out = band(start, stop, "rows")
            torch.cuda.current_stream().wait_event(grid.load("rows", start, stop, out))
            match &= torch.equal(out.view(torch.int16), ref[start:stop])
        return match

    ok &= rows_match()  # rows out
    for _, _, piece in BandRing(grid, "columns", band_rows, device):
        piece.view(torch.int16).bitwise_xor_(0x5A5A)
    ref.bitwise_xor_(0x5A5A)
    torch.cuda.synchronize()
    ok &= rows_match()
    return bool(ok)


def time_case(grid: HostGrid, axis: str, bounds, direction: str, device, rounds: int,
              kernel: TriangleAttentionBand | None = None, launches: int = 0):
    """``rounds`` timed rounds of one case after one warm-up round, one dict of times per round."""
    load_stream, store_stream = grid.stream("load", device), grid.stream("store", device)
    to_gpu, to_host = direction in ("to_gpu", "both"), direction in ("to_host", "both")
    numel = _numel(grid.band_shape(axis, *bounds[0]))
    into_gpu = torch.empty(numel, dtype=grid.dtype, device=device) if to_gpu else None
    from_gpu = torch.randn(numel, device=device).to(grid.dtype) if to_host else None
    count = len(bounds)
    # Both directions at once: the stores run half a grid away from the loads, as a ring's store trails its load.
    stores = [bounds[(k + count // 2) % count] for k in range(count)] if direction == "both" else list(bounds)

    def view(buf, start, stop):
        shape = grid.band_shape(axis, start, stop)
        return buf[:_numel(shape)].view(shape)

    def timer():
        return torch.cuda.Event(enable_timing=True)

    records = []
    for r in range(rounds + 1):
        current = torch.cuda.current_stream(device)
        zero = timer()
        zero.record(current)
        if kernel is None:
            torch.cuda._sleep(GATE_CYCLES)
        else:
            kernel.run()
        go = timer()
        go.record(current)
        ticks = [go]
        for _ in range(launches - 1 if kernel is not None else 0):
            kernel.run()
            ticks.append(timer())
            ticks[-1].record(current)
        streams = {name: stream for name, stream, on in (("to_gpu", load_stream, to_gpu),
                                                         ("to_host", store_stream, to_host)) if on}
        windows = {}
        issue = time.perf_counter()
        for name, stream in streams.items():
            stream.wait_event(go)
            windows[name] = [timer()]
            windows[name][0].record(stream)
        for k, (start, stop) in enumerate(bounds):
            if to_gpu:
                grid.load(axis, start, stop, view(into_gpu, start, stop), stream=load_stream, after=())
            if to_host:
                s_start, s_stop = stores[k]
                grid.store(axis, s_start, s_stop, view(from_gpu, s_start, s_stop), stream=store_stream, after=())
        for name, stream in streams.items():
            windows[name].append(timer())
            windows[name][1].record(stream)
        issue_ms = (time.perf_counter() - issue) * 1e3
        torch.cuda.synchronize()
        if r == 0:
            continue  # warm-up
        record = {"issue_ms": issue_ms}
        for name, (begin, end) in windows.items():
            record[name] = begin.elapsed_time(end)
        begin = min(zero.elapsed_time(w[0]) for w in windows.values())
        end = max(zero.elapsed_time(w[1]) for w in windows.values())
        record["span"] = end - begin
        if kernel is not None:
            at = [zero.elapsed_time(t) for t in ticks]
            inside = [b - a for a, b in zip(at, at[1:]) if a >= begin and b <= end]
            record["kernel_ms"] = statistics.median(inside) if inside else math.nan
            record["cover"] = max(0.0, min(end, at[-1]) - max(begin, at[0])) / (end - begin)
        records.append(record)
    return records


def _rate(nbytes: int, times_ms) -> tuple[float, float, float]:
    rates = [nbytes / 2**30 / (ms / 1e3) for ms in times_ms]
    return statistics.median(rates), min(rates), max(rates)


def _round(x, digits=3):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else round(x, digits)


def bands_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="offload_copy_bench.py bands", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokens", type=int, nargs="+", default=[4096, 8192])
    parser.add_argument("--band-rows", type=int, default=128)
    parser.add_argument("--channels", type=int, default=128)
    parser.add_argument("--tile", type=int, default=128, help="the tile side of the tiled layout")
    parser.add_argument("--host", nargs="+", choices=("pinned", "pageable"), default=["pinned", "pageable"])
    parser.add_argument("--layouts", nargs="+", choices=LAYOUTS, default=list(LAYOUTS))
    parser.add_argument("--axes", nargs="+", choices=AXES, default=list(AXES))
    parser.add_argument("--rounds", type=int, default=3, help="timed rounds per case, after one warm-up round")
    parser.add_argument("--pageable-bands", type=int, default=16,
                        help="bands per round with pageable memory, whose copies are slow (0: every band)")
    parser.add_argument("--no-kernel", action="store_true", help="leave out the case beside the kernel")
    parser.add_argument("--no-check", action="store_true", help="skip the bit check of each grid")
    parser.add_argument("--out", required=True, help="the CSV file to write, one row per case")
    args = parser.parse_args(argv)
    if "tiles" in args.layouts and args.band_rows % args.tile:
        parser.error(f"a band of the tiled layout covers whole tiles: --band-rows {args.band_rows} "
                     f"is not a multiple of --tile {args.tile}")
    if not torch.cuda.is_available():
        print("FAIL: no CUDA device. This benchmark measures GPU copies only.")
        return 1

    device = torch.device("cuda", torch.cuda.current_device())
    fixed = {"channels": args.channels, "dtype": "bfloat16", "band_rows": args.band_rows,
             "gpu": torch.cuda.get_device_name(device), "node": socket.gethostname(), "torch": torch.__version__,
             "cuda": torch.version.cuda, "commit": commit(), "job": os.environ.get("SLURM_JOB_ID", "")}
    print(f"== {fixed['gpu']} on {fixed['node']}, torch {fixed['torch']}, commit {fixed['commit']}, "
          f"job {fixed['job'] or 'none'}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    all_identical = True
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=BAND_FIELDS)
        writer.writeheader()
        for n in args.tokens:
            kernel, kernel_ms = None, None
            if not args.no_kernel:
                try:
                    kernel = TriangleAttentionBand(n, args.band_rows, device)
                    kernel_ms = kernel.time_ms()
                    print(f"N={n}: one triangle-attention band takes {kernel_ms:.2f} ms alone", flush=True)
                except RuntimeError as err:
                    print(f"N={n}: no triangle-attention kernel, so no case beside it: {err}", flush=True)
            for host in args.host:
                for layout in args.layouts:
                    grid = HostGrid(n, args.channels, torch.bfloat16, layout=layout, tile=args.tile,
                                    pin=host == "pinned")
                    host_gib = grid.nbytes / 2**30
                    if not grid.pinned:
                        grid.data.zero_()  # the pages exist, as in a grid that lives for the whole run
                    identical = "" if args.no_check else check_grid(grid, device, args.band_rows)
                    torch.cuda.empty_cache()  # the check's GPU grid
                    all_identical &= identical is not False
                    lock = round(grid.register_s / host_gib, 4) if grid.pinned else ""
                    locked = f", locked in {lock} s/GiB" if grid.pinned else ""
                    print(f"N={n} {host} {layout}: {host_gib:.2f} GiB{locked}, bit identical {identical}",
                          flush=True)
                    for axis in args.axes:
                        bounds = band_bounds(n, args.band_rows)
                        if host == "pageable" and args.pageable_bands:
                            bounds = bounds[:args.pageable_bands]
                        band_bytes = [_numel(grid.band_shape(axis, a, b)) * grid.data.element_size()
                                      for a, b in bounds]
                        both_span = None
                        for direction, beside in BAND_CASES:
                            if beside and kernel is None:
                                continue
                            launches = 0
                            if beside:
                                launches = min(MAX_LAUNCHES, math.ceil(1.25 * both_span / kernel_ms) + 2)
                            records = time_case(grid, axis, bounds, direction, device, args.rounds,
                                                kernel if beside else None, launches)
                            row = dict(fixed, tokens=n, bands=len(bounds), host_memory=host, layout=layout,
                                       tile=args.tile if layout == "tiles" else "", axis=axis,
                                       method=METHOD[layout, axis],
                                       segments_per_band=len(grid.segments(axis, *bounds[0])),
                                       direction=direction, beside_kernel="triangle_attention" if beside else "none",
                                       rounds=len(records), bit_identical=identical, host_gib=round(host_gib, 4),
                                       lock_s_per_gib=lock,
                                       issue_ms=_round(statistics.median(r["issue_ms"] for r in records), 2))
                            text = []
                            for name in ("to_gpu", "to_host"):
                                if name in records[0]:
                                    mid, low, high = _rate(sum(band_bytes), [r[name] for r in records])
                                    row.update({f"{name}_gib_per_s": _round(mid), f"{name}_min": _round(low),
                                                f"{name}_max": _round(high)})
                                    text.append(f"{name} {mid:.2f} GiB/s")
                            span = statistics.median(r["span"] for r in records)
                            if direction == "both":
                                row["both_gib_per_s"] = _round(2 * sum(band_bytes) / 2**30 / (span / 1e3))
                                text.append(f"together {row['both_gib_per_s']} GiB/s")
                                if not beside:
                                    both_span = span
                            if beside:
                                beside_ms = statistics.median(r["kernel_ms"] for r in records)
                                cover = min(r["cover"] for r in records)
                                row.update(kernel_launches=launches, kernel_ms_alone=_round(kernel_ms),
                                           kernel_ms_beside=_round(beside_ms), kernel_cover=_round(cover))
                                text.append(f"kernel {beside_ms:.2f} ms beside, {kernel_ms:.2f} ms alone, "
                                            f"covers {cover:.0%} of the copies")
                            writer.writerow(row)
                            f.flush()
                            print(f"N={n} {host:8s} {layout:5s} {axis:7s} {direction:7s} "
                                  f"{'beside' if beside else 'alone':6s} {', '.join(text)}", flush=True)
                    grid.close()
                    del grid
                    gc.collect()
            del kernel
            torch.cuda.empty_cache()
    print(f"wrote {out}")
    if not all_identical:
        print("FAIL: a band did not come back bit for bit")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "bands":
        return bands_main(argv[1:])
    whole_main(argv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
