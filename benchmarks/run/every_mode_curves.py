"""Collect every-mode memory and time curves from the supplied measurement CSVs.

Values retain their source text, row, job, commit, card and framework counter.
Each curve uses its declared workload and longest input; a missing point stops collection.
The ordered comparison summarizes absolute values, never cross-job time ratios.

See README.md for the input files and output options.
"""

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

FIGURES = Path(__file__).resolve().parents[2] / "benchmarks" / "figures" / "data" / "streamfold"
OUT = FIGURES / "every_mode_curves.csv"
TR = FIGURES / "timing_of_record_h100.csv"
TS = FIGURES / "timing_store_offload_whole_h100.csv"
A1T = FIGURES / "timing_of_record_a100.csv"
GRID = (1024, 2048, 4096, 6144, 8192, 10240)
EVERY_PHASE = "diffusion,confidence,template,trunk,chained"
STORE_AFTER_TRUNK = "S-offload-pair-diffusion-confidence"
OFFICIAL = ("C-docker", "E-docker")

# (GPU, configuration ID): (longest input, its source). The H100 inputs are those of 02-length that the gate's grid
# table names. The A100 inputs come from the gate's searches and time runs, each the largest fit at its settings.
LONGEST = {
    ("H100", "S"): (5632, "02-results/02-length.md, the gate's grid table"),
    ("H100", "S-offload-pair-diffusion"): (5888, "02-results/02-length.md, the gate's grid table"),
    ("H100", "S-offload-pair-trunk-diffusion-confidence"): (6528, "02-results/02-length.md, the gate's grid table"),
    ("H100", STORE_AFTER_TRUNK): (6528, "02-results/02-length.md, the gate's grid table"),
    ("H100", "S-recompute"): (8192, "02-results/02-length.md, the gate's grid table"),
    ("H100", "S-recompute-offload-pair-diffusion"): (9472, "02-results/02-length.md, the gate's grid table"),
    ("H100", "S-recompute-offload-pair-trunk-diffusion-confidence"): (11392, "02-results/02-length.md, the gate's grid table"),
    ("H100", "C-docker"): (5376, "02-results/02-length.md, the gate's grid table"),
    ("H100", "E-docker"): (7680, "the longest completed run of the gate's grid table, a fit at 200 steps"),
    ("A100", "S"): (3840, "ceiling_probes_a100_records.csv, bracket [3840, 3968)"),
    ("A100", "S-offload-pair-diffusion"): (3968, "ceiling_probes_a100_records.csv, gate 11's search, bracket [3968, 4096)"),
    ("A100", "S-offload-pair-trunk-diffusion-confidence"): (4352, "ceiling_probes_a100_records.csv, gate 11's search, bracket [4352, 4480)"),
    ("A100", STORE_AFTER_TRUNK): (4352, "ceiling_probes_a100_records.csv, gate 11's search, bracket [4352, 4480)"),
    ("A100", "S-recompute"): (5632, "ceiling_probes_a100_records.csv, bracket [5632, 5760)"),
    ("A100", "S-recompute-offload-pair-diffusion"): (6400, "ceiling_probes_a100_records.csv, bracket [6400, 6528)"),
    ("A100", "S-recompute-offload-pair-trunk-diffusion-confidence"): (7552, "ceiling_probes_offload_limits.csv, 1-pass bracket [7552, 7680)"),
    ("A100", "C-docker"): (3584, "timing_of_record_a100.csv, gate 11's time job at 1 pass and 200 steps, "
                                 "bracket [3584, 3712)"),
    ("A100", "E-docker"): (5120, "timing_of_record_a100.csv, the longest completed run at 1 pass and 20 steps"),
}
# The points of a curve that are failures on the basis: (GPU, configuration ID, tokens). Official AF3 on the A100
# card fails at 3712 tokens at 1 trunk pass and 200 steps, the grid point of the gate's table.
FAILURES = {("A100", "C-docker", 3712)}
BASIS = {"H100": dict(bus="00000000:27:00.0", passes=3, steps=200),
         "A100": dict(bus="00000000:61:00.0", passes=1, steps=200)}
STEPS = {("A100", "E-docker"): 20}  # unified memory on the A100 runs 20 steps (the gate's Settings)
# The commit of each curve's runs, as its source file names it (the gate's Settings): dc950fc5 for store mode's
# offloads that only it holds, and ad869c4c, or its equal 146e64aa on the A100, for the rest.
STORE_OFFLOADS = {("H100", "S-offload-pair-diffusion"), ("H100", "S-offload-pair-trunk-diffusion-confidence"), ("H100", STORE_AFTER_TRUNK),
                  ("A100", "S-offload-pair-trunk-diffusion-confidence"), ("A100", STORE_AFTER_TRUNK)}
COMMIT = {key: "dc950fc" if key in STORE_OFFLOADS else {"H100": "ad869c4", "A100": "146e64a"}[key[0]]
          for key in LONGEST}
# The A100 curve of unified memory takes 4352 tokens in place of 4096, the length of its bridge (the gate's
# Introduction, "grid")
SWAP = {("A100", "E-docker"): {4096: 4352}}
COLS = ["gpu", "configuration", "tokens", "steps", "trunk_passes", "quantity", "value", "unit", "counter", "status",
        "failure_class", "job", "commit", "pci_bus", "source_file", "source_row"]


def configuration(r):
    """The configuration ID of a row of the H100 time files. Each phases column must agree with its ID: the pair in
    host memory in every phase, or in the diffusion and confidence phases only."""
    phases = {STORE_AFTER_TRUNK: "diffusion,confidence", "S-offload-pair-trunk-diffusion-confidence": EVERY_PHASE}
    assert (r["configuration"] not in phases
            or r["offload_whole_phases"] == phases[r["configuration"]]), r
    return r["configuration"]


def runs():
    """Every run of the source files, as a dict of the columns of the curves file and its three values."""
    out = []
    for path in (TR, TS):
        for line, r in enumerate(csv.DictReader(open(path, newline="")), start=2):
            out.append(dict(
                gpu="H100", configuration=configuration(r), tokens=int(r["tokens"]), steps=int(r["steps"]),
                trunk_passes=int(r["trunk_passes"]), samples=r["samples"], pci_bus=r["pci_bus"], status=r["status"],
                failure_class=r.get("failure_class", ""), job=r["job"], commit=r["commit"], timing=r["timing"],
                values=(r["allocated_peak_gib"], r["reserved_peak_gib"], r["whole_run_s"]), source_file=path.name,
                source_row=line))
    for line, r in enumerate(csv.DictReader(open(A1T, newline="")), start=2):
        out.append(dict(
            gpu="A100", configuration=r["configuration"], tokens=int(r["N"]), steps=int(r["steps"]),
            trunk_passes=int(r["trunk passes"]), samples=r["samples"], pci_bus=r["pci bus"], status=r["status"],
            failure_class=r["failure class"], job=r["job"], commit=r["commit"], timing=r["timed forward"],
            values=(r["allocated or in-use peak GiB"], r["reserved or pool GiB"], r["whole run s"]),
            source_file=A1T.name, source_row=line))
    return out


def points(gpu, cid):
    longest, _ = LONGEST[(gpu, cid)]
    swap = SWAP.get((gpu, cid), {})
    pts = [swap.get(n, n) for n in GRID if n < longest] + [longest]
    return pts + sorted(n for g, c, n in FAILURES if (g, c) == (gpu, cid))


def on_basis(r, gpu, cid, n):
    """A run of this point on its GPU's basis: the card, 1 sample, the trunk passes, the steps and the curve's commit,
    and for StreamFold a warm run (the second forward of one process). Official AF3 times its first execution after
    compilation."""
    basis = BASIS[gpu]
    key = (r["gpu"], r["configuration"], r["tokens"], r["steps"], r["trunk_passes"], r["pci_bus"], r["samples"],
           r["commit"])
    if key != (gpu, cid, n, STEPS.get((gpu, cid), basis["steps"]), basis["passes"], basis["bus"], "1",
               COMMIT[(gpu, cid)]):
        return False
    if cid in OFFICIAL:
        assert "execution" in r["timing"], r
    else:
        assert r["timing"].startswith("warm"), r
    return True


def build():
    rows, every = [], runs()
    for gpu, cid in LONGEST:
        counter = "XLA allocator peak and pool" if cid in OFFICIAL else "PyTorch allocated and reserved peaks"
        for n in points(gpu, cid):
            failure = (gpu, cid, n) in FAILURES
            mine = [r for r in every if on_basis(r, gpu, cid, n) and (r["status"] != "fit") == failure]
            if not mine:
                raise SystemExit(f"no run of {cid} at {n} tokens on the {gpu} basis")
            for r in mine:
                base = {k: r[k] for k in COLS if k in r}
                base["counter"] = counter
                if failure:
                    rows.append(dict(base, quantity="failure", value=r["failure_class"], unit=""))
                    continue
                for quantity, value, unit in zip(("allocated_peak", "reserved_peak", "whole_run_time"), r["values"],
                                                 ("GiB", "GiB", "s")):
                    assert value != "", (cid, n, r["job"], quantity)
                    rows.append(dict(base, quantity=quantity, value=value, unit=unit))
    return rows


COMPARISON_ORDER = ("C-docker", "E-docker", "S", "S-offload-pair-diffusion", "S-offload-pair-trunk-diffusion-confidence", STORE_AFTER_TRUNK,
                    "S-recompute", "S-recompute-offload-pair-diffusion", "S-recompute-offload-pair-trunk-diffusion-confidence")


def _statistics(values: list[float]) -> tuple[float | str, float | str, float | str]:
    if not values:
        return "", "", ""
    if not all(math.isfinite(value) for value in values):
        raise ValueError("comparison contains a non-finite value")
    return statistics.median(values), min(values), max(values)


def comparison_rows(rows: list[dict[str, str | int | float]], tokens: int = 2048) -> list[dict[str, str | int | float]]:
    """Ordered memory/time summaries, with separate counters and no cross-job ratios.

    One source row is one run, regardless of its three quantity rows. Compilation and recorded wall time come
    from that source row. A missing duration stays blank, not zero. This reads only repository CSVs.
    """
    sources = {(path.name, line): r for path in (TR, TS, A1T)
               for line, r in enumerate(csv.DictReader(path.open(newline="")), start=2)}
    out = []
    quantities = {"allocated_peak", "reserved_peak", "whole_run_time"}
    for gpu in BASIS:
        for cid in COMPARISON_ORDER:
            point = [r for r in rows if (r["gpu"], r["configuration"], int(r["tokens"]), r["status"]) ==
                     (gpu, cid, tokens, "fit")]
            settings = {(int(r["steps"]), int(r["trunk_passes"]), r["counter"], r["pci_bus"]) for r in point}
            if len(settings) != 1:
                raise ValueError(f"missing or mixed comparison settings: {gpu}, {cid}, {tokens}")
            steps, passes, counter, bus = settings.pop()
            runs = defaultdict(dict)
            for r in point:
                key = (r["source_file"], int(r["source_row"]))
                if r["quantity"] in runs[key]:
                    raise ValueError(f"duplicate comparison quantity: {key}, {r['quantity']}")
                runs[key][r["quantity"]] = float(r["value"])
            if any(set(run) != quantities for run in runs.values()):
                raise ValueError(f"missing comparison quantities: {gpu}, {cid}, {tokens}")
            metadata = [sources[key] for key in sorted(runs)]
            samples = {int(r["samples"]) for r in metadata}
            if len(samples) != 1:
                raise ValueError(f"mixed comparison sample settings: {gpu}, {cid}, {tokens}")
            official = cid in OFFICIAL
            summary = dict(gpu=gpu, configuration=cid, tokens=tokens, samples=samples.pop(), trunk_passes=passes,
                           steps=steps, accepted_runs=len(runs), distinct_jobs=len({r["job"] for r in metadata}),
                           counter=counter, pci_bus=bus,
                           execution_scope="first execution after compilation" if official else
                                           "second forward after warmup")
            prefixes = (("pytorch_allocated", "allocated_peak", not official),
                        ("pytorch_reserved", "reserved_peak", not official),
                        ("xla_allocator_peak", "allocated_peak", official),
                        ("xla_pool", "reserved_peak", official), ("execution", "whole_run_time", True))
            for prefix, quantity, applies in prefixes:
                values = [run[quantity] for run in runs.values()] if applies else []
                unit = "s" if prefix == "execution" else "gib"
                for statistic, value in zip(("median", "min", "max"), _statistics(values)):
                    summary[f"{prefix}_{statistic}_{unit}"] = value
            for prefix, field in (("compilation", "compile_s"), ("recorded_wall", "wall_s")):
                values = [float(value) for r in metadata if (value := r.get(field, r.get(field.replace("_", " "), "")))]
                for statistic, value in zip(("median", "min", "max"), _statistics(values)):
                    summary[f"{prefix}_{statistic}_s"] = value
                summary[f"{prefix}_count"] = len(values)
            summary["source_rows"] = ";".join(f"{file}:{line}" for file, line in sorted(runs))
            summary["jobs"] = ";".join(sorted({r["job"] for r in metadata}))
            summary["commits"] = ";".join(sorted({r["commit"] for r in metadata}))
            out.append(summary)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=OUT, help=f"the CSV to write (default {OUT})")
    parser.add_argument("--summary-out", type=Path, help="also write the ordered 2048-token memory/time comparison")
    args = parser.parse_args()
    rows = build()
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")
    if args.summary_out:
        summary = comparison_rows(rows)
        with args.summary_out.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(summary[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(summary)
        print(f"wrote {len(summary)} comparison rows to {args.summary_out}")


if __name__ == "__main__":
    main()
