"""Collect NCCL launch results with transport, link and submission evidence.

Use each group's latest launch; keep earlier rows as superseded. Bandwidth
bounds invert the recorded time percentiles. A missing transport fails and
timeouts never imply OOM. Commands and output options: README.md.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import re
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("nccl_probe_collect", REPO / "benchmarks" / "run" / "nccl_probe.py")
probe = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(probe)

OUT = REPO / "benchmarks/figures/data/multigpu-pcie/nccl_pair_rates.csv"
LINK = {("fuse", "27:00.0"): (5, 16), ("fuse", "38:00.0"): (2, 16), ("fuse", "98:00.0"): (4, 16),
        ("fuse", "A8:00.0"): (4, 16), ("ja", None): (4, 16)}
COLUMNS = ["cluster", "node", "job", "commit", "ranks", "pair", "buses", "gpus", "numa_nodes", "binding", "arm",
           "arm_env", "operation", "direction", "label", "message_bytes", "size_bytes", "kit_size", "warmup_runs",
           "timed_runs", "median_s", "p25_s", "p75_s", "min_s", "max_s", "algbw_gbps", "busbw_gbps", "busbw_lo_gbps",
           "busbw_hi_gbps", "busbw_min_gbps", "busbw_max_gbps", "transport", "transport_detail", "transport_all", "channels", "p2p_level", "nccl_version", "torch_version",
           "cuda_version", "driver", "link_ok", "link_detail", "other_users", "start", "end", "record", "sockets",
           "modified_tracked_files"]


def expected_link(cluster, bus):
    return LINK.get((cluster, bus)) or LINK.get((cluster, None))


def slurm_facts(log):
    """(commit, node, modified tracked files, text) from a job's Slurm log, as nccl_probe.sh prints them. The count is
    empty for a log that predates its line."""
    text = log.read_text(errors="replace") if log.exists() else ""
    commit = re.search(r"^== commit (\S+) of ", text, re.M)
    node = re.search(r"^== job \S+ on ([^:\s]+):", text, re.M)
    modified = re.search(r"^== tracked files changed in \S+: (\S+)", text, re.M)
    return ((commit.group(1) if commit else ""), (node.group(1) if node else ""),
            (modified.group(1) if modified else ""), text)


def gpu_names(path):
    """{bus: (name, driver)} from the monitor's gpu_<job>.txt."""
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 5 and parts[0].isdigit():
                out[probe.short_bus(parts[3])] = (parts[1], parts[4])
    return out


def link_check(cluster, samples, buses, lo, hi):
    """(link_ok, detail) for the samples in (lo, hi] of the monitor's CSV, per bus of the launch."""
    window = samples[lo:hi]
    verdicts, detail = [], []
    for bus in buses:
        gen, width = expected_link(cluster, bus)
        mine = [r for r in window if probe.short_bus(r["pci.bus_id"]) == bus]
        busy = [r for r in mine if r["pstate"] == "P0" and float(r["utilization.gpu"]) >= 50]
        low = [r for r in busy if int(r["pcie.link.gen.current"]) < gen or int(r["pcie.link.width.current"]) < width]
        verdicts.append("no" if low else "yes" if busy else "unchecked")
        detail.append(f"{bus} {len(mine)} samples, {len(busy)} busy, {len(low)} below generation {gen} x{width}")
    ok = "no" if "no" in verdicts else "unchecked" if "unchecked" in verdicts else "yes"
    return ok, "; ".join(detail)


def other_users(node_log, job, start, end):
    """Other users' jobs that the node log shows between start and end."""
    if not node_log.exists():
        return ""
    t0, t1 = datetime.fromisoformat(start), datetime.fromisoformat(end)
    when, rows, mine = None, [], None
    for line in node_log.read_text().splitlines():
        if line.startswith("== "):
            try:
                when = datetime.fromisoformat(line[3:].strip())
            except ValueError:
                when = None
            continue
        f = line.split()
        if len(f) >= 8 and f[0].isdigit():
            if f[0] == str(job):
                mine = f[1]
            elif when is not None and t0 <= when <= t1:
                rows.append(f)
    return ";".join(sorted({f"{f[0]} {f[1]} {f[3]} {f[5]}" for f in rows if f[1] != mine}))


def submitted_jobs(folders):
    """{job: (-J name, record file name)} from the queue records in the folders (not their subfolders): each
    <queue>.submitted of throttle_submit.sh, one row per job with its time, job, queue line and sbatch command
    (throttle_submit.sh:173), and each <queue>.chain_<stamp>.tsv of queue_to_chain.sh, one row per job with its time,
    job, -J name and the job it waits for."""
    jobs = {}
    for folder in folders:
        for path in sorted(Path(folder).glob("*.submitted")):
            for row in csv.reader(open(path, newline=""), delimiter="\t"):
                name = re.search(r" -J (\S+)", row[3]) if len(row) >= 4 and row[1].isdigit() else None
                if name:
                    jobs[row[1]] = (name.group(1), path.name)
        for path in sorted(Path(folder).glob("*.chain_*.tsv")):
            for row in csv.reader(open(path, newline=""), delimiter="\t"):
                if len(row) >= 3 and row[1].isdigit():
                    jobs[row[1]] = (row[2], path.name)
    return jobs


def record_of(jobs, job, name, warnings):
    """The record of a row's job: the record's file name, "mismatch" when the record names the job under another -J,
    or "none"."""
    got = jobs.get(str(job))
    if not jobs:   # no record at all: one warning for the whole collection names it
        return "none"
    if got is None:
        warnings.append(f"job {job} ({name}) is in no queue record")
        return "none"
    if got[0] != name:
        warnings.append(f"job {job} ran as {got[0]} in {got[1]}, not as {name}")
        return "mismatch"
    return got[1]


def collect(cluster, root, jobs=None, warnings=None):
    """(rows, notes) of one job folder, with the record of each row's job in the queue records ``jobs``. A row without
    its record adds a line to ``warnings``."""
    root = Path(root).resolve()   # a run given as "." still names its job (-J) and the Slurm log beside it
    jobs = {} if jobs is None else jobs
    warnings = [] if warnings is None else warnings
    rows, notes, launches = [], [], {}
    for tsv in sorted(root.glob("arms_*.tsv")):
        job = tsv.stem.split("_", 1)[1]
        with open(tsv, newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                key = (r["label"], r["arm"])
                if key in launches:
                    notes.append(f"{cluster} {r['label']} {r['arm']}: job {launches[key][0]} superseded by job {job}")
                launches[key] = (job, r)
    for (label, arm), (job, r) in launches.items():
        commit, node, modified, slurm = slurm_facts(root.parent / f"slurm-{job}.out")
        if r["exit"] != "0":
            kind = "out of memory" if re.search(r"out of memory", slurm, re.I) else "error"
            notes.append(f"{cluster} job {job} {label} {arm} on {r['buses']}: exit {r['exit']}, class {kind}; no row")
            continue
        folder = root / f"{label}_{arm}"
        result = json.loads((folder / "result.json").read_text())
        if not datetime.fromisoformat(r["start"]) <= datetime.fromisoformat(result["start"]) \
                <= datetime.fromisoformat(r["end"]):
            raise SystemExit(f"FAIL: {folder}/result.json started {result['start']}, outside the launch of job {job}")
        t = probe.transports(folder)
        mon = root / "monitor"
        samples = []
        if (mon / f"gpu_{job}.csv").exists():
            with open(mon / f"gpu_{job}.csv", newline="") as f:
                samples = list(csv.DictReader(f, skipinitialspace=True))
        buses = result["buses"]
        ok, detail = link_check(cluster, samples, buses, int(r["samples_from"]), int(r["samples_to"]))
        names = gpu_names(mon / f"gpu_{job}.txt")
        users = other_users(mon / f"node_{job}.log", job, r["start"], r["end"])
        n = result["ranks"]
        for op in result["ops"]:
            kind = "collective" if op["op"] == "all_gather" else "p2p"
            if not t[kind]:
                raise SystemExit(f"FAIL: {folder}: no {kind} transport in the INFO logs for its {op['op']} rows")
            lo = probe.rates(op["op"], op["message_bytes"], n, op["p75_s"])[1]
            hi = probe.rates(op["op"], op["message_bytes"], n, op["p25_s"])[1]
            low = probe.rates(op["op"], op["message_bytes"], n, op["max_s"])[1]
            high = probe.rates(op["op"], op["message_bytes"], n, op["min_s"])[1]
            rows.append(dict(
                cluster=cluster, node=node or result["hostname"], job=job, commit=commit, ranks=n, pair=label,
                buses="+".join(buses), gpus="+".join(names.get(b, ("", ""))[0] for b in buses),
                numa_nodes="+".join(str(x) for x in result["numa_nodes"]), binding="+".join(result["binding"]),
                arm=arm, arm_env=" ".join(f"{k}={v}" for k, v in result["arm_env"].items()) or "default",
                operation=op["op"], direction=op["direction"], label=op["label"], message_bytes=op["message_bytes"],
                size_bytes=op["size_bytes"], kit_size=op["kit_size"], warmup_runs=result["warmup_runs"],
                timed_runs=result["timed_runs"], median_s=op["median_s"], p25_s=op["p25_s"], p75_s=op["p75_s"],
                min_s=op["min_s"], max_s=op["max_s"], algbw_gbps=op["algbw_gbps"], busbw_gbps=op["busbw_gbps"],
                busbw_lo_gbps=round(lo, 4), busbw_hi_gbps=round(hi, 4), busbw_min_gbps=round(low, 4),
                busbw_max_gbps=round(high, 4), transport=t[kind],
                transport_detail=t[f"{kind}_detail"], transport_all=t["all"], channels=t[f"{kind}_channels"], p2p_level=t["p2p_level"],
                nccl_version=t["nccl_version"] or result["versions"]["nccl"], torch_version=result["versions"]["torch"],
                cuda_version=result["versions"]["cuda"], driver=next((v[1] for v in names.values()), ""),
                link_ok=ok, link_detail=detail, other_users=users, start=r["start"], end=r["end"],
                record=record_of(jobs, job, root.name, warnings),
                sockets="+".join("none" if x is None else str(x) for x in result.get("sockets") or []),
                modified_tracked_files=modified))
    return rows, notes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", action="append", required=True, metavar="CLUSTER=DIR",
                    help="a cluster (fuse or ja) and the mirror of one job's NCCL_PROBE_ROOT; repeatable")
    ap.add_argument("--records", nargs="*", default=[], metavar="DIR",
                    help="the folders of the queue records (<queue>.submitted, <queue>.chain_<stamp>.tsv)")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    jobs = submitted_jobs(a.records)
    rows, notes, warnings = [], [], []
    if not jobs:
        warnings.append("no queue record under --records: every row's record is none")
    for item in a.run:
        cluster, _, folder = item.partition("=")
        if cluster not in ("fuse", "ja") or not folder:
            ap.error(f"--run {item}: not fuse=DIR or ja=DIR")
        r, n = collect(cluster, folder, jobs, warnings)
        rows += r
        notes += n
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows into {out}")
    for x in notes:
        print(f"NOTE {x}")
    for x in dict.fromkeys(warnings):
        print(f"WARN: {x}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
