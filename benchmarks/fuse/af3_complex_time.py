#!/usr/bin/env python3
"""Collect paired official AF3 and StreamFold complex cold/warm records.

Accept only fitting, isolated runs with the required card/link evidence.
Official cold time includes compilation; weight loading is excluded. See README.md.
"""

import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_SPEC = importlib.util.spec_from_file_location("tier1_stage1", HERE / "tier1_stage1.py")
stage1 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(stage1)

OUT = stage1.OUT / "tier1_af3_complex_time_h100.csv"
ARMS = ("C-docker", "S-recompute-offload-whole")   # official AF3 first, as the queue line names them
KINDS = ("cold", "warm")
LINK = "generation 5 x16"   # the link of the H100 of record (SF_EXPECT_LINK=5:16 on the queue line)
COLUMNS = ["gpu", "job", "queue_line", "configuration", "input", "N", "samples", "trunk_passes", "steps", "run_kind",
           "compile_s", "time_s", "status", "run_exit", "link_ok", "link_text", "pci_bus", "node", "commit",
           "modified_tracked_files", "job_end", "accepted", "reasons"]


class RunFolder(stage1.Gpu):
    """One complex folder of the job's run folder, read as tier1_stage1 reads a GPU's mirror. The record names each
    job's -J name, so the queue file joins it to its line (tier1_stage1.read_submitted). The Slurm log sits one
    folder up and serves every complex."""

    def __init__(self, folder, queue, record, slurm_logs):
        self.key, self.mirror = "h100", Path(folder)
        self.parts = stage1.read_parts(queue)
        subs = stage1.read_submitted(record, queue=queue)
        self.queues = [(Path(queue).name, self.parts, subs)]
        self.subs = {job: dict(s, part=self.parts.get(s["line"], ""), order=(0, s["line"]), queue_line=s["line"])
                     for job, s in subs.items()}
        self.sacct = {}
        self.files = stage1.index_files(folder)
        for key, paths in slurm_logs.items():
            self.files[key] = paths
        self.probes, self.other_jobs = stage1.load_probes(self.key, folder, self.subs)
        self.facts = {}


def rows_of(mirror, queue, record):
    mirror = Path(mirror)
    logs = {k: v for k, v in stage1.index_files(mirror).items() if k[0] == "slurm" and v[0].parent == mirror}
    rows = []
    for folder in sorted(p.parent for p in mirror.glob("*/runs_*.tsv")):
        for r in stage1.timing_rows(RunFolder(folder, queue, record, logs)):
            if r["configuration"] not in ARMS:
                raise SystemExit(f"{folder}: run {r['run_id']} is no configuration of this comparison")
            if r["run_kind"] != "both":
                raise SystemExit(f"{folder}: run {r['run_id']} ran {r['run_kind']}, not cold and warm in one process")
            reasons = [x for x in r["reasons"].split(" | ") if not x.startswith("a peak check")]
            accepted = r["accepted"]
            if r["expected_link"] != LINK:
                accepted = "no"
                reasons.append(f"the run expected {r['expected_link'] or 'no link'}, not {LINK}")
            for kind in KINDS:
                rows.append(dict(
                    {k: r[k] for k in ("gpu", "job", "queue_line", "configuration", "input", "N", "samples",
                                       "trunk_passes", "steps", "status", "run_exit", "link_text", "pci_bus", "node",
                                       "commit", "modified_tracked_files", "job_end")},
                    run_kind=kind, compile_s=r["compile_s"] if kind == "cold" else "",
                    time_s=r["cold_s"] if kind == "cold" else r["execute_s"],
                    link_ok="yes" if r["link_accepted"] == "yes" and r["expected_link"] == LINK else "no",
                    accepted=accepted, reasons=" | ".join(reasons)))
    return sorted(rows, key=lambda r: (int(r["N"]), ARMS.index(r["configuration"]), KINDS.index(r["run_kind"])))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mirror", help="the mirror of the job's run folder, with one folder per complex")
    ap.add_argument("queue", help="the queue file of the job")
    ap.add_argument("record", help="the queue's record: time, job ID, -J name and queue line")
    ap.add_argument("--out", default=str(OUT), help="the CSV file to write (default: %(default)s)")
    a = ap.parse_args(argv)
    rows = rows_of(a.mirror, a.queue, a.record)
    stage1.write(Path(a.out), COLUMNS, rows)
    runs = len(rows) // len(KINDS)
    print(f"{runs} runs, {len(rows)} rows, {sum(r['accepted'] == 'yes' for r in rows)} accepted, into {a.out}")
    for r in rows:
        print(f"  {r['input']} {r['N']} {r['configuration']} {r['run_kind']}: {r['time_s']} s"
              + (f" (compile {r['compile_s']} s)" if r["compile_s"] else "") + f", accepted {r['accepted']}")
    expected = len(ARMS) * 3
    if runs != expected:
        print(f"PROBLEM {runs} runs of the {expected} that the queue line names")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
