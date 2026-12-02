"""Collect paired prefetch-off/on runs with their batch checks and failure provenance.

Each ratio pairs medians within one job on one card; labels summarize the jobs' ratios.
CSV rows retain missing timed runs, distinguish wall-time failures from OOM and verify batch SHA-256.
Output comparisons and queue provenance are required when the recorded protocol calls for them.

See README.md for the run-folder layout, batch remapping and CSV output.
"""

import argparse
import csv
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

SUMMARY = re.compile(r"SUMMARY[^:]*: (\d+)/(\d+) arrays bit identical")
# The whole SUMMARY line of compare_outputs.py: the arrays, the largest difference if any, and the atom positions.
FULL_SUMMARY = re.compile(r"^SUMMARY [^:]*: (\d+)/(\d+) arrays bit identical; (?:largest max abs diff (\S+) in (\S+); )?"
                          r"(?:atom positions max abs diff (\S+)|(atom positions missing))\s*$", re.M)
BATCH = re.compile(r"^batch (\S+) sha256 ([0-9a-f]{64})\s*$", re.M)
BATCH_PREFIX = "/mnt/fuse4_data/tae/bench_v2"  # where the batches sit on fuse
# The lines of job.txt that prefetch_onoff.sh writes (:140-147): the job, its commit, its order and settings, its GPUs
# and its CPU bind.
JOB_HEAD = re.compile(r"^job (\S+) label (\S+) node (\S+) SF_NODE \S+ SF_CARD (\S+)", re.M)
JOB_COMMIT = re.compile(r"^commit ([0-9a-f]+) modified (\d+)\s*$", re.M)
JOB_ORDER = re.compile(r"^order ([01](?:\+[01])*) samples (\d+) recycles (\d+) steps (\d+) outputs ([01])\s*$", re.M)
JOB_BUS = re.compile(r"^gpus \d+ bus (\S+)", re.M)
JOB_BIND = re.compile(r"^job_cpus \S+ bind (.+?)\s*$", re.M)
# Slurm's line when it stops a job, as benchmarks/fuse/timing_record_collect.py reads it, and the script's last line
# (prefetch_onoff.sh:192).
SLURM_STOP = re.compile(r"\*\*\* JOB \d+ ON \S+ CANCELLED AT (\S+)( DUE TO TIME LIMIT)? \*\*\*")
SCRIPT_END = re.compile(r"^== \S+ exit \d+\s*$", re.M)
# The -J name of an sbatch line of queue.txt, and the throttle's tag of a job (queue_to_chain.sh:14-16).
QUEUE_NAME = re.compile(r"\s(?:-J\s+|--job-name[=\s])(\S+)")
SUBMIT_TAG = re.compile(r"Comment=thr:\S*:(\d+)")
NEIGHBOUR_FIELDS = {"job": r"JobId=(\d+)", "name": r"JobName=(\S+)", "node": r"(?:^|\s)NodeList=(\S+)",
                    "index": r"GRES=\S*\(IDX:([^)]+)\)", "start": r"(?:^|\s)StartTime=(\S+)"}
COLUMNS = ["label", "tokens", "run_bucket", "jobs", "runs off/on", "off median s", "on median s", "off/on whole",
           "off trunk s", "on trunk s", "off/on trunk", "bit identity"]
CSV_COLUMNS = ["complex", "tokens", "run_bucket", "prefetch_depth", "prefetch", "run_order", "whole_s", "trunk_s",
               "diffusion_s", "confidence_s", "warmup_forward_s", "allocated_peak_gib", "reserved_peak_gib",
               "peak_phase", "mode", "offload_whole", "offload_pair", "samples", "trunk_passes", "steps", "allocator",
               "cuda_graph", "gpu", "node", "card", "bus", "cpu_bind", "exit", "status", "failure_class", "bit_identity",
               "other_jobs_on_node", "job", "queue_line", "commit", "modified_tracked_files", "batch_sha256"]


def offload_whole(status):
    """The column offload_whole of a status: its own key from before the offload list, else whether the list ran the
    bands of the whole-run offload, a pinned pair item or --sampler-bands on (official_model.py, sampler_bands)."""
    return status["offload_whole"] if "offload_whole" in status else status.get("sampler_bands")


def median(values):
    return statistics.median(values) if values else float("nan")


def read_job(folder):
    """The timed runs of one job folder, as dicts, and the verdict of its comparison."""
    job_txt = folder / "job.txt"
    if job_txt.exists():
        gpus = re.search(r"^gpus (\d+)", job_txt.read_text(), re.M)
        if gpus and gpus.group(1) != "1":
            raise SystemExit(f"FAIL: {folder} saw {gpus.group(1)} GPUs, not 1")
    runs = []
    with open(folder / "runs.tsv", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["kind"] != "time":
                continue
            path = Path(row["status"])
            status = json.loads((folder / path.name).read_text()) if (folder / path.name).exists() else {}
            if status and status.get("prefetch_depth") != int(row["prefetch_depth"]):
                raise SystemExit(f"FAIL: {folder / path.name} records prefetch_depth {status.get('prefetch_depth')}, "
                                 f"not {row['prefetch_depth']} as runs.tsv does")
            runs.append(dict(row, status_record=status))
    compare = folder / "compare.txt"
    match = SUMMARY.search(compare.read_text()) if compare.exists() else None
    verdict = ("no outputs compared" if match is None else
               "identical" if match[1] == match[2] and int(match[2]) > 0 else f"{match[1]}/{match[2]} arrays identical")
    return runs, verdict


def table(root):
    """The rows of the table, one per label, each a dict of COLUMNS."""
    labels = {}
    for runs_tsv in sorted(Path(root).glob("*_j*/runs.tsv")):
        runs, verdict = read_job(runs_tsv.parent)
        if runs:
            labels.setdefault(runs[0]["label"], []).append((runs, verdict))
    rows = []
    for label, jobs in labels.items():
        whole, trunk, seconds = [], [], {0: [], 1: []}
        trunk_seconds = {0: [], 1: []}
        names, verdicts, record = [], [], {}
        for runs, verdict in jobs:
            fit = [r for r in runs if r["status_record"].get("status") == "fit"]
            by = {d: [r["status_record"]["execute_s"] for r in fit if int(r["prefetch_depth"]) == d] for d in (0, 1)}
            tr = {d: [r["status_record"]["phase_seconds"]["trunk"] for r in fit if int(r["prefetch_depth"]) == d]
                  for d in (0, 1)}
            if by[0] and by[1]:
                whole.append(median(by[0]) / median(by[1]))
            if tr[0] and tr[1]:
                trunk.append(median(tr[0]) / median(tr[1]))
            for d in (0, 1):
                seconds[d] += by[d]
                trunk_seconds[d] += tr[d]
            first = runs[0]
            names.append(f"{first['job']} ({first['node']} {first['card']} {first['bus']})")
            verdicts.append(f"{first['job']}: {verdict}")
            record = record or next((r["status_record"] for r in fit), {})
        rows.append({"label": label, "tokens": record.get("num_tokens"), "run_bucket": record.get("run_bucket"),
                     "jobs": ", ".join(names), "runs off/on": f"{len(seconds[0])}/{len(seconds[1])}",
                     "off median s": f"{median(seconds[0]):.1f}", "on median s": f"{median(seconds[1]):.1f}",
                     "off/on whole": f"{median(whole):.3f}", "off trunk s": f"{median(trunk_seconds[0]):.1f}",
                     "on trunk s": f"{median(trunk_seconds[1]):.1f}", "off/on trunk": f"{median(trunk):.3f}",
                     "bit identity": "; ".join(verdicts)})
    return rows


def batch_tokens(folder, batch_root=None):
    """The real tokens of the batch that ``job.txt`` of ``folder`` names, and its sha256, after the checks."""
    job_txt = folder / "job.txt"
    named = BATCH.search(job_txt.read_text()) if job_txt.exists() else None
    if named is None:
        raise SystemExit(f"FAIL: {job_txt} names no batch with its sha256")
    path, sha = named[1], named[2]
    if batch_root is not None and path.startswith(BATCH_PREFIX + "/"):
        path = str(Path(batch_root) / path[len(BATCH_PREFIX) + 1:])
    if not Path(path).is_file():
        raise SystemExit(f"FAIL: batch {path} is missing")
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != sha:
        raise SystemExit(f"FAIL: batch {path} has sha256 {digest.hexdigest()}, not {sha} as {job_txt} records")
    import pickle

    import numpy as np
    import zstandard

    with zstandard.open(path, "rb") as handle:
        payload = pickle.load(handle)
    tokens, mask = int(payload["num_tokens"]), int(np.asarray(payload["batch"]["seq_mask"]).sum())
    if tokens != mask:
        raise SystemExit(f"FAIL: batch {path} has num_tokens {tokens}, which differs from the {mask} tokens of its "
                         "seq_mask")
    return tokens, sha


def output_exits(folder):
    """``{side: exit}`` of the output folds, ``off`` and ``on``, that ``runs.tsv`` of ``folder`` records."""
    runs_tsv = folder / "runs.tsv"
    if not runs_tsv.exists():
        return {}
    with open(runs_tsv, newline="") as handle:
        return {row["run"]: row["exit"] for row in csv.DictReader(handle, delimiter="\t") if row["kind"] == "output"}


def bit_identity(folder, outputs=0, job=None):
    """The SUMMARY line of ``compare.txt`` of ``folder`` in words. Without ``compare.txt``: "not compared" for a job of
    ``outputs`` 0, which skips the output folds by plan. For ``outputs`` 1: the exit of each output fold in ``runs.tsv``,
    and how ``slurm-<job>.out`` ends (slurm_end) when a fold has no row. The collector stops when a fold has no row and
    the log gives no end, as the job may still run, and when both folds exited 0."""
    compare = folder / "compare.txt"
    if not compare.exists():
        if not outputs:
            return "not compared"
        exits = output_exits(folder)
        words = "; ".join(f"output {side} exit {exits[side]}" if side in exits else f"output {side} no row"
                          for side in ("off", "on"))
        if "off" in exits and "on" in exits:
            if exits["off"] == exits["on"] == "0":
                raise SystemExit(f"FAIL: both output folds of {folder} exited 0, but it has no compare.txt")
            return f"not compared: {words}"
        end = slurm_end(folder.parent, job)
        if end in ("no log", "no end"):
            raise SystemExit(f"FAIL: {folder} ran its output folds (outputs 1) and has no compare.txt: {words}, and "
                             f"slurm-{job}.out gives no end ({end})")
        return f"not compared: {words}; job {end}"
    match = FULL_SUMMARY.search(compare.read_text())
    if match is None:
        raise SystemExit(f"FAIL: {compare} has no full SUMMARY line")
    words = f"{match[1]}/{match[2]} arrays identical"
    if match[3]:
        words += f"; largest max abs diff {match[3]} in {match[4]}"
    if match[6]:
        return words + "; atom positions missing"
    positions = "0" if float(match[5]) == 0 else match[5]
    return words + f"; positions max abs diff {positions}"


def neighbours(root):
    """``{file: fields}`` of each ``scontrol_<job>_neighbor_*.txt`` in ``root``, our other jobs on the node."""
    found = {}
    for path in sorted(Path(root).glob("scontrol_*_neighbor_*.txt")):
        text = path.read_text()
        fields = {}
        for key, pattern in NEIGHBOUR_FIELDS.items():
            match = re.search(pattern, text)
            if match is None:
                raise SystemExit(f"FAIL: {path} holds no {key} ({pattern})")
            fields[key] = match[1]
        if path.name.split("_")[1] != fields["job"]:
            raise SystemExit(f"FAIL: {path} holds job {fields['job']}, not the job of its name")
        found[path] = fields
    return found


def job_record(folder):
    """The fields of ``job.txt`` of ``folder``: the job, label, node, card, bus, CPU bind and commit, the depths and the
    outputs flag of its ORDER line, and the settings."""
    job_txt = folder / "job.txt"
    text = job_txt.read_text() if job_txt.exists() else ""
    head, order, commit = JOB_HEAD.search(text), JOB_ORDER.search(text), JOB_COMMIT.search(text)
    for name, match in (("job", head), ("order", order), ("commit", commit)):
        if match is None:
            raise SystemExit(f"FAIL: {job_txt} has no {name} line")
    if commit[2] != "0":
        raise SystemExit(f"FAIL: {job_txt} records {commit[2]} modified tracked files, not 0")
    bus, bind = JOB_BUS.search(text), JOB_BIND.search(text)
    return {"job": head[1], "label": head[2], "node": head[3], "card": head[4], "bus": bus[1] if bus else "",
            "bind": bind[1] if bind else "", "commit": commit[1], "modified": int(commit[2]),
            "depths": [int(d) for d in order[1].split("+")],
            "samples": int(order[2]), "recycles": int(order[3]), "steps": int(order[4]), "outputs": int(order[5])}


def slurm_end(root, job):
    """How ``slurm-<job>.out`` in ``root`` ends: "time_limit" at Slurm's 'DUE TO TIME LIMIT' line, never out of memory,
    "cancelled" at another 'CANCELLED AT' line, "ended" at the script's last line, "no log" without the file, and
    "no end" otherwise, as the job may still run."""
    log = Path(root) / f"slurm-{job}.out"
    if not log.exists():
        return "no log"
    text = log.read_text(errors="replace")
    stop = SLURM_STOP.search(text)
    if stop:
        return "time_limit" if stop[2] else "cancelled"
    return "ended" if SCRIPT_END.search(text) else "no end"


def chain_jobs(root, folders):
    """``{job: name}`` of ``chain.tsv`` in ``root``, or None without one. Each job must have its folder among
    ``folders``, and each folder must be one of its jobs."""
    chain = Path(root) / "chain.tsv"
    if not chain.exists():
        return None
    jobs = {}
    for line in chain.read_text().splitlines():
        fields = line.split("\t")
        if len(fields) >= 3 and fields[1].isdigit():
            jobs[fields[1]] = fields[2]
    have = {folder.name.rpartition("_j")[2]: folder for folder in folders}
    for job, name in jobs.items():
        if job not in have:
            raise SystemExit(f"FAIL: job {job} ({name}) of {chain} has no folder in {root}: its log gives "
                             f"{slurm_end(root, job)}")
    for job, folder in have.items():
        if job not in jobs:
            raise SystemExit(f"FAIL: {folder} holds job {job}, which {chain} does not list")
    return jobs


def queue_lines(root, jobs):
    """``{job: "queue.txt:<line>"}`` of ``jobs``, ``{job: name}`` of ``chain.tsv``: the line of ``queue.txt`` in ``root``
    whose sbatch has the job's ``-J`` name, which must equal the throttle's tag of the job when its submit record
    exists."""
    queue = Path(root) / "queue.txt"
    if not queue.exists():
        raise SystemExit(f"FAIL: {queue} is missing, so the jobs of chain.tsv have no queue line")
    named = {}
    for number, line in enumerate(queue.read_text().splitlines(), 1):
        match = QUEUE_NAME.search(line) if line.startswith("sbatch ") else None
        if match:
            named.setdefault(match[1], []).append(number)
    found = {}
    for job, name in jobs.items():
        numbers = named.get(name, [])
        if len(numbers) != 1:
            raise SystemExit(f"FAIL: {queue} has {len(numbers)} sbatch lines of -J {name}, the name of job {job}, not 1")
        submit = Path(root) / f"scontrol_{job}_submit.txt"
        tag = SUBMIT_TAG.search(submit.read_text()) if submit.exists() else None
        if tag and int(tag[1]) != numbers[0]:
            raise SystemExit(f"FAIL: {submit} tags line {tag[1]} of the queue, not line {numbers[0]}, the sbatch of "
                             f"-J {name} in {queue}")
        found[job] = f"queue.txt:{numbers[0]}"
    return found


def data_rows(root, batch_root=None):
    """The rows of the data file, one per timed run that ``job.txt`` lists, each a dict of CSV_COLUMNS."""
    others = neighbours(root)
    neighbour_text = "; ".join(f"{f['job']} {f['name']} index {f['index']} start {f['start']}"
                               for f in others.values()) or "none recorded"
    folders = [folder for folder in sorted(Path(root).glob("*_j*")) if folder.is_dir()]
    jobs = chain_jobs(root, folders)
    queued = queue_lines(root, jobs) if jobs is not None else {}
    rows = []
    for folder in folders:
        runs_tsv = folder / "runs.tsv"
        record = job_record(folder)
        runs = read_job(folder)[0] if runs_tsv.exists() else []
        for path, fields in others.items():
            if fields["node"] != record["node"]:
                raise SystemExit(f"FAIL: {path.name} names node {fields['node']}, not {record['node']} of the runs")
        tokens, sha = batch_tokens(folder, batch_root)
        verdict = bit_identity(folder, record["outputs"], record["job"])
        depths = record["depths"]
        listed = {}
        for run in runs:
            k = int(run["run"])
            if k > len(depths) or int(run["prefetch_depth"]) != depths[k - 1] or k in listed:
                raise SystemExit(f"FAIL: {runs_tsv} has time run {k} at depth {run['prefetch_depth']}, which the "
                                 f"order {'+'.join(map(str, depths))} of job.txt does not list")
            listed[k] = run
        for k, depth in enumerate(depths, 1):
            row = dict.fromkeys(CSV_COLUMNS, "")
            row.update({"complex": record["label"], "tokens": tokens, "prefetch_depth": depth,
                        "prefetch": "on" if depth else "off", "run_order": k, "samples": record["samples"],
                        "trunk_passes": record["recycles"] + 1, "steps": record["steps"], "node": record["node"],
                        "card": record["card"], "bus": record["bus"], "cpu_bind": record["bind"],
                        "bit_identity": verdict if depth else "", "other_jobs_on_node": neighbour_text,
                        "job": record["job"], "queue_line": queued.get(record["job"], "none recorded"),
                        "commit": record["commit"], "modified_tracked_files": record["modified"],
                        "batch_sha256": sha})
            run = listed.get(k)
            if run is None:
                end = slurm_end(root, record["job"])
                if end in ("no log", "no end"):
                    raise SystemExit(f"FAIL: run {k} of job {record['job']} has no row in {runs_tsv}, and "
                                     f"slurm-{record['job']}.out gives no failure class ({end})")
                row.update(status="no record", failure_class="unknown" if end == "ended" else end)
                rows.append(row)
                continue
            if run["batch_sha256"] != sha:
                raise SystemExit(f"FAIL: {runs_tsv} records batch sha256 {run['batch_sha256']}, not {sha} as job.txt "
                                 "does")
            if run["commit"] != record["commit"]:
                raise SystemExit(f"FAIL: {runs_tsv} records commit {run['commit']}, not {record['commit']} as job.txt "
                                 "does")
            status = run["status_record"]
            for key in ("samples", "recycles", "steps"):
                if key in status and status[key] != int(run[key]):
                    raise SystemExit(f"FAIL: the status of run {run['run']} in {folder} records {key} "
                                     f"{status[key]}, not {run[key]} as runs.tsv does")
            phases = status.get("phase_seconds") or {}
            recycles = status.get("recycles", int(run["recycles"]))
            failure = (status.get("failure_class") or "" if status else
                       "possible_host_oom_kill" if run["exit"] == "137" else "unknown")
            row.update({
                "complex": run["label"], "run_bucket": status.get("run_bucket"),
                "whole_s": status.get("execute_s"), "trunk_s": phases.get("trunk"),
                "diffusion_s": phases.get("diffusion"), "confidence_s": phases.get("confidence"),
                "warmup_forward_s": status.get("first_forward_s"),
                "allocated_peak_gib": status.get("allocated_peak_gib"),
                "reserved_peak_gib": status.get("reserved_peak_gib"), "peak_phase": status.get("peak_phase"),
                "mode": status.get("mode"), "offload_whole": offload_whole(status),
                "offload_pair": status.get("offload_pair"), "samples": status.get("samples", run["samples"]),
                "trunk_passes": recycles + 1, "steps": status.get("steps", run["steps"]),
                "allocator": status.get("allocator"), "cuda_graph": status.get("cuda_graph"),
                "gpu": status.get("gpu"), "node": run["node"], "card": run["card"], "bus": run["bus"],
                "cpu_bind": run["bind"], "exit": run["exit"], "status": status.get("status", "no status file"),
                "failure_class": failure, "job": run["job"], "commit": run["commit"]})
            rows.append(row)
    return sorted(rows, key=lambda r: (r["tokens"], r["prefetch_depth"], r["run_order"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description="The table and the data file of the prefetch off-against-on runs.")
    parser.add_argument("root", metavar="ROOT", help="the run folder of prefetch_onoff.sh")
    parser.add_argument("--csv", metavar="OUT", type=Path, help="also write the data file, one row per timed run")
    parser.add_argument("--batch-root", metavar="DIR", type=Path,
                        help=f"read the batches under {BATCH_PREFIX} from DIR, a local copy")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.batch_root is not None and args.csv is None:
        parser.error("--batch-root needs --csv")
    writer = csv.DictWriter(sys.stdout, COLUMNS, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(table(args.root))
    if args.csv is not None:
        rows = data_rows(args.root, args.batch_root)
        with open(args.csv, "w", newline="") as handle:
            data = csv.DictWriter(handle, CSV_COLUMNS, lineterminator="\n")
            data.writeheader()
            data.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
