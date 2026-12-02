"""Collect AF3 kit calls, profiles and paired benchmark records.

Use time_record, not cold_warm, to select accepted timing rows. Earlier tries
are superseded; missing evidence never accepts a row. JAX process in-use peaks
and PyTorch item allocated/reserved peaks retain their distinct counters and
scopes; the PyTorch reserved peak covers only the last stage. See README.md.
"""

import argparse
import csv
import importlib.util
import json
import re
import sys
from datetime import datetime
from pathlib import Path

REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
_SPEC = importlib.util.spec_from_file_location("nccl_collect_kit", REPO / "benchmarks" / "fuse" / "nccl_collect.py")
nccl_collect = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(nccl_collect)
_LINES_SPEC = importlib.util.spec_from_file_location("kit_lines_kit", REPO / "benchmarks" / "fuse" / "kit_lines.py")
kit_lines = importlib.util.module_from_spec(_LINES_SPEC)
_LINES_SPEC.loader.exec_module(kit_lines)
OUT = REPO / "benchmarks/figures/data/multigpu-pcie"
BENCH_OUT = REPO / "benchmarks/figures/data/streamfold"
# The gate's kit jobs by label prefix (01-gate.md, Settings). search_* is O2 on the A100 and B2 on the H100.
JOBS = {"b1": "B1", "b2": "B2", "b3": "B3", "o2": "O2", "s5a": "S5a", "s5b": "S5b", "s5c": "S5c"}
RUN_COLUMNS = [
    "job", "label", "superseded", "item", "item_index", "cold_warm", "card", "bus", "call_env", "node", "config", "mode", "n_gpu", "length",
    "padded_length", "samples", "passes", "steps", "hooks", "link_ok", "link", "status", "failure_class", "refusal", "forward_s",
    "trunk_s", "sampler_s", "conf_s", "total_s", "allocated_peak_gib", "reserved_peak_gib", "peak_gib_ranks",
    "census", "items_in_call", "comm_scope", "comm_gib_ranks", "host_wait_s_ranks", "block_timer_scope",
    "block_s_mean_ranks", "block_timer", "evidence_missing", "weights_token",
    "weights_sha256_12", "weights_ok", "jit_cache", "first_error_line", "kit_revision", "slurm_job", "commit",
    "node_free", "cache_state", "other_users", "other_users_scope", "reserved_peak_gib_ranks", "trunk_peak_gib_ranks",
    "stage_peaks_gib", "reserved_scope", "transport", "time_record", "time_reason", "record",
]
PROFILE_COLUMNS = ["job", "label", "card", "length", "item", "item_index", "cold_warm", "hooks", "op", "passes", "blocks",
                   "calls", "summed_ms", "ms_per_call", "clock", "slurm_job", "commit", "status", "failure_class",
                   "after_trunk"]
# The gate's time jobs. O2 is a fit search beside other users' jobs, and B1's calls run one first item each.
TIME_RECORD_JOBS = ("B2", "B3", "S5a", "S5b", "S5c")
# The card of record of a time job by its node and card count (01-gate.md, stop rule 3): fuse1's lane-1 H100, and on
# octave 61:00.0 at P=1, 61:00.0 and 41:00.0 at P=2 (S5b) and the four cards of O1 at P=4
TIME_CARDS = {("fuse1", "1"): {"27:00.0"}, ("octave", "1"): {"61:00.0"}, ("octave", "2"): {"61:00.0", "41:00.0"},
              ("octave", "4"): {"01:00.0", "25:00.0", "41:00.0", "61:00.0"}}
TRY_RE = re.compile(r"\.try\d+$")   # an earlier try of a label that ran again (kit_job.sh); it keeps its rows
TIME_LIMIT_RE = re.compile(r"JOB (\d+) ON \S+ CANCELLED AT \S+ DUE TO TIME LIMIT")


def gate_job(label, config):
    prefix = label.split("_", 1)[0].lower()
    if prefix == "search":
        return {"a100": "O2", "h100": "B2"}.get(config, "unknown")
    return JOBS.get(prefix, "unknown")


def time_limited_jobs(dirs):
    jobs = set()
    for d in dirs:
        for path in Path(d).rglob("*"):
            if path.is_file():
                jobs.update(TIME_LIMIT_RE.findall(path.read_text(errors="replace")))
    return jobs


def _g(v):
    return "" if v is None else f"{v:g}"


def stage_peaks(label_dir):
    """{item: (reserved peak, trunk peak, stage peaks)} per rank from the call's kit_logs/forward.json (rank 0) and
    forward.json.rank<r>.json. The kit's "_gb" keys are GiB: forward.py:749 divides by 2**30, and kit_lines.py:395 takes
    the item's allocated peak from the same "peak_gb" unchanged. The reserved peak is read once at the item's end, so
    it covers the last stage only (kit_lines.py:390-396). An item that no forward.json names gets empty cells."""
    logs = label_dir / "kit_logs"
    files = [logs / "forward.json"] + sorted(logs.glob("forward.json.rank*.json"),
                                             key=lambda p: int(re.search(r"rank(\d+)", p.name).group(1)))
    ranks = []
    for path in files:
        if path.is_file():
            ranks.append({it.get("name"): it for it in json.loads(path.read_text()).get("items") or []})
    out = {}
    for name in {n for r in ranks for n in r}:
        its = [r.get(name) or {} for r in ranks]
        phases = [it.get("peak_mem_gb_phases") or {} for it in its]
        stages = sorted({k for ph in phases for k in ph})
        out[name] = ("+".join(_g(it.get("peak_reserved_gb")) for it in its),
                     "+".join(_g((ph.get("trunk") or {}).get("peak_gb")) for ph in phases) if "trunk" in stages else "",
                     ";".join(f"{k}=" + "+".join(_g((ph.get(k) or {}).get("peak_gb")) for ph in phases) for k in stages))
    return out


def node_users(root, job, cache):
    """(other_users, other_users_scope) of a job: other users' jobs in the run root's monitor/node_<job>.log, from its
    first sample to its last (nccl_collect.other_users)."""
    if job not in cache:
        log = Path(root) / "monitor" / f"node_{job}.log"
        stamps = []
        for line in log.read_text().splitlines() if log.is_file() else []:
            if line.startswith("== "):
                try:
                    stamps.append(datetime.fromisoformat(line[3:].strip()).isoformat())
                except ValueError:
                    pass
        cache[job] = (nccl_collect.other_users(log, job, stamps[0], stamps[-1]), "job") if stamps else ("", "no_node_log")
    return cache[job]


def card_reason(row):
    """Why an item of a time job ran off its card of record (TIME_CARDS), or "" when it ran on it."""
    want = TIME_CARDS.get((row["node"], str(row["n_gpu"])))
    got = {":".join(b.strip().lower().split(":")[-2:]) for b in str(row["bus"] or "").split("+") if b.strip()}
    if row["job"] not in TIME_RECORD_JOBS or got == want:
        return ""
    where = f"the card of record {'+'.join(sorted(want))}" if want else \
        f"a card of record: {row['node']} at {row['n_gpu']} cards has none"
    return f"bus {row['bus'] or 'missing'}, not {where} (stop rule 3)"


def time_reasons(row):
    """Every reason why an item row is no time record, as the kit gate's acceptance lists them; none for a record."""
    card = card_reason(row)
    return [why for bad, why in (
        (row["job"] not in TIME_RECORD_JOBS, f"job {row['job']} is no time job"),
        (row["cold_warm"] != "warm", "the first item of its call"),
        (row["status"] != "fit", f"status {row['status']}"),
        (str(row["hooks"]) == "1", "hooks on: per-operation timing adds synchronization, so the whole-run time is not "
                                   "clean"),
        (row["link_ok"] != "yes", f"link_ok {row['link_ok'] or 'missing'}"),
        (row["node_free"] is not True, f"node_free {row['node_free'] if row['node_free'] != '' else 'missing'}"),
        (card, card),
        (row["superseded"], "an earlier try of its label"),
        (row["record"] in ("none", "mismatch"), f"record {row['record']}")) if bad]


def per_rank(rows, key, how=sum):
    by = {}
    for r in rows:
        by.setdefault(int(r["rank"]), []).append(float(r[key]))
    return "+".join(f"{how(v):g}" for _, v in sorted(by.items())) if by else ""


def run_row(rec, limited, warnings):
    status, cls, refusal = rec.get("status"), rec.get("failure_class"), rec.get("refusal")
    # A refusal by name in a status file written before the parser read the lever's prefix (kit_lines.py:83-85) has
    # the class error. Its first error line still holds the refusal, so the row takes the parser's class
    # (kit_lines.py:412-413).
    if cls == "error" and not refusal and kit_lines.REFUSED_RE.search(rec.get("first_error_line") or ""):
        status, cls, refusal = "refused", "refused", "rowpair_refused"
    if status == "running":
        if str(rec.get("slurm_job")) in limited:
            status, cls = "fail", "time_limit"
        else:
            warnings.append(f"{rec.get('label')}/{rec.get('item')}: still running, and no Slurm log names a time limit")
    job = gate_job(str(rec.get("label", "")), rec.get("config"))
    if job == "unknown":
        warnings.append(f"{rec.get('label')}: the label names no job of the gate")
    phase, weights = rec.get("phase") or {}, rec.get("weights") or {}
    recycles = rec.get("recycles")
    return {
        "job": job, "label": rec.get("label"), "superseded": int(bool(TRY_RE.search(str(rec.get("label", ""))))),
        "item": rec.get("item"), "item_index": rec.get("index"),
        "cold_warm": "cold" if rec.get("first_in_call") else "warm", "card": rec.get("card"), "bus": rec.get("bus"),
        "call_env": rec.get("call_env", ""),
        "node": rec.get("node"), "config": rec.get("config"), "mode": rec.get("mode"), "n_gpu": rec.get("n_gpu"),
        "length": rec.get("length"), "padded_length": rec.get("padded_length"), "samples": rec.get("samples"),
        "passes": recycles + 1 if isinstance(recycles, int) else "", "steps": rec.get("steps"), "hooks": rec.get("hooks"),
        "link_ok": rec.get("link_ok", ""), "link": rec.get("link", ""),
        "status": status, "failure_class": cls or "", "refusal": refusal or "",
        "forward_s": rec.get("forward_s"), **{k: phase.get(k) for k in ("trunk_s", "sampler_s", "conf_s", "total_s")},
        "allocated_peak_gib": rec.get("allocated_peak_gib"), "reserved_peak_gib": rec.get("reserved_peak_gib"),
        "peak_gib_ranks": "+".join(f"{v:g}" for v in rec.get("peak_gib_ranks") or []),
        "census": ";".join(f"{k}={v}" for k, v in sorted((rec.get("census") or {}).items())),
        "items_in_call": rec.get("items_in_call", ""), "comm_scope": rec.get("comm_scope", ""),
        "block_timer_scope": rec.get("block_timer_scope", ""),
        "comm_gib_ranks": per_rank(rec.get("comm") or [], "bytes_gib"),
        "host_wait_s_ranks": per_rank(rec.get("comm") or [], "host_wait_s"),
        "block_s_mean_ranks": per_rank(rec.get("block_timer") or [], "s", how=lambda v: round(sum(v) / len(v), 4)),
        "block_timer": rec.get("block_timer_on", ""), "evidence_missing": ";".join(rec.get("evidence_missing") or []),
        "weights_token": weights.get("token"), "weights_sha256_12": weights.get("sha256_12"),
        "weights_ok": int(bool(weights.get("ok"))), "jit_cache": rec.get("jit_cache") or rec.get("jit_root"),
        "first_error_line": (rec.get("first_error_line") or "")[:300], "kit_revision": rec.get("kit_revision"),
        "slurm_job": rec.get("slurm_job"), "commit": rec.get("commit"),
        "node_free": rec.get("node_free", ""), "cache_state": rec.get("cache_state", ""), "reserved_scope": "last_stage",
        "transport": rec.get("transport") or "not_logged",
    }


def profile_rows(label_dir, statuses, warnings, resolved=None):
    """The rows of a call's hook profiles. ``resolved`` gives each item's kit_runs.csv row, whose status and failure
    class (a running item that the job's time limit ended is a failure) the item's rows take. A profile item without a
    status file takes the label's first status for its provenance, and no status."""
    rows, resolved = [], resolved or {}
    meta = next(iter(statuses.values()), {})
    for path in sorted((label_dir / "opprof").glob("opprof_*.json")):
        prof = json.loads(path.read_text())
        if not str(prof.get("argv0", "")).endswith("forward.py"):
            continue
        for item in prof.get("items") or []:
            st = statuses.get(item.get("name"))
            if st is None:
                warnings.append(f"{label_dir.name}/{item.get('name')}: a profile item with no status file; its row "
                                "takes the label's first status")
                st = meta
            if not item.get("ops"):
                warnings.append(f"{label_dir.name}/{item.get('name')}: a profile item with no operations")
            got = resolved.get(item.get("name")) or {}
            after_trunk = int(any(r["op"] == "trunk" and int(r["calls"]) >= 1 for r in item.get("ops") or []))
            by_op = {}
            for r in item.get("ops") or []:
                agg = by_op.setdefault(r["op"], {"calls": 0, "ms": 0.0, "blocks": set(), "passes": set()})
                agg["calls"] += int(r["calls"])
                agg["ms"] += float(r["ms"])
                agg["passes"].add(r["pass"])
                if r.get("block") is not None:
                    agg["blocks"].add(r["block"])
            for op, agg in sorted(by_op.items()):
                rows.append({
                    "job": gate_job(label_dir.name, meta.get("config")), "label": label_dir.name, "card": meta.get("card"),
                    "length": meta.get("length"), "item": item.get("name"), "item_index": item.get("index"),
                    "cold_warm": "cold" if item.get("index") == 0 else "warm", "hooks": 1, "op": op,
                    "passes": len(agg["passes"]), "blocks": len(agg["blocks"]), "calls": agg["calls"],
                    "summed_ms": round(agg["ms"], 4), "ms_per_call": round(agg["ms"] / agg["calls"], 4) if agg["calls"] else "",
                    "clock": prof.get("clock"), "slurm_job": st.get("slurm_job"), "commit": st.get("commit"),
                    "status": got.get("status", ""), "failure_class": got.get("failure_class", ""),
                    "after_trunk": after_trunk,
                })
    return rows


def _jobs_without_rows(jobs, roots, runs, slurm_logs, warnings):
    """A warning for each job of the queue records whose -J is a root's name, or that name with a suffix such as -r2,
    and that wrote no item row, with the last two lines of its Slurm log: a job that died before its first item or a
    rerun that found every item done."""
    names = {Path(root).resolve().name for root in roots}
    seen = {str(r["slurm_job"]) for r in runs}
    logs = [p for d in slurm_logs for p in Path(d).rglob("*.out") if p.is_file()]
    for job, (name, record) in sorted(jobs.items()):
        if job in seen or not any(name == n or name.startswith(n + "-") for n in names):
            continue
        log = next((p for p in logs if re.search(rf"(?<!\d){job}(?!\d)", p.name)), None)
        lines = [ln.strip()[:160] for ln in log.read_text(errors="replace").splitlines() if ln.strip()] if log else []
        tail = f"its Slurm log ends: {' | '.join(lines[-2:])}" if lines else "no Slurm log under --slurm-logs names it"
        warnings.append(f"job {job} ({name}, {record}) wrote no item row; {tail}")


def collect(roots, slurm_logs=(), out=OUT, records=()):
    limited = time_limited_jobs(slurm_logs)
    runs, profiles, warnings = [], [], []
    jobs, users = nccl_collect.submitted_jobs(records), {}
    if not jobs:
        warnings.append("no queue record under --records: every row's record is none")
    for root in roots:
        for label_dir in sorted(p for p in Path(root).iterdir() if p.is_dir()):
            files = sorted(label_dir.glob("*.status.json"))
            if not files:
                continue
            statuses, peaks, resolved = {}, stage_peaks(label_dir), {}
            for f in sorted(files, key=lambda p: json.loads(p.read_text()).get("index", 0)):
                rec = json.loads(f.read_text())
                # The folder names the label: the running mark writes the bare label (kit_job.sh:407), and a
                # <label>.try<n> folder of an earlier try keeps it, so only the folder marks the try superseded
                rec["label"] = label_dir.name
                statuses[rec.get("item")] = rec
                row = run_row(rec, limited, warnings)
                row["record"] = nccl_collect.record_of(jobs, rec.get("slurm_job"), Path(root).resolve().name, warnings)
                row["other_users"], row["other_users_scope"] = node_users(root, str(rec.get("slurm_job")), users)
                row["reserved_peak_gib_ranks"], row["trunk_peak_gib_ranks"], row["stage_peaks_gib"] = peaks.get(
                    rec.get("item"), ("", "", ""))
                reasons = time_reasons(row)
                row["time_record"], row["time_reason"] = "no" if reasons else "yes", " | ".join(reasons)
                runs.append(row)
                resolved[rec.get("item")] = row
            profiles += profile_rows(label_dir, statuses, warnings, resolved)
    _jobs_without_rows(jobs, roots, runs, slurm_logs, warnings)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, columns, rows in (("kit_runs.csv", RUN_COLUMNS, runs), ("kit_op_profile.csv", PROFILE_COLUMNS, profiles)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for line in dict.fromkeys(warnings):
        print(f"WARN: {line}", file=sys.stderr)
    print(f"kit_collect: {len(runs)} item rows, {len(profiles)} profile rows into {out}")
    return runs, profiles, warnings


# ---- the kit gate (--bench) -----------------------------------------------------------------------------------------

KITS = {"jax": "JAX kit", "torch": "PyTorch kit"}
KIT_MODES = ("off", "exact", "fast", "big")
FORK_TAG, MODEL = "v3.1.4", "OpenFold3-preview2"   # af3_jax/stock/PINS.json:6, :90 at f4f62fa, as the gate's Settings
SETTINGS = {"samples": 5, "trunk_passes": 4, "steps": 200}   # the comparison's settings (the gate's Settings)
BUS = "27:00.0"   # the card of record, stop rule 4
COUNTER = {"jax": "XLA in-use peak", "torch": "PyTorch allocated and reserved peaks"}
# The span of a peak. The JAX kit's status names it: "process", one peak for both seeds (kit_lines.py:502). The PyTorch
# kit's scope "item" is the item of its allocated peak, the largest of the item's stage peaks. Its reserved peak covers
# only the item's last stage, so it is a lower bound (kit_lines.py:390-396). Store mode's and official AF3's rows name
# none, as the comparison gives the cold forward the first forward's peak and the warm one the run's
# (tools/tier2_reference/collect.py:935-945).
MEMORY_SCOPE = {"torch": "item", "reference": ""}
MEMORY_CLASSES = ("framework_oom", "outside_allocator")   # kit_lines.py first_error, stop rule 8
SEARCH_JOBS = {("jax", 5): ("K2-1", "kb-search-jax-s5"), ("jax", 1): ("K2-2", "kb-search-jax-s1"),
               ("torch", 1): ("K2-3", "kb-search-torch"), ("torch", 5): ("K2-3", "kb-search-torch")}
TIME_JOBS = {(1024, r): f"K1-{r}" for r in (1, 2, 3)} | {(2048, r): f"K1-{3 + r}" for r in (1, 2, 3)}
COMMON_COLUMNS = [
    "job", "job_name", "slurm_job", "label", "superseded", "program", "config", "kit", "mode", "N", "padded_length",
    "shape_source", "samples", "trunk_passes", "steps", "status", "failure_class", "process_wall_s",
    "allocated_peak_gib", "reserved_peak_gib", "xla_in_use_peak_gib", "memory_counter", "memory_scope"]
PROVENANCE_COLUMNS = ["weights_sha256_12", "weights_pinned", "converted_sha256_12", "kit_revision", "fork_tag", "model",
                      "bus", "node", "commit"]
TIMING_COLUMNS = COMMON_COLUMNS[:5] + ["repeat", "order_in_job"] + COMMON_COLUMNS[5:] + [
    "item", "kind", "forward_s", "msa_rows", "template_slots", "levers", "cache_state", "partial_sites",
    "output_samples", "output_tokens", "samples_finite", "link_ok", "node_free"] + PROVENANCE_COLUMNS + [
    "accepted", "reasons"]
PROBE_COLUMNS = COMMON_COLUMNS + ["first_error_line"] + PROVENANCE_COLUMNS + ["accepted", "reasons"]
IDENTITY_COLUMNS = ["kit", "job", "job_name", "slurm_job", "exact_label", "off_label", "files_compared", "files_equal",
                    "first_differing_file", "identical"] + PROVENANCE_COLUMNS + ["reason"]
IDENTITY_PAIRS = {"jax": ("jax_exact", "jax_off_ident"), "torch": ("torch_exact", "torch_off")}   # P2's two pairs
# kit_time_job.sh's line before a process that found other jobs of ours or no squeue (benchmarks/fuse/kit_time_job.sh:81-87)
PROCESS_LOG = re.compile(r"^(\S+) job (\S+), process (\d+) \((\S+)\): (.*)$")


def _yes(value):
    return "" if value is None else ("yes" if value is True or str(value).lower() in ("1", "yes", "true") else "no")


def _statuses(folder):
    """The status records of one call folder, in item order, each with the folder's label."""
    recs = [json.loads(p.read_text()) for p in sorted(Path(folder).glob("*.status.json"))]
    for rec in recs:
        rec["label"] = Path(folder).name
    return sorted(recs, key=lambda r: r.get("index", 0))


def _provenance(rec):
    """The provenance columns of one status record (the gate's Records: every row names them)."""
    weights = rec.get("weights") or {}
    return {"weights_sha256_12": weights.get("sha256_12"), "weights_pinned": _yes(weights.get("pinned")),
            "converted_sha256_12": weights.get("manifest_sha256_12"), "kit_revision": rec.get("kit_revision"),
            "fork_tag": FORK_TAG, "model": MODEL, "bus": rec.get("bus"), "node": rec.get("node"),
            "commit": rec.get("commit")}


def time_job_records(troot):
    """kit_time_job.sh's records in one time/n<N>/r<r>/ folder: {(job, program): its row of order_<job>.tsv}, the place,
    start, end and exit of each process (benchmarks/fuse/kit_time_job.sh:76-77,99), and {(job, program): note} from the lines of
    isolation.log before each process (benchmarks/fuse/kit_time_job.sh:81-87). A job that ran again keeps its last row."""
    order, shared = {}, {}
    for tsv in sorted(Path(troot).glob("order_*.tsv")):
        job = tsv.stem.split("_", 1)[1]
        for row in csv.DictReader(open(tsv, newline=""), delimiter="\t"):
            order[(job, row["program"])] = row
    log = Path(troot) / "isolation.log"
    for line in (log.read_text(errors="replace").splitlines() if log.is_file() else []):
        m = PROCESS_LOG.match(line)
        if m:
            shared[(m.group(2), m.group(4))] = f"process {m.group(3)}: {m.group(5)}"
    return order, shared


def kit_and_mode(name):
    """(kit, mode, identity call) of a call folder named <kit>_<mode>[_ident], or (None, None, False)."""
    m = re.fullmatch(r"(jax|torch)_(off|exact|fast|big)(_ident)?", TRY_RE.sub("", name))
    return (m.group(1), m.group(2), bool(m.group(3))) if m else (None, None, False)


def bench_row(rec, kit, mode, job, job_name, limited):
    """The columns that a timing row and a probe row share, with the reasons that hold for both."""
    status, cls = rec.get("status"), rec.get("failure_class")
    reasons = []
    if status == "running":
        if str(rec.get("slurm_job")) in limited:
            status, cls = "fail", "time_limit"
        else:
            reasons.append("still running, and no Slurm log names a time limit")
    weights = rec.get("weights") or {}
    recycles = rec.get("recycles")
    passes = rec.get("trunk_passes", recycles + 1 if isinstance(recycles, int) else None)
    torch = kit == "torch"
    row = {
        "job": job, "job_name": job_name, "slurm_job": rec.get("slurm_job"), "label": rec.get("label"),
        "superseded": int(bool(TRY_RE.search(str(rec.get("label", ""))))), "program": KITS[kit],
        "config": f"{kit}_{mode}", "kit": kit, "mode": mode, "N": rec.get("length"),
        "padded_length": rec.get("padded_length"), "shape_source": rec.get("shape_source"),
        "samples": rec.get("samples"), "trunk_passes": passes,
        "steps": rec.get("steps"), "status": status, "failure_class": cls or "",
        "process_wall_s": rec.get("process_wall_s"),
        "allocated_peak_gib": rec.get("allocated_peak_gib") if torch else "",
        "reserved_peak_gib": rec.get("reserved_peak_gib") if torch else "",
        "xla_in_use_peak_gib": "" if torch else rec.get("xla_in_use_peak_gib"),
        "memory_counter": rec.get("memory_counter") or COUNTER[kit],
        "memory_scope": rec.get("memory_scope") or MEMORY_SCOPE.get(kit, ""), **_provenance(rec),
    }
    if not row["memory_scope"]:
        reasons.append("evidence missing: memory_scope")
    if not weights.get("ok"):
        reasons.append(f"weights sha256={weights.get('sha256_12')} is not the install's converted file "
                       f"{weights.get('manifest_sha256_12')} (stop rule 9)")
    for key, want in SETTINGS.items():
        got = row[key]
        if got in (None, ""):
            reasons.append(f"evidence missing: {key}")
        elif job.startswith("K2") and key == "samples":
            continue   # a search names its sample count in its folder (search_rows)
        elif int(got) != want:
            reasons.append(f"{key} {got}, not {want}")
    return row, reasons


def _missing(rec, key, reasons):
    if rec.get(key) is None:
        reasons.append(f"evidence missing: {key}")
        return True
    return False


def timing_reasons(rec, row, mode, ident, k0_levers):
    """Why a smoke or time row is no time record: the gate's stop rules 2 to 5 and 9, and decision rule 8."""
    reasons = []
    if ident:
        reasons.append("the identity call: it reads exact's cache class and times nothing (stop rule 5)")
    if row["status"] != "fit":
        why = rec.get("refusal") or row["failure_class"] or "no class"
        reasons.append(f"no time: status {row['status']} ({why})")
    exit_code = rec.get("exit_code", rec.get("rc"))
    if exit_code is None:
        reasons.append("evidence missing: exit_code")
    elif int(exit_code) != 0:
        reasons.append(f"exit {exit_code}: a refused run gives no time (decision rule 8)")
    if not _missing(rec, "done_status", reasons) and rec["done_status"] != "ok":
        reasons.append(f"DONE status={rec['done_status']}, not ok")
    if mode != "off":
        levers = rec.get("levers")
        if not levers:
            reasons.append("evidence missing: levers")
        elif k0_levers is None:
            reasons.append(f"evidence missing: the lever set of K0's {row['config']} call")
        elif set(levers) != set(k0_levers):
            reasons.append(f"levers {';'.join(sorted(levers))} are not K0's {';'.join(sorted(k0_levers))} (stop rule 2)")
        if rec.get("ablated"):
            reasons.append(f"levers ablated: {rec['ablated']}")
    if row["status"] == "fit":
        if rec.get("forward_s") is None:
            reasons.append("evidence missing: forward_s")
        if not _missing(rec, "output_samples", reasons) and rec["output_samples"] != SETTINGS["samples"]:
            reasons.append(f"output holds {rec['output_samples']} samples, not {SETTINGS['samples']}")
        if not _missing(rec, "output_tokens", reasons) and rec["output_tokens"] != row["N"]:
            reasons.append(f"output holds {rec['output_tokens']} tokens, not {row['N']}")
        if not _missing(rec, "samples_finite", reasons) and rec["samples_finite"] is not True:
            reasons.append("the samples are not all finite")
    _missing(rec, "shape_source", reasons)   # the JAX kit's CPU featuriser or the PyTorch kit's batch (P3)
    if not _missing(rec, "padded_length", reasons) and rec["padded_length"] != row["N"]:
        reasons.append(f"padded to {rec['padded_length']} tokens, not {row['N']}")
    if not _missing(rec, "node_free", reasons) and rec["node_free"] is not True:
        reasons.append("another job of ours ran on the node (stop rule 3)")
    if _yes(rec.get("link_ok")) != "yes":
        reasons.append(f"link_ok {rec.get('link_ok')}: a busy sample below generation 5 x16, or none (stop rule 4)")
    if not str(rec.get("bus") or "").lower().endswith(BUS):
        reasons.append(f"ran on bus {rec.get('bus')}, not the card of record {BUS} (stop rule 4)")
    if rec.get("first_in_call") and not _missing(rec, "cache_state", reasons) and rec["cache_state"] != "empty":
        reasons.append(f"the cold item read a {rec['cache_state']} cache (stop rule 5)")
    return reasons


def timing_rows(root, limited, warnings, smoke_root=None):
    """The rows of the smoke (K0, in smoke_root, default root) and the time jobs (K1). K0's calls give each kit mode's
    lever set."""
    calls = []   # (folder, its base folder, job, job_name, repeat)
    for folder in sorted(p for p in ((smoke_root or root) / "smoke").glob("*") if p.is_dir()):
        calls.append((folder, smoke_root or root, "K0", "kb-smoke", ""))
    for folder in sorted(p for p in (root / "time").glob("n*/r*/*") if p.is_dir()):
        n, r = int(folder.parent.parent.name[1:]), int(folder.parent.name[1:])
        job = TIME_JOBS.get((n, r))
        if job is None:
            warnings.append(f"{folder.relative_to(root)}: no time job of the gate runs {n} tokens in repeat {r}")
            job = "unknown"
        calls.append((folder, root, job, f"kb-time-n{n}-r{r}", r))
    k0 = {}
    for folder, _, job, _, _ in calls:
        kit, mode, ident = kit_and_mode(folder.name)
        if job == "K0" and kit and not ident and not TRY_RE.search(folder.name):
            for rec in _statuses(folder):
                if rec.get("levers"):
                    k0[(kit, mode)] = rec["levers"]
    rows, records = [], {}
    for folder, base, job, job_name, repeat in calls:
        kit, mode, ident = kit_and_mode(folder.name)
        if kit is None:   # tier1_timing.sh's own folders (rep<r>/, monitor/) hold store mode and official AF3
            if not folder.name.startswith(("rep", "monitor")):
                warnings.append(f"{folder.relative_to(base)}: the folder names no kit and mode")
            continue
        if job != "K0" and folder.parent not in records:
            records[folder.parent] = time_job_records(folder.parent)
        shared = records[folder.parent][1] if job != "K0" else {}
        for rec in _statuses(folder):
            row, reasons = bench_row(rec, kit, mode, job, job_name, limited)
            reasons += timing_reasons(rec, row, mode, ident, k0.get((kit, mode)))
            note = shared.get((str(rec.get("slurm_job")), TRY_RE.sub("", folder.name)))
            if note:
                reasons.append(f"the time job logged before {note} (stop rule 3)")
            row.update(
                repeat=repeat, order_in_job=rec.get("order_in_job", ""), item=rec.get("item"),
                kind="cold" if rec.get("first_in_call") else "warm", forward_s=rec.get("forward_s"),
                msa_rows=rec.get("msa_rows"), template_slots=rec.get("template_slots"),
                levers=";".join(rec.get("levers") or []), cache_state=rec.get("cache_state"),
                partial_sites=";".join(rec.get("partial_sites") or []), output_samples=rec.get("output_samples"),
                output_tokens=rec.get("output_tokens"), samples_finite=_yes(rec.get("samples_finite")),
                link_ok=rec.get("link_ok", ""), node_free=_yes(rec.get("node_free")),
                accepted="no" if reasons else "yes", reasons=" | ".join(reasons))
            rows.append(row)
    # Each kit process of a time job writes its one call to calls_<job>_<program>.tsv (benchmarks/fuse/kit_time_job.sh:93-94)
    for path in sorted((root / "time").glob("n*/r*/calls_*.tsv")):
        label = next((x.split()[0] for x in path.read_text().splitlines() if x.strip() and not x.startswith("#")), None)
        if label and not _statuses(path.parent / label):
            warnings.append(f"{path.relative_to(root)}: the call {label} wrote no status")
    return rows


def search_rows(root, limited, warnings):
    """One row per probe of the searches (K2). A fit counts with exit 0 and a DONE line of status ok. A failure counts
    with a memory class. A time limit is never a memory result (stop rule 8), so its row keeps its class with accepted
    no, as a time-limited probe never counts as a ceiling (benchmarks/fuse/ceiling_probe.py:497)."""
    rows = []
    for search in sorted(p for p in (root / "search").glob("*") if p.is_dir()):
        m = re.fullmatch(r"(jax|torch)_s(\d+)", search.name)
        if not m:
            warnings.append(f"search/{search.name}: the folder names no kit and sample count")
            continue
        kit, samples = m.group(1), int(m.group(2))
        job, job_name = SEARCH_JOBS.get((kit, samples), ("unknown", ""))
        for folder in sorted(p for p in search.iterdir() if p.is_dir()):
            for rec in _statuses(folder):
                row, reasons = bench_row(rec, kit, rec.get("mode") or "big", job, job_name, limited)
                if row["samples"] not in (None, "") and int(row["samples"]) != samples:
                    reasons.append(f"samples {row['samples']}, not the search's {samples}")
                exit_code = rec.get("exit_code", rec.get("rc"))
                if row["status"] == "fit":
                    if exit_code is None or int(exit_code) != 0:
                        reasons.append(f"a fit with exit {exit_code}")
                    if rec.get("done_status") != "ok":
                        reasons.append(f"DONE status={rec.get('done_status')}, not ok")
                    if rec.get("samples_finite") is not True:
                        reasons.append("evidence missing: finite samples" if rec.get("samples_finite") is None
                                       else "the samples are not all finite")
                elif row["status"] == "fail" and row["failure_class"] == "time_limit":
                    reasons.append("time limit: no memory result (stop rule 8)")
                elif row["status"] == "fail" and row["failure_class"] not in MEMORY_CLASSES:
                    reasons.append(f"failed by {row['failure_class'] or 'no class'}: no memory result")
                elif row["status"] not in ("fit", "fail"):
                    reasons.append(f"status {row['status']}: no fit and no failure")
                row.update(first_error_line=(rec.get("first_error_line") or "")[:300],
                           accepted="no" if reasons else "yes", reasons=" | ".join(reasons))
                rows.append(row)
    return rows


REFERENCES = {"S": ("StreamFold store mode", "store"), "C-docker": ("Official AF3", "stock")}   # af3_time.py:53


def reference_rows(root, warnings):
    """The rows of store mode and official AF3 in the time jobs, from the records of tier1_timing.sh in each
    time/n<N>/r<r>/ folder. The checks restate the comparison's time rows (tools/tier2_reference/collect.py:1126-1208):
    the comparison's collector accepted the run, the monitor saw busy samples at generation 5 x16 on the card of
    record, no other job of ours ran, the settings are 5 samples, 4 trunk passes and 200 steps (official AF3 at seed
    1), a warm forward was asked for, the caches started empty, and each forward finished with finite samples. The
    record's commit must be a clean git describe string (collect.py:1062-1068) and the commit of the job's kit rows."""
    time_root = root / "time"
    tsvs = sorted(time_root.glob("n*/r*/runs_*.tsv"))
    if not tsvs:
        _lost_references(root, set(), warnings)
        return []
    sys.path.insert(0, str(REPO))
    # the repository's environment, Python 3.11 or later
    from tools.tier2_reference import collect as comparison

    stage1 = comparison.stage1
    collected = comparison.collector_rows(time_root)
    rows, seen = [], set()
    for tsv in tsvs:
        troot, job = tsv.parent, tsv.stem.split("_", 1)[1]
        n, r = int(troot.parent.name[1:]), int(troot.name[1:])
        gate_job = TIME_JOBS.get((n, r), "unknown")
        mon = troot / "monitor" / f"gpu_{job}.csv"
        samples = list(csv.DictReader(open(mon, newline=""), skipinitialspace=True)) if mon.is_file() else []
        iso = stage1.isolation_lines(troot)
        kit_commits = {str(rec.get("commit")) for folder in troot.iterdir() if folder.is_dir() and kit_and_mode(folder.name)[0]
                       for rec in _statuses(folder) if rec.get("commit")}
        # runs_<job>.tsv counts tier1_timing.sh's own runs, so the place among the job's eight processes comes from
        # the job's order file
        order, shared = time_job_records(troot)
        for run in csv.DictReader(open(tsv, newline=""), delimiter="\t"):
            arm = run["id"]
            if arm not in REFERENCES:
                warnings.append(f"{tsv.relative_to(root)}: run {arm} is no program of the kit gate")
                continue
            seen.add((troot, job, arm))
            place = (order.get((job, arm)) or {}).get("position", "")
            win = samples[int(run["samples_from"]):int(run["samples_to"])]
            busy = [x for x in win if stage1.is_busy(x)]
            low = [x for x in busy if int(x["pcie.link.gen.current"]) < 5 or int(x["pcie.link.width.current"]) < 16]
            buses = sorted({x["pci.bus_id"] for x in win})
            mine = [x for x in iso if x["job"] == job and x["repeat"] == run["repeat"]
                    and x["args"].startswith(f"{arm} --lengths {run['N']} ")]
            probe, summary = comparison.run_summary(troot, run, job)
            kind = comparison.arm_kind(arm)
            label = probe["arm"] if probe else arm
            c = collected.get((str(troot.resolve()), run["repeat"], label, run["N"]))
            reasons = [] if place else [f"evidence missing: order_in_job (order_{job}.tsv)"]
            if (job, arm) in shared:
                reasons.append(f"the time job logged before {shared[(job, arm)]} (stop rule 3)")
            if c is None or c["accepted"] != "yes":
                reasons.append("the comparison's collector rejected it: " + (c["reason"] if c else "no row"))
            if not busy:
                reasons.append("no busy sample (P0 at 50% use or more)")
            elif low:
                reasons.append(f"{len(low)} busy samples below generation 5 x16 (stop rule 4)")
            if not buses or not all(b.lower().endswith(BUS) for b in buses):
                reasons.append(f"ran on bus {' '.join(buses) or 'unknown'}, not the card of record {BUS} (stop rule 4)")
            if mine:
                reasons.append(f"other jobs of ours ran on {mine[0]['node']}: {mine[0]['others']} (stop rule 3)")
            st, pdir = comparison.status_of(summary, probe) if probe else ({}, None)
            cmd, env = comparison.command_of(pdir)
            s = comparison.af3_settings(kind, cmd)
            forwards = comparison.af3_forwards(kind, st)
            if probe is None:
                reasons.append(f"no record: the run exited {run['exit']}")
            else:
                reasons += comparison.setting_problems(s, seed=kind != "streamfold")
                if s["warmup"] is not True:
                    reasons.append("no warm forward was requested")
                if not label.endswith("-fresh"):
                    reasons.append("the process did not start with empty compile caches (stop rule 5)")
                tokens = st.get("num_tokens") if kind == "streamfold" else comparison.flag(cmd, "--seq-len")
                if str(tokens) != run["N"]:
                    reasons.append(f"the input holds {tokens} tokens, not {run['N']}")
                short = str(probe.get("commit") or "")   # git describe: <sha> or <tag>-<n>-g<sha>; -dirty fails
                sha = re.fullmatch(r"(?:.+-\d+-g)?([0-9a-f]{7,40})", short)
                if not sha:
                    reasons.append(f"the record names commit {short or 'none'}, no clean commit")
                elif kit_commits and not any(c.startswith(sha[1]) for c in kit_commits):
                    reasons.append(f"the record names commit {short}, the job's kit rows "
                                   f"{' '.join(sorted(c[:12] for c in kit_commits))}")
            program, mode = REFERENCES[arm]
            official = kind == "official"
            for i, item in enumerate(("cold", "warm")):
                f = forwards[i] if i < len(forwards) else None
                checks = list(reasons)
                fit = probe is not None and probe.get("status") == "fit" and run["exit"] == "0"
                if not fit:
                    checks.insert(0, f"no time: the run ended {(probe or {}).get('status', 'without a record')} with "
                                     f"exit {run['exit']}")
                elif not (f and f.get("execute_s") is not None and f.get("coords_finite") is True):
                    checks.insert(0, f"no time: forward {i + 1} did not finish with finite samples")
                rows.append({
                    "job": gate_job, "job_name": f"kb-time-n{n}-r{r}", "slurm_job": job, "label": label,
                    "superseded": 0, "repeat": r, "order_in_job": place, "program": program, "config": arm, "kit": "",
                    "mode": mode, "N": n, "padded_length": n, "samples": s["samples"], "trunk_passes": s["trunk_passes"],
                    "steps": s["steps"], "status": (probe or {}).get("status", "no record"),
                    "failure_class": (probe or {}).get("failure_class") or "", "process_wall_s": (probe or {}).get("wall_s"),
                    "allocated_peak_gib": "" if official or not f else f.get("allocated_peak_gib"),
                    "reserved_peak_gib": "" if official or not f else f.get("reserved_peak_gib"),
                    "xla_in_use_peak_gib": f.get("allocated_peak_gib") if official and f else "",
                    "memory_counter": COUNTER["jax"] if official else COUNTER["torch"],
                    "memory_scope": MEMORY_SCOPE["reference"], "item": item, "kind": item,
                    "forward_s": f.get("execute_s") if f else "",
                    "samples_finite": _yes(f.get("coords_finite")) if f else "",
                    "link_ok": run.get("link_ok", ""), "node_free": "no" if mine else "yes", "fork_tag": "",
                    "model": "AlphaFold 3, DeepMind's weights", "bus": (probe or {}).get("pci_bus"),
                    "node": (probe or {}).get("node"), "commit": (probe or {}).get("commit"),
                    "accepted": "no" if checks else "yes", "reasons": " | ".join(checks)})
    _lost_references(root, seen, warnings)
    return rows


def _lost_references(root, seen, warnings):
    """A process of store mode or official AF3 in an order file with no run record of tier1_timing.sh."""
    for troot in sorted((root / "time").glob("n*/r*")):
        for (job, prog), row in time_job_records(troot)[0].items():
            if prog in REFERENCES and (troot, job, prog) not in seen:
                warnings.append(f"{troot.relative_to(root)}: process {row['position']} ({prog}) of job {job} exited "
                                f"{row['exit']} and left no run of tier1_timing.sh")


def identity_rows(root):
    """P2: the output files of exact against those of off, by the SHA-256 that each item's status names. The JAX kit
    pairs exact with off's identity call, which reads exact's cache class. The PyTorch kit pairs exact with off. The
    provenance comes from exact's first item. Two calls of another commit, kit revision, weights or card (bus) compare
    nothing."""
    rows = []
    for kit, (exact, off) in IDENTITY_PAIRS.items():
        row = dict.fromkeys(IDENTITY_COLUMNS, "")
        row.update(kit=kit, job="K0", job_name="kb-smoke", exact_label=exact, off_label=off)
        sides = [_statuses(root / "smoke" / label) for label in (exact, off)]
        recs = sides[0] + sides[1]
        if recs:
            row.update(_provenance(recs[0]),
                       slurm_job="+".join(dict.fromkeys(str(r.get("slurm_job")) for r in recs)))
        differ_in = [key for key, value in (("commit", lambda r: r.get("commit")),
                                            ("kit_revision", lambda r: r.get("kit_revision")),
                                            ("weights", lambda r: (r.get("weights") or {}).get("sha256_12")),
                                            ("bus", lambda r: r.get("bus")))
                     if len({value(r) for r in recs}) > 1]
        digests = [{(r.get("item"), name): sha for r in recs for name, sha in (r.get("output_sha256") or {}).items()}
                   for recs in sides]
        missing = [label for label, recs, d in zip((exact, off), sides, digests)
                   if not recs or not d or any(not r.get("output_sha256") for r in recs)]
        if missing:
            row.update(identical="", reason=f"evidence missing: output_sha256 of {' and '.join(missing)}")
        elif differ_in:
            row.update(identical="", reason=f"the two calls differ in {' and '.join(differ_in)}")
        elif set(digests[0]) != set(digests[1]):
            row.update(identical="", reason="evidence missing: the two calls wrote different files")
        else:
            differ = sorted(k for k in digests[0] if digests[0][k] != digests[1][k])
            row.update(files_compared=len(digests[0]), files_equal=len(digests[0]) - len(differ),
                       first_differing_file=": ".join(differ[0]) if differ else "",
                       identical="no" if differ else "yes")
        rows.append(row)
    return rows


QUEUE_FILES = ("queue_k0.txt", "queue.txt", "queue_k2.txt")   # K0, then K1 and K2 (kitbench_queues.py QUEUES), then K2 after decision 270


def queue_jobs(folders, warnings):
    """{job ID: -J name} from the throttle's records of the queues in QUEUE_FILES, QUEUE.submitted beside each
    QUEUE in the folders. A record has one row per submitted job: its time, job ID, queue line and sbatch command
    (throttle_submit.sh:173). None, with a warning, when no folder holds a record."""
    jobs, found = {}, False
    for folder in folders:
        for queue in QUEUE_FILES:
            path = Path(folder) / f"{queue}.submitted"
            if not path.is_file():
                continue
            found = True
            for row in csv.reader(open(path, newline=""), delimiter="\t"):
                name = re.search(r" -J (\S+)", row[3]) if len(row) >= 4 and row[1].isdigit() else None
                if name:
                    jobs[row[1]] = name.group(1)
    if not found:
        warnings.append(f"no queue record ({' or '.join(q + '.submitted' for q in QUEUE_FILES)}) in "
                        f"{' or '.join(sorted(str(f) for f in folders))}: the rows' jobs are not checked")
        return None
    return jobs


def _queue_why(job, name, jobs):
    return (f"job {job} is in no queue record" if job not in jobs else
            f"job {job} ran as {jobs[job]}, not {name}" if jobs[job] != name else None)


def queue_reasons(rows, jobs):
    """A row whose job no queue record submitted, or submitted under another name, is no record of the gate."""
    for row in rows:
        why = _queue_why(str(row["slurm_job"]), row["job_name"], jobs)
        if why:
            row["reasons"] = " | ".join(x for x in (row["reasons"], why) if x)
            row["accepted"] = "no"


def identity_queue_reasons(rows, jobs):
    """The same rule for an identity row: each job of its two calls (slurm_job "a+b") must be a kb-smoke job of a
    queue record. Otherwise the row compares nothing."""
    for row in rows:
        whys = [w for job in str(row["slurm_job"]).split("+") if job
                for w in [_queue_why(job, row["job_name"], jobs)] if w]
        if whys:
            row["reason"] = " | ".join(x for x in (row["reason"], *whys) if x)
            row["identical"] = ""


def bench(root, slurm_logs=(), out=BENCH_OUT, smoke=None):
    root = Path(root)
    smoke = Path(smoke) if smoke else root
    folders = {root, smoke}
    limited = time_limited_jobs([*slurm_logs, *(p.parent for f in folders for p in f.glob("**/slurm-*.out"))])
    warnings = []
    timing = timing_rows(root, limited, warnings, smoke) + reference_rows(root, warnings)
    probes = search_rows(root, limited, warnings)
    jobs = queue_jobs(sorted(folders), warnings)
    if jobs is not None:
        queue_reasons(timing + probes, jobs)
    identity = identity_rows(smoke)
    if jobs is not None:
        identity_queue_reasons(identity, jobs)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, columns, rows in (("kitbench_timing_h100.csv", TIMING_COLUMNS, timing),
                                ("kitbench_ceiling_probes_h100.csv", PROBE_COLUMNS, probes),
                                ("kitbench_identity_h100.csv", IDENTITY_COLUMNS, identity)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for line in dict.fromkeys(warnings):
        print(f"WARN: {line}", file=sys.stderr)
    print(f"kit_collect --bench: {len(timing)} timing rows ({sum(r['accepted'] == 'yes' for r in timing)} accepted), "
          f"{len(probes)} probe rows, {len(identity)} identity rows into {out}")
    return timing, probes, identity, warnings


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument("--slurm-logs", nargs="*", default=[], type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--bench", action="store_true", help="collect the kit gate's run folder (kitbench_<date>/)")
    ap.add_argument("--smoke", type=Path, default=None, help="--bench: the kitbench_<date>/ folder of the smoke")
    ap.add_argument("--records", nargs="*", default=[], type=Path,
                    help="the folders of the queue records (<queue>.submitted, <queue>.chain_<stamp>.tsv)")
    a = ap.parse_args(argv)
    if a.bench:
        if a.records:
            ap.error("--records is not for --bench, which reads its own queue records")
        if len(a.roots) != 1:
            ap.error("--bench takes one RUN_ROOT; name the smoke's folder with --smoke")
        bench(a.roots[0], a.slurm_logs, a.out or BENCH_OUT, a.smoke)
    elif a.smoke:
        ap.error("--smoke needs --bench")
    else:
        collect(a.roots, a.slurm_logs, a.out or OUT, a.records)
    return 0


if __name__ == "__main__":
    sys.exit(main())
