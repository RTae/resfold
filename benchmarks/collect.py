#!/usr/bin/env python3
"""Collect measurement records and compare compatible runs."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# Every path to another script, relative to the checkout. A move of a script changes this one table.
SCRIPTS = {"record": "benchmarks/run/record.py"}
RUN = ("run_id", "runner", "driver", "search", "repeat", "order_in_job", "profiled", "report")
CONFIGURATION = ("program", "model", "configuration", "mode", "offload", "options", "samples", "trunk_passes", "steps",
                 "seed", "precision", "kernels", "cuda_graph", "allocator", "xla_flags", "weights")
INPUT = ("input", "input_kind", "tokens", "run_bucket", "padded_tokens", "atoms", "msa_rows", "batch_sha256",
         "ccd_sha256", "shared_batch")
VALUE = ("forward", "metric", "quantity", "phase", "value", "unit", "counter", "timing", "scope", "reference_run_id")
OUTCOME = ("status", "failure_class", "failure_phase", "failure_line", "coords_finite")
PROVENANCE = ("job", "node", "gpu", "pci_bus", "gpu_uuid", "card_of_record", "driver", "torch", "cuda", "tool_version",
              "commit", "dirty_files", "run_start", "run_end", "other_jobs_of_ours_start", "other_jobs_of_ours_end",
              "link_samples", "link_max_gen", "link_min_width", "compile_cache_empty")
TEMPLATE_BANDS = "template_output_in_bands"   # the status's name of the template switch in effect
ATTENTION = ("attention_batch_group", "attention_key_mask")   # the launch of triangle attention (attention_launch)
TILE = "attention_tile"   # the flash tile of triangle attention (attention_tile)
LAYOUT = "atom_layout"   # the flat atom list of the atom modules (atom_layout)
COLUMNS = RUN + CONFIGURATION + (TEMPLATE_BANDS,) + ATTENTION + (TILE, LAYOUT) + INPUT + VALUE + OUTCOME + tuple(
    f"provenance_{k}" for k in PROVENANCE) + ("accepted", "reasons", "record")
CEILING_COLUMNS = ("search", "configuration", "options", "offload_phases", TEMPLATE_BANDS, *ATTENTION, "allocator",
                   "program", "model", "input", "probe_settings", "check_settings", "largest_fit", "smallest_failure",
                   "open", "stop", "job", "commit")
SAVE_OUTPUTS = "save_outputs=true"   # the option of a run that kept its arrays (benchmarks/run/streamfold_run.py)
TRACED = "memory_history="   # the option of a run with an allocator trace, before its phase (streamfold_run.py)
LINK_GEN, LINK_WIDTH = 5, 16   # the link of fuse1's card of record (benchmarks/measure_all.sh, isolation)
FOREIGN_GIB = 0.75   # memory outside our processes above which a time pair drops: above the card's own baseline
                     # of 0.472 GiB in S1's first probe (owner 257 a, gate 22's drop rule)


def load(key):
    spec = importlib.util.spec_from_file_location(f"collect_{key}", REPO / SCRIPTS[key])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


record = load("record")


class RatioRefused(ValueError):
    """Two values that no ratio may join."""


def records(roots):
    """Each record under the roots, with its path, in path order."""
    found = []
    for root in roots:
        root = Path(root)
        paths = [root] if root.name == record.RECORD else sorted(root.rglob(record.RECORD))
        found += [(path, record.read(path)) for path in paths]
    return found


def template_bands(rec):
    """Whether ``rec``'s template module ran its output product in bands of rows, by the module docstring's rule, or
    None when the run left no status and its configuration names no switch."""
    status = rec.get("runner_status") or {}
    if TEMPLATE_BANDS in status:
        return bool(status[TEMPLATE_BANDS])
    named = rec["configuration"].get(TEMPLATE_BANDS)
    return None if named is None and not status else bool(named)


def attention_launch(rec):
    """The group and the key mask's layout of ``rec``'s triangle attention, by the module docstring's rule."""
    c, status = rec["configuration"], rec.get("runner_status") or {}
    for source in (status, c):
        if ATTENTION[1] in source:
            return source.get(ATTENTION[0]), source[ATTENTION[1]]
    name = c.get("attention_kernel") or ""
    if not name and c.get("program") != "ours":
        return None, None
    return int(name.removeprefix("triton-g")) if name.startswith("triton-g") else None, "band-copy"


def attention_tile(rec):
    """The flash tile of ``rec``'s triangle attention, by the module docstring's rule, or None."""
    for source in (rec.get("runner_status") or {}, rec["configuration"]):
        if TILE in source:
            return source[TILE]
    return None


def atom_layout(rec):
    """The flat atom list of ``rec``'s atom modules, by the module docstring's rule, or None."""
    for source in (rec.get("runner_status") or {}, rec["configuration"]):
        if LAYOUT in source:
            return source[LAYOUT]
    return None


def offload_phases(c):
    """The column offload_phases of a record's configuration ``c``: the phases of the whole-run offload, joined by ",",
    in a record from before the offload list, and the list in a later record, which names its list in ``chain``'s
    company (benchmarks/run/streamfold_run.py, configuration). Both read "" without an offload."""
    if "offload_phases" in c or "chain" not in c:
        return ",".join(c.get("offload_phases") or ())
    return "" if c.get("offload") in (None, "none") else c["offload"]


def same_configuration(a, b):
    """Whether two records are of one configuration (:func:`configuration_of`). A template product that one of them
    does not know (None) matches either product."""
    x, y = configuration_of(a), configuration_of(b)
    return x[:4] + x[5:] == y[:4] + y[5:] and (x[4] == y[4] or None in (x[4], y[4]))


def configuration_of(rec):
    """What two records of one configuration share: the program, the configuration, the options, the offload phases,
    the template product, the allocator and the launch of triangle attention. A bracket row names each of them."""
    c = rec["configuration"]
    return (c.get("program"), c.get("configuration"), c.get("options"), offload_phases(c), template_bands(rec),
            c.get("allocator"), *attention_launch(rec))


def card_not_clear(rec):
    """Why the samples of ``rec`` do not show its card clear of other processes, or None. Even a bare CUDA context of
    another program can compute beside a timed run, so a foreign process, more than FOREIGN_GIB outside our processes
    or a run without a reading drops the run's pair. A record from before the sampler read the card's memory has no
    memory_samples, and the rule leaves it alone."""
    prov = rec["provenance"]
    if "memory_samples" not in prov:
        return None
    if prov.get("foreign_pids"):
        return "another process on the card: " + ", ".join(str(pid) for pid in prov["foreign_pids"])
    if (prov.get("foreign_memory_max_gib") or 0) > FOREIGN_GIB:
        return f"{prov['foreign_memory_max_gib']} GiB outside our processes"
    if not prov.get("memory_samples"):
        return "no reading of the card's memory"
    return None


def pair_of(rec):
    """The line of measure_all.sh that a run belongs to: its job, repeat, model, mode, offload, input and the folder of
    its pair's first run. The variants of one line, its on-against-off pair, share it. A run of a pair names that
    folder (``run.pair_first``, streamfold_run.first_of_pair), and the key then leaves out the offload list, so a pair
    of two lists keeps one key. A record from before the folder, or a run outside a pair, has None there."""
    c, first = rec["configuration"], rec["run"].get("pair_first")
    return (rec["provenance"].get("job"), rec["run"].get("repeat"), c.get("model"), c.get("mode"),
            None if first else c.get("offload"), rec["input"].get("input"), first)


def dropped_pairs(found):
    """{pair: reason} of each pair of the records ``found`` with a run whose card was not shown clear."""
    out = {}
    for _, rec in found:
        why = card_not_clear(rec)
        if why and pair_of(rec) not in out:
            out[pair_of(rec)] = f"run {rec['run'].get('run_id')}: {why}"
    return out


def reasons_for(rec, value, dropped=None):
    """Why a row of ``rec`` with ``value`` (None for a run without values) is not accepted; empty when it is.
    ``dropped`` is the reason that drops the run's pair (:func:`dropped_pairs`), or None."""
    out, outcome, prov = [], rec["outcome"], rec["provenance"]
    if outcome.get("status") not in record.WITH_VALUES:
        out.append(f"status {outcome.get('status')}")
    elif outcome.get("coords_finite") is not True:
        out.append("coordinates not checked or not finite")
    if prov.get("dirty_files") or str(prov.get("commit") or "").endswith("-dirty"):
        out.append("the checkout had changed files")
    if value is not None and not prov.get("gpu"):
        out.append("the record names no GPU")   # record.card_identity was not certain of the card
    if value is not None and value["metric"] == "time":
        if prov.get("card_of_record") is not True:
            out.append("not the card of record")
        for key in ("other_jobs_of_ours_start", "other_jobs_of_ours_end"):
            if prov.get(key) is None:
                out.append("no squeue reading of other jobs")
                break
            if prov.get(key):
                out.append(f"other jobs of ours on the node: {', '.join(prov[key])}")
                break
        if (prov.get("link_max_gen") or 0) < LINK_GEN or (prov.get("link_min_width") or 0) < LINK_WIDTH:
            out.append(f"the link was not seen at generation {LINK_GEN} x{LINK_WIDTH}")
        if str(value.get("forward") or "").startswith("cold") and prov.get("compile_cache_empty") is not True:
            out.append("the compile cache was not known to be empty")
        if any(o.startswith(TRACED) for o in (rec["configuration"].get("options") or "").split(";")):
            out.append("an allocator trace ran inside the timed phases")
        if dropped:
            out.append(f"the pair dropped, {dropped}")
    return out


def failed_values(path, rec):
    """The phase peaks of a run that did not fit (record.failure_values): from its status, or from the log that the
    record names beside it when the status is older."""
    if rec["outcome"].get("status") in record.WITH_VALUES:
        return []
    log = Path(path).parent / rec["run"]["log"] if rec["run"].get("log") else None
    warmup = rec["configuration"].get("warmup")
    return record.failure_values(rec.get("runner_status") or {}, Path(rec["run"].get("driver") or "").stem,
                                 log=log.read_text(errors="replace") if log and log.is_file() else None,
                                 warmup=None if warmup is None else bool(warmup))


def rows_of(path, rec, dropped=None):
    base = {**{k: rec["run"].get(k) for k in RUN}, **{k: rec["configuration"].get(k) for k in CONFIGURATION},
            TEMPLATE_BANDS: template_bands(rec), **dict(zip(ATTENTION, attention_launch(rec))),
            TILE: attention_tile(rec), LAYOUT: atom_layout(rec),
            **{k: rec["input"].get(k) for k in INPUT}, **{k: rec["outcome"].get(k) for k in OUTCOME},
            **{f"provenance_{k}": rec["provenance"].get(k) for k in PROVENANCE}, "record": str(path)}
    for key in ("other_jobs_of_ours_start", "other_jobs_of_ours_end"):
        if isinstance(base[f"provenance_{key}"], list):
            base[f"provenance_{key}"] = ";".join(base[f"provenance_{key}"])
    out = []
    for value in rec["values"] or failed_values(path, rec) or [None]:
        reasons = reasons_for(rec, value, dropped)
        out.append({**base, **{k: (value or {}).get(k) for k in VALUE}, "accepted": not reasons,
                    "reasons": "; ".join(reasons)})
    return out


def collect_runs(roots):
    """The rows of every record under the roots, the count of profiled records left out and the dropped pairs."""
    every = records(roots)
    found = [(path, rec) for path, rec in every if rec["run"].get("profiled", "none") == "none"]
    rows, profiled, drops = [], len(every) - len(found), dropped_pairs(found)
    for path, rec in found:
        rows += rows_of(path, rec, drops.get(pair_of(rec)))
    return rows, profiled, drops


def run_folder(search, row):
    """The folder of one length of the search file ``search``. length_search.sh writes it beside search.json, as
    ``n<length>-<kind>`` or ``n<length>-<kind>-again`` (benchmarks/length_search.sh:193,198), and search.json names it
    by its path on the cluster. So a copy of the search's tree finds each run by that name beside the search file."""
    return Path(search).parent / Path(row["folder"]).name


def ceiling_rows(roots):
    """The bracket of record of each length search under the roots. A search with a length whose record is missing
    beside its search file forms no bracket, as its configuration and settings are not known."""
    out = []
    for root in roots:
        for path in sorted(Path(root).rglob("search.json")):
            search = json.loads(path.read_text())
            fits, fails, first, settings, mixed, missing, bands = [], [], {}, {}, set(), [], None
            jobs, commits = {}, {}   # each in the order of its first record, as a dict keeps it
            for row in search["lengths"]:
                folder = run_folder(path, row)
                rec = record.read(folder) if (folder / record.RECORD).is_file() else None
                if rec is None:
                    missing.append(folder.name)
                status = rec["outcome"]["status"] if rec else row["status"]
                if rec and not first:
                    first = rec
                if rec and bands is None:   # the first record that knows its template product
                    bands = template_bands(rec)
                if rec:
                    jobs.setdefault(str(rec["provenance"].get("job")), None)
                    commits.setdefault(str(rec["provenance"].get("commit")), None)
                if rec:
                    c = rec["configuration"]
                    named = f"{c.get('samples')} samples, {c.get('trunk_passes')} passes, {c.get('steps')} steps"
                    if settings.setdefault(row["search"], named) != named:
                        mixed.add(f"two {row['search']} settings")
                    if not same_configuration(rec, first):
                        mixed.add("two configurations")
                if status == "fit" and row["search"] == "check":
                    fits.append(row["length"])
                if status == "oom":
                    fails.append(row["length"])
            config = (first or {}).get("configuration", {})
            stop = search.get("stop", "")
            if mixed:   # a resume of another configuration or settings
                stop = f"refused: the records name {' and '.join(sorted(mixed))}"
            if missing:   # such as a copy of search.json without its run folders
                stop = f"refused: no {record.RECORD} in {', '.join(missing)} beside {path}"
            fit = max(fits) if fits and (stop == "bracket" or stop.startswith("fit at the cap")) else None
            above = [f for f in fails if fit is not None and f > fit]
            out.append({"search": str(path.parent), "configuration": config.get("configuration"),
                        "options": config.get("options"), "offload_phases": offload_phases(config),
                        TEMPLATE_BANDS: bands, **dict(zip(ATTENTION, attention_launch(first) if first else ())),
                        "allocator": config.get("allocator"),
                        "program": config.get("program"), "model": config.get("model"),
                        "input": str((first or {}).get("input", {}).get("input", "")).split("/n")[0],
                        "probe_settings": settings.get("probe"), "check_settings": settings.get("check"),
                        "largest_fit": fit, "smallest_failure": min(above) if above else None,
                        "open": fit is not None and not above and stop.startswith("fit at the cap"), "stop": stop,
                        "job": ";".join(jobs), "commit": ";".join(commits)})
    return out


def write_csv(path, columns, rows):
    """Write ``rows`` under the configuration IDs of the offload list, as a record from before the list keeps its old
    ID."""
    sys.path.insert(0, str(Path(__file__).resolve().parent / "run"))
    import configuration_ids  # benchmarks/run/configuration_ids.py: the records keep their old IDs

    rows = configuration_ids.map_rows(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def saved_outputs(rec):
    """Whether the run kept its arrays: ``save_outputs=true`` among its options (streamfold_run.py)."""
    return SAVE_OUTPUTS in (rec["configuration"].get("options") or "").split(";")


def pick(rec, metric, quantity, forward, phase):
    found = [v for v in rec["values"] if v["metric"] == metric and v["quantity"] == quantity
             and v["forward"] == forward and v["phase"] == phase]
    if len(found) != 1:
        raise RatioRefused(f"{rec['run'].get('run_id')} holds {len(found)} values of {metric} {quantity} "
                           f"{forward} {phase or ''}, not one")
    return found[0]


def run_peers(path):
    """The records of the repeat folder ``r<k>`` of measure_all.sh that holds the run at ``path``
    (benchmarks/measure_all.sh:270), as (path, record): the runs that ``runs`` reads beside it. Empty for a run
    outside such a folder."""
    folder = Path(path).parent if Path(path).name == record.RECORD else Path(path)
    repeat = folder.parent
    return records([repeat]) if repeat.name[:1] == "r" and repeat.name[1:].isdigit() else []


def check_input_identity(a, b):
    """Require shared batch bytes, or a common recorded source for different native formats."""
    inputs = (a["input"], b["input"])
    same_model = a["configuration"].get("model") == b["configuration"].get("model")
    if same_model and all(item.get("shared_batch") is not False for item in inputs):
        identities, keys = inputs, ("batch_sha256",)
    else:
        identities = []
        for rec in (a, b):
            item = rec["input"]
            converted = (rec.get("runner_status") or {}).get("converted_input") or {}
            fold = (converted.get("source") or {}).get("sha256")
            if fold and item.get("fold_input_sha256") and fold != item["fold_input_sha256"]:
                raise RatioRefused("the converted input and manifest name different fold inputs")
            identities.append({
                "fold_input_sha256": fold or item.get("fold_input_sha256"),
                "source_batch_sha256": converted.get("source_batch_sha256") or (
                    item.get("batch_sha256") if rec["configuration"].get("model") == "af3" else None)})
        keys = tuple(key for key in ("fold_input_sha256", "source_batch_sha256")
                     if all(isinstance(item.get(key), str) and item[key].strip() for item in identities))
        if not keys:
            raise RatioRefused("different native input formats have no common recorded source identity")
    for key in keys:
        sa, sb = (item.get(key) for item in identities)
        if not isinstance(sa, str) or not sa.strip() or sa != sb:
            raise RatioRefused(f"the {key} identities differ or are unknown: {sa!r} and {sb!r}")
    if same_model and any(item.get("ccd_sha256") is not None for item in inputs):
        sa, sb = (item.get("ccd_sha256") for item in inputs)
        if not isinstance(sa, str) or not sa.strip() or sa != sb:
            raise RatioRefused(f"the CCD identities differ or are unknown: {sa!r} and {sb!r}")


def ratio(a, b, *, metric, quantity, forward, phase=None, peers=()):
    """``a``'s value over ``b``'s, with both scopes. Raises RatioRefused by the rules of the module docstring.
    ``peers`` are the other records beside the two runs, as (path, record) (:func:`run_peers`). A time value of a run
    whose pair ``runs`` drops among them (:func:`dropped_pairs`) gives no ratio."""
    for rec in (a, b):
        if rec["run"].get("profiled", "none") != "none":
            raise RatioRefused(f"{rec['run'].get('run_id')} ran under {rec['run']['profiled']}")
    va, vb = pick(a, metric, quantity, forward, phase), pick(b, metric, quantity, forward, phase)
    for key in ("unit", "counter", "timing"):
        if va.get(key) != vb.get(key):
            raise RatioRefused(f"the {key}s differ: {va.get(key)!r} and {vb.get(key)!r}")
    if metric == "peak_memory" and saved_outputs(a) != saved_outputs(b):
        raise RatioRefused("one run saved its arrays and the other did not, and the kept arrays can raise a peak")
    for group, key in (("input", "input"), ("input", "padded_tokens"), ("configuration", "samples"),
                       ("configuration", "trunk_passes"), ("configuration", "steps")):
        sa, sb = a[group].get(key), b[group].get(key)
        if sa is None or sa != sb:
            name = "padded token counts" if key == "padded_tokens" else f"{key} values"
            raise RatioRefused(f"the {name} differ or are unknown: {sa!r} and {sb!r}")
    check_input_identity(a, b)
    drops = dropped_pairs([(None, a), (None, b)] + [(path, rec) for path, rec in peers
                                                    if rec["run"].get("profiled", "none") == "none"])
    dropped = drops.get(pair_of(a)) or drops.get(pair_of(b))   # the drop rule of runs, over each run's pair
    for rec, v in ((a, va), (b, vb)):
        reasons = reasons_for(rec, v, dropped)
        if reasons:
            raise RatioRefused(f"{rec['run'].get('run_id')} is not accepted: {'; '.join(reasons)}")
    if metric == "time":
        for key in ("job", "gpu_uuid"):
            if a["provenance"].get(key) != b["provenance"].get(key) or a["provenance"].get(key) is None:
                raise RatioRefused(f"a time ratio pairs runs of one job on one card, and the {key}s are "
                                   f"{a['provenance'].get(key)} and {b['provenance'].get(key)}")
    return {"ratio": va["value"] / vb["value"], "a": va["value"], "b": vb["value"], "unit": va["unit"],
            "counter": va["counter"], "scope_a": va["scope"], "scope_b": vb["scope"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    runs = sub.add_parser("runs", help="every record under the roots into one CSV")
    runs.add_argument("roots", nargs="+", type=Path)
    runs.add_argument("--out", type=Path, required=True)
    runs.add_argument("--ceilings", type=Path, help="also the bracket of each length search into this CSV")
    one = sub.add_parser("ratio", help="RUN_A's value over RUN_B's")
    one.add_argument("a", type=Path)
    one.add_argument("b", type=Path)
    one.add_argument("--metric", required=True)
    one.add_argument("--quantity", required=True)
    one.add_argument("--forward")
    one.add_argument("--phase")
    args = parser.parse_args(argv)
    if args.command == "ratio":
        try:
            peers = {str(path): (path, rec) for path, rec in run_peers(args.a) + run_peers(args.b)}
            found = ratio(record.read(args.a), record.read(args.b), metric=args.metric, quantity=args.quantity,
                          forward=args.forward, phase=args.phase, peers=list(peers.values()))
        except RatioRefused as exc:
            print(f"collect.py: no ratio: {exc}", file=sys.stderr)
            return 3
        print(f"{args.a} takes {found['ratio']:.4f} times the {args.metric} {args.quantity} of {args.b} "
              f"({found['counter']}; {found['scope_a']} | {found['scope_b']})")
        return 0
    rows, profiled, drops = collect_runs(args.roots)
    write_csv(args.out, COLUMNS, rows)
    print(f"{args.out}: {len(rows)} rows; {profiled} profiled records left out")
    for (job, repeat, model, mode, offload, name, first), why in drops.items():
        lists = f"/{offload}" if first is None else f" (first run {first})"
        print(f"dropped the time rows of the pair of job {job}, repeat {repeat}, {model}/{mode}{lists} on {name}: "
              f"{why}")
    if args.ceilings:
        brackets = ceiling_rows(args.roots)
        write_csv(args.ceilings, CEILING_COLUMNS, brackets)
        print(f"{args.ceilings}: {len(brackets)} searches")
    return 0


if __name__ == "__main__":
    sys.exit(main())
