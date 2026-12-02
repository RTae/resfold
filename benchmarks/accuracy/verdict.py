#!/usr/bin/env python3
"""Judge paired task accuracy from collected scores and explicitly expected targets.

Average each seed's selected sample within a target, then bootstrap paired target means.
Pair complete runs on one GPU type, preferring store over recompute; report every missing
or ambiguous target. The resolution floor is max(seed-set spread, widest paired 95% margin).
Rule-3 rates keep counted interfaces and every ligand copy, including missing copies as failures.
Port extensions join only their declared seeds and matching feature hashes; floor sets pool
only under the explicit extension protocol. Context descriptions never determine an outcome.
Inputs, fixed floors, success margins and outputs: benchmarks/accuracy/README.md.
"""

import argparse
import builtins
import csv
import importlib.util
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TARGETS = REPO / "benchmarks/figures/data/streamfold/bench_v2_targets.csv"
OFFICIAL, STORE, RECOMPUTE = "official AF3", "StreamFold", "StreamFold recompute"
# The port accuracy test: each pair's reference and port in its rows (collect.py), read as OFFICIAL and STORE
PAIRS = {"boltz2": ("native Boltz-2", "Boltz-2 port"), "openfold3": ("native OpenFold3", "OpenFold3 port"),
         "opendde": ("native OpenDDE", "OpenDDE port")}
PAIR_COLUMNS = ["reference_program", "port_program"]
GROUP_COLUMNS = ["group", "test", "gpu_type", "n", "statistic", "lo", "hi", "margin", "outcome", "note"]
TARGET_COLUMNS = ["target", "category", "stratum", "gpu_type", "streamfold_program", "official_folder",
                  "streamfold_folder", "official_seeds", "streamfold_seeds", "official_mean", "streamfold_mean",
                  "difference", "reason"]
RULE3_COLUMNS = ["measure", "group", "test", "gpu_type", "n", "official_rate", "streamfold_rate", "statistic", "lo",
                 "hi", "margin", "outcome", "note"]
RULE3_TARGET_COLUMNS = ["target", "category", "stratum", "gpu_type", "measure", "official_items", "streamfold_items",
                        "official_seeds", "streamfold_seeds", "official_rate", "streamfold_rate", "difference", "reason"]
INTERFACE, LIGAND, LIGAND_VALID = "interface success", "ligand success", "ligand success, PoseBusters-valid"
MEASURE_CATEGORIES = {INTERFACE: ("protein-complex", "protein-nucleic-acid"), LIGAND: ("protein-ligand",),
                      LIGAND_VALID: ("protein-ligand",)}
SCORER_FAULTS = ("error", "no_pocket", "no_common_atoms", "no_superposition", "no_reference_ligand")
# the extension sets of the port accuracy test, which join set A (collect.py, port_accuracy_queues.py)
EXTENSION_SEEDS = {"A2": (6, 7, 8, 9, 10)}
POOLED = "official sets B and C, ten seeds, minus set A"   # the floor's interval under --extend-set


def load_sibling(name):
    spec = importlib.util.spec_from_file_location(f"{name}_tier3_verdict", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


seed_statistics = load_sibling("seed_statistics")


class Problems(list):
    def add(self, text):
        if text not in self:
            self.append(text)


# ---- the rule ------------------------------------------------------------------------------------------------------

def bootstrap(values, draws, seed):
    """``(mean, lo, hi)`` of ``{target: value}``: the mean over targets and the 95% interval of a bootstrap over the
    sorted targets, each end rounded to 4 decimals (benchmarks/figures/plot_results.py:347)."""
    targets = sorted(values)
    xs = [values[t] for t in targets]
    n = len(xs)
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(xs) for _ in range(n)) / n for _ in range(draws))
    lo, hi = seed_statistics.interval(means)
    return round(statistics.fmean(xs), 4), round(lo, 4), round(hi, 4)


def half_width(lo, hi):
    """Half the rounded interval's length, to 5 decimals (benchmarks/figures/plot_results.py:355-356)."""
    return round((hi - lo) / 2, 5)


def floor_rule(half_widths, set_means):
    """``(floor, spread)``: the larger of the widest half-width and the spread of the set means, each mean rounded to
    4 decimals before (``benchmarks/figures/plot_results.py:358-360``)."""
    spread = round(max(set_means) - min(set_means), 4)
    return max(list(half_widths) + [spread]), spread


def outcome(lo, hi, margin):
    if -margin <= lo and hi <= margin:
        return "inside"
    if hi < -margin:
        return "below"
    return "above" if lo > margin else "unresolved"


# ---- the runs --------------------------------------------------------------------------------------------------------

def runs_of(rows, problems):
    """``{(target, gpu_type, set, program, run_folder): {"seeds": planned seeds, "top": {seed: TM-score}}}``."""
    runs = defaultdict(lambda: dict(seeds=set(), top={}))
    for r in rows:
        if not r["seed"] or not r["run_folder"]:
            continue   # an earlier job of a folder, or a target without a record
        run = runs[(r["target"], r["gpu_type"], r["set"], r["program"], r["run_folder"])]
        seed = int(r["seed"])
        run["seeds"].add(seed)
        if r["status"] == "scored" and r["top_ranked"] == "True":
            if seed in run["top"]:
                problems.add(f"{r['target']} {r['program']} {r['run_folder']} seed {seed}: two top-ranked rows")
            run["top"][seed] = float(r["tm_score"])
    return runs


def complete(run):
    return bool(run["seeds"]) and set(run["top"]) == run["seeds"]


def mean_of(run):
    return statistics.fmean(run["top"][s] for s in sorted(run["top"]))


def pair(runs, problems):
    """``{target: pairing}`` of every target that pairs on one GPU type."""
    found = defaultdict(list)
    by_key = defaultdict(list)
    for (target, gpu, set_name, program, folder), run in runs.items():
        if complete(run):
            by_key[(target, gpu, set_name, program)].append((folder, run))
    for target, gpu in sorted({(k[0], k[1]) for k in by_key}):
        official = by_key.get((target, gpu, "A", OFFICIAL), [])
        program = STORE if by_key.get((target, gpu, "A", STORE)) else RECOMPUTE
        sf = by_key.get((target, gpu, "A", program), [])
        if len(official) > 1 or len(sf) > 1:
            problems.add(f"{target} on the {gpu}: {len(official)} complete official runs and {len(sf)} complete "
                         f"{program} runs of set A; keep one of each")
            continue
        if official and sf:
            (off_folder, off), (sf_folder, run) = official[0], sf[0]
            found[target].append(dict(gpu_type=gpu, program=program, official_folder=off_folder,
                                      streamfold_folder=sf_folder, official=off, streamfold=run,
                                      official_mean=mean_of(off), streamfold_mean=mean_of(run),
                                      difference=mean_of(run) - mean_of(off)))
    out = {}
    for target, pairs in found.items():
        if len(pairs) > 1:
            problems.add(f"{target} pairs on {' and '.join(p['gpu_type'] for p in pairs)}; it stays out")
            continue
        out[target] = pairs[0]
    return out


def reason_of(rows, target):
    """The statuses of a target's set-A rows, one count per program, status and failure class."""
    counts = defaultdict(Counter)
    for r in rows:
        if r["target"] == target and r["set"] == "A" and (r["sample"] == "" or r["top_ranked"] == "True"):
            counts[r["program"]][" ".join(x for x in (r["status"], r["failure_class"]) if x)] += 1
    if not counts:
        return "no row"
    return "; ".join(f"{p}: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())) for p, c in sorted(counts.items()))


# ---- main ------------------------------------------------------------------------------------------------------------

def groups_of(paired, meta):
    out = [("all targets", sorted(paired))]
    for key, title in (("gpu_type", "GPU"), ("category", "category"), ("stratum", "stratum")):
        values = sorted({(paired[t]["gpu_type"] if key == "gpu_type" else meta[t][key]) for t in paired})
        for value in values:
            members = [t for t in sorted(paired)
                       if (paired[t]["gpu_type"] if key == "gpu_type" else meta[t][key]) == value]
            out.append((f"{title} {value}", members))
    return out


def floors(paired, runs, results, draws, seed, fixed, min_group, problems):
    """The floor of each GPU type and its tests, as rows of ``results``. Returns the details of each floor."""
    details = {}
    gpu_rows = {r["group"]: r for r in results}
    for gpu in sorted({p["gpu_type"] for p in paired.values()}):
        sets = {"A": {}, "B": {}, "C": {}}
        for t in sorted(t for t, p in paired.items() if p["gpu_type"] == gpu):
            found = {}
            for name in "BC":
                done = [r for k, r in runs.items() if k[:4] == (t, gpu, name, OFFICIAL) and complete(r)]
                if len(done) > 1:
                    problems.add(f"{t} on the {gpu}: {len(done)} complete official runs of set {name}")
                if len(done) == 1:
                    found[name] = mean_of(done[0])
            if len(found) == 2:
                sets["A"][t] = paired[t]["official_mean"]
                sets["B"][t], sets["C"][t] = found["B"], found["C"]
        here = {t for t, p in paired.items() if p["gpu_type"] == gpu}
        with_bc = {k[0] for k, r in runs.items() if k[1] == gpu and k[2] in ("B", "C") and complete(r)}
        out = dict(not_paired=sorted(with_bc - here),   # pair on another GPU type, or not at all
                   incomplete=sorted(here - set(sets["A"])) if with_bc else [])   # set B or set C not complete
        everyone = gpu_rows[f"GPU {gpu}"]
        T = sorted(sets["A"])
        if not T:
            if gpu in fixed:
                f = fixed[gpu]
                details[gpu] = dict(kind="fixed", floor=f, n=0, **out)
                results.append(dict(group=f"GPU {gpu}", test="floor of L1 and L2, other targets", gpu_type=gpu,
                                    n=everyone["n"], statistic=everyone["statistic"], lo=everyone["lo"],
                                    hi=everyone["hi"], margin=f, outcome=everyone["outcome"] and outcome(
                                        everyone["lo"], everyone["hi"], f), note=everyone["note"]))
            else:
                details[gpu] = dict(kind="none", n=0, **out)
            continue
        small = len(T) < min_group
        note = f"fewer than {min_group} targets: a description only" if small else ""
        widths, pair_rows = [], []
        for x, y in (("A", "B"), ("A", "C"), ("B", "C")):
            stat, lo, hi = bootstrap({t: sets[y][t] - sets[x][t] for t in T}, draws, seed)
            widths.append(half_width(lo, hi))
            pair_rows.append(dict(group=f"floor {gpu}", test=f"official set {y} minus set {x}", gpu_type=gpu,
                                  n=len(T), statistic=stat, lo=lo, hi=hi, margin="", outcome="",
                                  note=f"half-width {widths[-1]}"))
        means = {s: round(statistics.fmean(sets[s][t] for t in T), 4) for s in "ABC"}
        floor, spread = floor_rule(widths, means.values())
        bc_floor, _ = floor_rule(widths[2:], [means["B"], means["C"]])
        details[gpu] = dict(kind="measured", floor=floor, spread=spread, set_means=means, half_widths=widths,
                            bc_floor=bc_floor, n=len(T), targets=T, **out)
        results.extend(pair_rows)
        stat, lo, hi = bootstrap({t: paired[t]["difference"] for t in T}, draws, seed)
        for test, f in (("floor", floor), ("floor of set B against set C", bc_floor)):
            results.append(dict(group=f"floor {gpu}", test=test, gpu_type=gpu, n=len(T), statistic=stat, lo=lo,
                                hi=hi, margin=f, outcome="" if small else outcome(lo, hi, f), note=note))
        results.append(dict(group=f"GPU {gpu}", test="floor", gpu_type=gpu, n=everyone["n"],
                            statistic=everyone["statistic"], lo=everyone["lo"], hi=everyone["hi"], margin=floor,
                            outcome=everyone["outcome"] and outcome(everyone["lo"], everyone["hi"], floor),
                            note=everyone["note"]))
    return details


def verdict(rows, meta, draws=20000, seed=0, margin=0.02, min_group=5, fixed=None):
    """``(paired, results, missing, problems, floors)``: the pairings, one result per group and test, the missing
    targets and the floor of each GPU type."""
    problems = Problems()
    runs = runs_of(rows, problems)
    paired = {t: p for t, p in pair(runs, problems).items() if t in meta}
    results = []
    for name, members in groups_of(paired, meta):
        if not members:
            results.append(dict(group=name, test="margin", gpu_type="", n=0, statistic=None, lo=None, hi=None,
                                margin=margin, outcome="", note="no target pairs"))
            continue
        stat, lo, hi = bootstrap({t: paired[t]["difference"] for t in members}, draws, seed)
        small = len(members) < min_group
        results.append(dict(group=name, test="margin", gpu_type="", n=len(members), statistic=stat, lo=lo, hi=hi,
                            margin=margin, outcome="" if small else outcome(lo, hi, margin),
                            note=f"fewer than {min_group} targets: a description only" if small else ""))
    missing = {t: reason_of(rows, t) for t in sorted(meta) if t not in paired}
    details = floors(paired, runs, results, draws, seed, fixed or {}, min_group, problems)
    return paired, results, missing, problems, details


# ---- decision rule 3 --------------------------------------------------------------------------------------------------

def measure_of(row):
    """The measures that a counted rule-3 row enters, with its success in each. A scored copy without a PoseBusters
    result gives None: the check did not run."""
    if row["counted"] != "True":
        return {}
    ok = row["success"] == "True"
    if row["kind"] == "ligand":
        valid = None if row["rule3_status"] == "scored" and row["pb_valid"] == "" else row["pb_valid"] == "True"
        return {LIGAND: ok, LIGAND_VALID: None if valid is None else ok and valid}
    return {INTERFACE: ok}


def rule3_runs(rows):
    """``{(target, gpu_type, set, program, run_folder): {seed: {measure: [successes, counted], "error": n}}}`` of the
    top-ranked rows. A row that the scorer could not score (``SCORER_FAULTS``) is an error of its seed, and a missing
    PoseBusters result counts under ``"missing " + measure``."""
    runs = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0, 0])))
    for r in rows:
        if r["top_ranked"] != "True":
            continue
        seed = runs[(r["target"], r["gpu_type"], r["set"], r["program"], r["run_folder"])][int(r["seed"])]
        if r["rule3_status"] in SCORER_FAULTS:
            seed["error"][0] += 1
        for measure, ok in measure_of(r).items():
            if ok is None:
                seed["missing " + measure][0] += 1
                continue
            seed[measure][0] += ok
            seed[measure][1] += 1
    return runs


def run_rate(run, seeds, measure):
    """``(rate, items, reason)``: the mean over ``seeds`` of the fraction that succeeds, or a reason."""
    missing = [s for s in sorted(seeds) if s not in run]
    if missing:
        return None, 0, f"no rule-3 rows for seeds {missing}"
    errors = [s for s in sorted(seeds) if run[s]["error"][0]]
    if errors:
        return None, 0, f"scorer errors at seeds {errors}"
    unchecked = [s for s in sorted(seeds) if run[s]["missing " + measure][0]]
    if unchecked:
        return None, 0, f"no PoseBusters result at seeds {unchecked}"
    empty = [s for s in sorted(seeds) if not run[s][measure][1]]
    if empty:
        return None, 0, f"no counted item at seeds {empty}"
    rates = [run[s][measure][0] / run[s][measure][1] for s in sorted(seeds)]
    return statistics.fmean(rates), run[sorted(seeds)[0]][measure][1], ""


def rule3_verdict(rows, paired, runs, meta, draws=20000, seed=0, margin=0.10, min_group=5):
    """``(results, targets)``: one row per measure, group and test, and one row per paired target and measure."""
    r3 = rule3_runs(rows)
    results, targets = [], []
    for measure in (INTERFACE, LIGAND, LIGAND_VALID):
        values, rates = {}, {}
        for t in sorted(paired):
            p = paired[t]
            off = r3.get((t, p["gpu_type"], "A", OFFICIAL, p["official_folder"]), {})
            sf = r3.get((t, p["gpu_type"], "A", p["program"], p["streamfold_folder"]), {})
            if meta[t]["category"] not in MEASURE_CATEGORIES[measure]:
                continue
            off_rate, off_items, off_why = run_rate(off, p["official"]["top"], measure)
            sf_rate, sf_items, sf_why = run_rate(sf, p["streamfold"]["top"], measure)
            row = dict(target=t, category=meta[t]["category"], stratum=meta[t]["stratum"], gpu_type=p["gpu_type"],
                       measure=measure, official_items=off_items, streamfold_items=sf_items,
                       official_seeds=len(p["official"]["top"]), streamfold_seeds=len(p["streamfold"]["top"]))
            if off_why or sf_why:
                row["reason"] = "; ".join(x for x in (off_why and f"official AF3: {off_why}",
                                                      sf_why and f"{p['program']}: {sf_why}") if x)
            else:
                values[t], rates[t] = sf_rate - off_rate, (off_rate, sf_rate)
                row.update(official_rate=f"{off_rate:.4f}", streamfold_rate=f"{sf_rate:.4f}",
                           difference=f"{sf_rate - off_rate:.4f}")
            targets.append(row)
        tested = measure != LIGAND_VALID
        for name, members in groups_of({t: paired[t] for t in values}, meta):
            out = dict(measure=measure, group=name, test="margin" if tested else "description", gpu_type="",
                       margin=margin if tested else "")
            if not members:
                results.append(dict(out, n=0, statistic=None, lo=None, hi=None, outcome="",
                                    note="no target has rule-3 rates"))
                continue
            stat, lo, hi = bootstrap({t: values[t] for t in members}, draws, seed)
            small = len(members) < min_group
            note = (f"fewer than {min_group} targets: a description only" if small and tested
                    else "" if tested else "a description only")
            results.append(dict(out, n=len(members), statistic=stat, lo=lo, hi=hi,
                                official_rate=round(statistics.fmean(rates[t][0] for t in members), 4),
                                streamfold_rate=round(statistics.fmean(rates[t][1] for t in members), 4),
                                outcome=outcome(lo, hi, margin) if tested and not small else "", note=note))
        results += floor_sets(r3, paired, runs, values, measure, draws, seed)
    return results, targets


def floor_sets(r3, paired, runs, values, measure, draws, seed):
    """Official AF3's set B and set C minus set A on each GPU type, over the targets where all three sets have rates.
    A description only: rule 3 names no floor."""
    out = []
    for gpu in sorted({paired[t]["gpu_type"] for t in values}):
        sets = {"B": {}, "C": {}}
        for t in sorted(t for t in values if paired[t]["gpu_type"] == gpu):
            a = r3.get((t, gpu, "A", OFFICIAL, paired[t]["official_folder"]), {})
            a_rate, _, _ = run_rate(a, paired[t]["official"]["top"], measure)
            for name in "BC":
                done = [(k, r) for k, r in runs.items() if k[:4] == (t, gpu, name, OFFICIAL) and complete(r)]
                if len(done) != 1:
                    continue
                rate, _, why = run_rate(r3.get(done[0][0], {}), done[0][1]["top"], measure)
                if not why:
                    sets[name][t] = rate - a_rate
        both = sorted(set(sets["B"]) & set(sets["C"]))
        for name in "BC":
            if not both:
                continue
            stat, lo, hi = bootstrap({t: sets[name][t] for t in both}, draws, seed)
            out.append(dict(measure=measure, group=f"floor sets {gpu}", test=f"official set {name} minus set A",
                            gpu_type=gpu, n=len(both), statistic=stat, lo=lo, hi=hi, margin="", outcome="",
                            note="a description only: rule 3 names no floor"))
    return out


# ---- --extend-set: the gate's amendment for ten seeds -------------------------------------------------------------

def join_map(rows, name, problems):
    """``{(target, gpu_type, program, run_folder): set-A run folder or None}`` for each run of the extension set
    ``name`` in the fold rows: the folder of the set-A run of the same target, GPU type and program, or None when the
    join refuses the run, with its PROBLEM (the gate's amendment for ten seeds, rule 5)."""
    folders, seeds, hashes = defaultdict(set), defaultdict(set), defaultdict(set)
    for r in rows:
        if not r["seed"] or not r["run_folder"] or r["set"] not in ("A", name):
            continue
        key = (r["target"], r["gpu_type"], r["program"])
        if r["set"] == "A":
            folders[key].add(r["run_folder"])
        seeds[(r["set"], key, r["run_folder"])].add(int(r["seed"]))
        if r.get("features_sha256", "") not in ("", "-") and r["program"] != OFFICIAL:
            hashes[(r["set"], key)].add(r["features_sha256"])
    out = {}
    for (set_name, key, folder), held in sorted(seeds.items()):
        if set_name != name:
            continue
        t, gpu, program = key
        what = f"{t} {program} on the {gpu}: set {name} run {folder}"
        out[(*key, folder)] = None
        if len(folders[key]) != 1:
            problems.add(f"{what} joins {len(folders[key])} set-A runs ({', '.join(sorted(folders[key]))}); it stays "
                         "out")
            continue
        (a,) = folders[key]
        both = sorted(held & seeds[("A", key, a)])
        if both:
            problems.add(f"{what} holds seeds {both} of the set-A run {a}; it stays out")
        elif sorted(held) != list(EXTENSION_SEEDS[name]):
            problems.add(f"{what} folds seeds {sorted(held)}, not {list(EXTENSION_SEEDS[name])}; it stays out")
        elif hashes[(name, key)] - hashes[("A", key)]:
            problems.add(f"{what} folded the batch {', '.join(sorted(h[:12] for h in hashes[(name, key)]))}, which "
                         f"set A's port rows do not hold; it stays out")
        else:
            out[(*key, folder)] = a
    return out


def extend(rows, name, joins, problems, fill=False):
    """The rows with each row of set ``name`` that has a seed in its joined set-A run (``join_map``), or left out when
    the join refused its run. A row of a job, with no seed, keeps its set. With ``fill`` (the fold rows), a set-A run
    that no run of ``name`` joins gets ``not_run`` rows of ``name``'s seeds, so its target does not pair (the
    amendment's rule 8)."""
    out, joined = [], set()
    for r in rows:
        if r["set"] != name or not r["seed"] or not r["run_folder"]:
            out.append(r)
            continue
        key = (r["target"], r["gpu_type"], r["program"], r["run_folder"])
        if key not in joins:
            problems.add(f"{r['target']} {r['program']} on the {r['gpu_type']}: rows of set {name} in "
                         f"{r['run_folder']} name no run of set {name} in the fold rows")
        if joins.get(key):
            out.append({**r, "set": "A", "run_folder": joins[key]})
            joined.add((*key[:3], joins[key]))
    if fill:
        runs = {}
        for r in rows:
            if r["set"] == "A" and r["seed"] and r["run_folder"]:
                runs.setdefault((r["target"], r["gpu_type"], r["program"], r["run_folder"]), r)
        for key, r in sorted(runs.items()):
            if key not in joined:
                out += [{**r, "seed": str(s), "sample": "", "top_ranked": "False", "status": "not_run",
                         "failure_class": f"no set {name} run", "tm_score": "", "ranking_score": ""}
                        for s in EXTENSION_SEEDS[name]]
    return out


def pooled_floors(paired, runs, results, details, draws, seed, min_group):
    """The floors of ``floors`` read again from 10-seed means (``--extend-set``, the amendment's rule 6). On a GPU type
    with a measured floor, sets B and C of each of its targets pool into one mean over their seeds. The interval of
    that mean minus the joined set A's gives a half-width, and the floor is the larger of the half-width and the
    difference of the two set means, rule 4's two-set form (``floor_rule``). The GPU type's rows of ``floors`` give way
    to the pooled interval, the test of D over its targets and the test of the GPU group, in that order."""
    for gpu, d in details.items():
        if d["kind"] != "measured":
            continue
        T = d["targets"]
        a, bc = {}, {}
        for t in T:
            done = {name: [r for k, r in runs.items() if k[:4] == (t, gpu, name, OFFICIAL) and complete(r)][0]
                    for name in "BC"}   # floors() kept the targets with one complete run of each
            a[t] = paired[t]["official_mean"]
            bc[t] = statistics.fmean([*done["B"]["top"].values(), *done["C"]["top"].values()])
        everyone = next(r for r in results if r["group"] == f"GPU {gpu}" and r["test"] == "margin")
        results[:] = [r for r in results if r["group"] != f"floor {gpu}"
                      and not (r["group"] == f"GPU {gpu}" and r["test"] == "floor")]
        stat, lo, hi = bootstrap({t: bc[t] - a[t] for t in T}, draws, seed)
        width = half_width(lo, hi)
        means = {"A": round(statistics.fmean(a.values()), 4), "BC": round(statistics.fmean(bc.values()), 4)}
        floor, spread = floor_rule([width], means.values())
        details[gpu] = dict(d, pooled=True, floor=floor, spread=spread, set_means=means, half_widths=[width],
                            bc_floor=None)
        small = len(T) < min_group
        results.append(dict(group=f"floor {gpu}", test=POOLED, gpu_type=gpu, n=len(T), statistic=stat, lo=lo, hi=hi,
                            margin="", outcome="", note=f"half-width {width}"))
        stat, lo, hi = bootstrap({t: paired[t]["difference"] for t in T}, draws, seed)
        results.append(dict(group=f"floor {gpu}", test="floor", gpu_type=gpu, n=len(T), statistic=stat, lo=lo, hi=hi,
                            margin=floor, outcome="" if small else outcome(lo, hi, floor),
                            note=f"fewer than {min_group} targets: a description only" if small else ""))
        results.append(dict(group=f"GPU {gpu}", test="floor", gpu_type=gpu, n=everyone["n"],
                            statistic=everyone["statistic"], lo=everyone["lo"], hi=everyone["hi"], margin=floor,
                            outcome=everyone["outcome"] and outcome(everyone["lo"], everyone["hi"], floor),
                            note=everyone["note"]))
    return details


def pooled_floor_sets(rows, paired, runs, results, targets, draws, seed):
    """Rule 3's floor sets read again under ``--extend-set``: on each GPU type, the rate of sets B and C pooled over
    their seeds minus the joined set A's, over the targets where every set has rates. A description only. The rows of
    ``floor_sets`` give way to it, at the end of each measure's rows."""
    r3 = rule3_runs(rows)
    out = []
    for measure in (INTERFACE, LIGAND, LIGAND_VALID):
        out += [r for r in results if r["measure"] == measure and not r["group"].startswith("floor sets ")]
        rated = sorted(t["target"] for t in targets if t["measure"] == measure and not t.get("reason"))
        for gpu in sorted({paired[t]["gpu_type"] for t in rated}):
            values = {}
            for t in (t for t in rated if paired[t]["gpu_type"] == gpu):
                a = r3.get((t, gpu, "A", OFFICIAL, paired[t]["official_folder"]), {})
                a_rate, _, _ = run_rate(a, paired[t]["official"]["top"], measure)
                rates = []
                for name in "BC":
                    done = [(k, r) for k, r in runs.items() if k[:4] == (t, gpu, name, OFFICIAL) and complete(r)]
                    if len(done) == 1:
                        rate, _, why = run_rate(r3.get(done[0][0], {}), done[0][1]["top"], measure)
                        if not why:
                            rates.append((rate, len(done[0][1]["top"])))
                if len(rates) == 2:
                    values[t] = sum(x * n for x, n in rates) / sum(n for _, n in rates) - a_rate
            if values:
                stat, lo, hi = bootstrap(values, draws, seed)
                out.append(dict(measure=measure, group=f"floor sets {gpu}", test=POOLED, gpu_type=gpu,
                                n=len(values), statistic=stat, lo=lo, hi=hi, margin="", outcome="",
                                note="a description only: rule 3 names no floor"))
    return out


def renamer(pair):
    """The text of an output with the pair's programs named: ``official AF3`` reads the reference's name and
    ``StreamFold`` the port's. Without a pair the text stays."""
    if not pair:
        return lambda text: text
    reference, port = PAIRS[pair]

    def rename(text):
        if not isinstance(text, str):
            return text
        return re.sub(r"\bofficial AF3\b", reference, re.sub(r"\bStreamFold\b", port, text))
    return rename


def write_csv(path, columns, rows, pair=None):
    """One CSV. With ``pair``, each row starts with the pair's two programs and every text names them."""
    if pair:
        rename = renamer(pair)
        columns = PAIR_COLUMNS + columns
        rows = [{**{k: rename(v) for k, v in r.items()}, **dict(zip(PAIR_COLUMNS, PAIRS[pair]))} for r in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def as_roles(rows):
    """The rows with each pair's programs (``PAIRS``, by the row's ``pair``) read as OFFICIAL and STORE, the names on
    which the verdict pairs. A row without a pair stays."""
    roles = {(pair, name): role for pair, names in PAIRS.items() for name, role in zip(names, (OFFICIAL, STORE))}
    return [{**r, "program": roles.get((r.get("pair"), r["program"]), r["program"])} for r in rows]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("rows", type=Path, help="the data file of collect.py")
    parser.add_argument("--targets", type=Path, default=TARGETS)
    parser.add_argument("--draws", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0, help="the seed of every bootstrap")
    parser.add_argument("--margin", type=float, default=0.02, help="decision rule 2's margin of TM-score")
    parser.add_argument("--min-group", type=int, default=5, help="the fewest targets of a group with an outcome")
    parser.add_argument("--fixed-floor", action="append", default=[], metavar="GPU=FLOOR",
                        help="the floor of a GPU type without sets B and C, such as H100=0.0125")
    parser.add_argument("--csv", type=Path, help="one row per group and test")
    parser.add_argument("--targets-csv", type=Path, help="one row per target")
    parser.add_argument("--rule3", type=Path, help="the rule-3 rows of collect.py --rule3-out")
    parser.add_argument("--success-margin", type=float, default=0.10,
                        help="decision rule 3's margin of a success rate, as a fraction")
    parser.add_argument("--rule3-csv", type=Path, help="one row per rule-3 measure, group and test")
    parser.add_argument("--rule3-targets-csv", type=Path, help="one row per target and rule-3 measure")
    parser.add_argument("--pair", choices=sorted(PAIRS), help="the port accuracy test: keep this pair's rows alone and "
                        "name its programs in the output")
    parser.add_argument("--extend-set", choices=sorted(EXTENSION_SEEDS), help="the final look of the gate's amendment "
                        "for ten seeds: join each run of this set to its set-A run, and pool sets B and C for the floor. It needs "
                        "--pair")
    args = parser.parse_args(argv)
    if args.extend_set and not args.pair:   # the pairs share their targets, GPU types and roles
        parser.error("--extend-set needs --pair: the join keys on the target, the GPU type and the program")
    meta = {r["pdb_id"]: r for r in csv.DictReader(open(args.targets, newline=""))}
    rows = as_roles(csv.DictReader(open(args.rows, newline="")))
    if args.pair:   # the pairs share their targets
        rows = [r for r in rows if r.get("pair") == args.pair]
    joined, joins = Problems(), {}
    if args.extend_set:
        joins = join_map(rows, args.extend_set, joined)
        rows = extend(rows, args.extend_set, joins, joined, fill=True)
    rename = renamer(args.pair)

    def print(*parts):   # every line of the report names the pair's programs
        builtins.print(*map(rename, parts))

    fixed = {}
    for text in args.fixed_floor:
        gpu, _, value = text.partition("=")
        fixed[gpu] = float(value)
    paired, results, missing, problems, details = verdict(rows, meta, args.draws, args.seed, args.margin,
                                                          args.min_group, fixed)
    if args.extend_set:
        details = pooled_floors(paired, runs_of(rows, Problems()), results, details, args.draws, args.seed,
                                args.min_group)
        for problem in joined:
            problems.add(problem)

    mix = ", ".join(f"{k} {v}" for k, v in sorted(Counter(meta[t]["category"] for t in paired).items()))
    if len(paired) < len(meta):
        print(f"provisional: {len(paired)} of {len(meta)} targets pair" + (f" ({mix})" if mix else ""))
    else:
        print(f"all {len(meta)} targets pair")
    for r in results:
        text = ("no interval" if r["statistic"] is None else
                f"{r['statistic']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]")
        verdict_text = (f"against ±{r['margin']}: {r['outcome']}" if r["outcome"] else r["note"])
        what = "StreamFold minus official AF3"
        if r["test"].startswith("official"):   # a pair of official AF3's sets, the input of the floor
            what, verdict_text = r["test"].replace("official set", "official AF3, set"), r["note"]
        label = r["group"] + (f", {r['test']}" if r["test"] != "margin" and what.startswith("Stream") else "")
        print(f"{label:46s} n {r['n']:3d}  {what} {text}  {verdict_text}")
    for gpu, d in details.items():
        if d["kind"] == "measured" and d.get("pooled"):
            print(f"floor {gpu}: {d['floor']} over {d['n']} targets, ten seeds each (set means {d['set_means']}, spread "
                  f"{d['spread']}, half-width of sets B and C minus set A {d['half_widths'][0]})")
        elif d["kind"] == "measured":
            print(f"floor {gpu}: {d['floor']} over {d['n']} targets (set means {d['set_means']}, spread {d['spread']}, "
                  f"half-widths A-B, A-C, B-C {d['half_widths']}); set B against set C alone: {d['bc_floor']}")
        elif d["kind"] == "fixed":
            print(f"floor {gpu}: {d['floor']}, the floor of L1 and L2, other targets")
        else:
            print(f"floor {gpu}: none (no sets B and C, and no --fixed-floor)")
        if d["not_paired"]:
            print(f"  sets B and C of targets that pair on another GPU type or not at all stay out: "
                  f"{', '.join(d['not_paired'])}")
        if d["incomplete"]:
            print(f"  targets that pair on the {gpu} but lack a complete set B or set C stay out of its floor: "
                  f"{', '.join(d['incomplete'])}")
    if missing:
        print(f"limit: {len(missing)} targets stay out")
        for t, why in missing.items():
            print(f"  {t}: {why}")
    described = descriptions(rows, paired, args.draws, args.seed, clash=not args.pair)
    print("descriptions, StreamFold minus official AF3, with no outcome:")
    for r in described:
        text = ("no interval" if r["statistic"] is None else
                f"{r['statistic']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]")
        print(f"  {r['group']:58s} n {r['n']:3d}  {text}  {r['note']}")
    if args.rule3:
        rule3_rows = as_roles(csv.DictReader(open(args.rule3, newline="")))
        if args.extend_set:   # the fold rows' joins, as the pairing reads them
            if args.pair:
                rule3_rows = [r for r in rule3_rows if r.get("pair") == args.pair]
            rule3_rows = extend(rule3_rows, args.extend_set, joins, problems)
        runs = runs_of(rows, Problems())
        r3_results, r3_targets = rule3_verdict(rule3_rows, paired, runs, meta, args.draws, args.seed,
                                               args.success_margin, args.min_group)
        if args.extend_set:
            r3_results = pooled_floor_sets(rule3_rows, paired, runs, r3_results, r3_targets, args.draws, args.seed)
        print(f"decision rule 3, against ±{args.success_margin:g} of a success rate:")
        for measure, categories in MEASURE_CATEGORIES.items():
            frozen = sum(meta[t]["category"] in categories for t in meta)
            rated = sum(r["measure"] == measure and not r.get("reason") for r in r3_targets)
            print(f"  {measure}: {rated} of {frozen} targets have rates" + ("" if rated == frozen else ", provisional"))
        for r in r3_results:
            interval = r.get("statistic") is not None and f"{r['statistic']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]"
            if not interval:
                text = "no interval"
            elif r["group"].startswith("floor"):
                text = f"{r['test']} {interval}"
            else:
                text = (f"rates {r['official_rate']:.4f} and {r['streamfold_rate']:.4f}, StreamFold minus official "
                        f"AF3 {interval}")
            verdict_text = f"against ±{r['margin']}: {r['outcome']}" if r["outcome"] else r["note"]
            label = f"{r['measure']}, {r['group']}"
            print(f"  {label:58s} n {r['n']:3d}  {text}  {verdict_text}")
        out = [r for r in r3_targets if r.get("reason")]
        if out:
            print(f"  limit: {len(out)} paired targets stay out of a rule-3 measure")
            for r in out:
                print(f"    {r['target']} {r['measure']}: {r['reason']}")
        if args.rule3_csv:
            write_csv(args.rule3_csv, RULE3_COLUMNS, r3_results, args.pair)
        if args.rule3_targets_csv:
            write_csv(args.rule3_targets_csv, RULE3_TARGET_COLUMNS, r3_targets, args.pair)
    for problem in problems:
        print(f"PROBLEM: {problem}")
    if args.csv:
        write_csv(args.csv, GROUP_COLUMNS, results + described, args.pair)
    if args.targets_csv:
        out = []
        for t in sorted(meta):
            row = dict(target=t, category=meta[t]["category"], stratum=meta[t]["stratum"])
            if t in paired:
                p = paired[t]
                row.update(gpu_type=p["gpu_type"], streamfold_program=p["program"],
                           official_folder=p["official_folder"], streamfold_folder=p["streamfold_folder"],
                           official_seeds=len(p["official"]["top"]), streamfold_seeds=len(p["streamfold"]["top"]),
                           official_mean=f"{p['official_mean']:.4f}", streamfold_mean=f"{p['streamfold_mean']:.4f}",
                           difference=f"{p['difference']:.4f}")
            else:
                row["reason"] = missing[t]
            out.append(row)
        write_csv(args.targets_csv, TARGET_COLUMNS, out, args.pair)
    return 1 if problems else 0


# ---- descriptions ----------------------------------------------------------------------------------------------------

# A hard target has an official mean TM-score below this value.
HARD_BELOW = 0.95
# Official AF3 subtracts 100 from the ranking score of a sample with a clashing chain. The rest of the score lies
# between 0 and 1.5 (benchmarks-models/alphafold3/src/alphafold3/model/confidences.py:57-59,194-206). So a score
# below -50 marks a clash.
CLASH_PENALTY, CLASH_BELOW = 100.0, -50.0
DESCRIBE, DESCRIPTION = "description", "a description only, with no outcome"


def samples_of(rows):
    """``{(target, gpu_type, program, run_folder): {seed: [(top_ranked, TM-score, ranking score)]}}`` of the scored
    set-A samples. A sample without a ranking score gives ``None``."""
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["set"] == "A" and r["status"] == "scored" and r["seed"] and r["run_folder"]:
            rank = float(r["ranking_score"]) if r.get("ranking_score") else None
            out[(r["target"], r["gpu_type"], r["program"], r["run_folder"])][int(r["seed"])].append(
                (r["top_ranked"] == "True", float(r["tm_score"]), rank))
    return out


def descriptions(rows, paired, draws=20000, seed=0, clash=True):
    """Rows of ``GROUP_COLUMNS`` that describe and decide nothing, with the bootstrap of decision rule 2.

    - The hard targets: rule 2's statistic over the paired targets whose official mean is below ``HARD_BELOW``.
    - Every sample: a seed's value is the mean TM-score of all its scored samples, not the top-ranked one's. A run's
      value is the mean over its seeds, and a target's difference is StreamFold's minus official AF3's.
    - The ranking score of the top-ranked sample, as a run's mean over its seeds, and the same score with the clash
      term added back. The note counts the top-ranked samples with a clash in each program.
    Each row's test is ``description``, the hard targets' row is rule 2's statistic and the other groups name their
    value. No group starts with ``GPU `` or ``floor ``, so no figure reads them. ``clash=False`` leaves out the clash
    count and the score without the clash term, for programs whose ranking score has no clash term."""
    found = samples_of(rows)
    runs = {t: [(OFFICIAL, p["official_folder"], p["official"]), (p["program"], p["streamfold_folder"],
                                                                     p["streamfold"])] for t, p in paired.items()}

    def per_run(t, value):
        """``[official, StreamFold]``: the mean over each run's seeds of ``value(seed's samples)``, or ``None``."""
        out = []
        for program, folder, run in runs[t]:
            seeds = found.get((t, paired[t]["gpu_type"], program, folder), {})
            values = [value(seeds.get(s, [])) for s in sorted(run["top"])]
            out.append(None if None in values else statistics.fmean(values))
        return out

    def row(group, values, note):
        if not values:
            return dict(group=group, test=DESCRIBE, gpu_type="", n=0, statistic=None, lo=None, hi=None, margin="",
                        outcome="", note=note or "no target has this value")
        stat, lo, hi = bootstrap(values, draws, seed)
        return dict(group=group, test=DESCRIBE, gpu_type="", n=len(values), statistic=stat, lo=lo, hi=hi, margin="",
                    outcome="", note="; ".join(x for x in (DESCRIPTION, note) if x))

    def difference(value):
        out = {}
        for t in sorted(paired):
            off, sf = per_run(t, value)
            if off is not None and sf is not None:
                out[t] = sf - off
        return out

    def top_rank(samples, unclash=False):
        ranks = [rank for top, _, rank in samples if top]
        if len(ranks) != 1 or ranks[0] is None:
            return None
        return ranks[0] + CLASH_PENALTY if unclash and ranks[0] < CLASH_BELOW else ranks[0]

    hard = {t: paired[t]["difference"] for t in sorted(paired) if paired[t]["official_mean"] < HARD_BELOW}
    every = difference(lambda s: statistics.fmean(tm for _, tm, _ in s) if s else None)
    counts = Counter()
    for t in sorted(paired):
        for program, folder, run in runs[t]:
            seeds = found.get((t, paired[t]["gpu_type"], program, folder), {})
            for s in sorted(run["top"]):
                rank = top_rank(seeds.get(s, []))
                if rank is not None:
                    counts[(program == OFFICIAL, "seeds")] += 1
                    counts[(program == OFFICIAL, "clash")] += rank < CLASH_BELOW
    clashes = (f"top-ranked samples with a clash: official AF3 {counts[(True, 'clash')]} of {counts[(True, 'seeds')]}"
               f", StreamFold {counts[(False, 'clash')]} of {counts[(False, 'seeds')]}")
    sizes = sorted({len(v) for t in paired for program, folder, run in runs[t]
                    for s, v in found.get((t, paired[t]["gpu_type"], program, folder), {}).items() if s in run["top"]})
    out = [row(f"official mean below {HARD_BELOW}", hard, ""),
           row("all targets, TM-score of every sample", every,
               "samples per seed: " + ", ".join(map(str, sizes)) if sizes else ""),
           row("all targets, ranking score", difference(top_rank), clashes if clash else "")]
    if clash:
        out.append(row("all targets, ranking score without the clash term",
                       difference(lambda s: top_rank(s, unclash=True)),
                       f"{CLASH_PENALTY:g} added to a score below {CLASH_BELOW:g}"))
    return out


if __name__ == "__main__":
    sys.exit(main())
