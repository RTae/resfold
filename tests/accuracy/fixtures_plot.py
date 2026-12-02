"""Small Tier 3 data files for tests/accuracy/test_plot_accuracy.py: rows in the format of benchmarks/accuracy/collect.py, passed
through benchmarks/accuracy/verdict.py.

The scenarios, with real target IDs and categories from bench_v2_targets.csv:

- ``a100``: 6 protein-ligand targets and 3 protein complexes of the stratum ``500-1500``, with sets A, B and C of
  official AF3 and set A of store mode on the A100. It has a floor, a group of 3 targets (the protein complexes,
  a description only) and groups of 5 or more.
- ``pro6000``: the A100 rows, and on an RTX PRO 6000 5 protein-ligand targets of the stratum ``1500-3000`` in store mode
  and the 3 targets of the stratum ``5377-7168`` in recompute mode, with official AF3's one seed with unified memory
  in its own folder. The PRO 6000 has no sets B and C, so it has no floor. Its rows carry a second commit.
- ``wide_set_a``: the A100 rows, with official AF3's set A spread wider, so the two floors differ.
- ``one_seed_streamfold``: the A100 rows, with one protein-ligand target's StreamFold run planned with one seed.
- ``h100``: the ``pro6000`` rows, with 9MUW's two runs moved to an H100, as decision 44 plans. The H100 then holds one
  target in recompute mode, a description only.
- ``rule3_a100``: the A100 rows, with 2 more protein complexes and 3 protein-nucleic-acid targets of the stratum
  ``500-1500`` folded the same way. Rule 3's interface measure then has 8 targets, and its protein complexes 5.

``rule3_of`` gives the rule-3 rows of ``collect.py --rule3-out`` for the scored top-ranked samples: two ligand
copies of a protein-ligand target, two protein-protein interfaces of a protein complex, and of a protein-nucleic-acid
target one interface and a nucleic-acid pair that does not count. Each counted item succeeds or fails, and passes
PoseBusters' checks or not, by ``noise``.

Each scored seed has 5 samples, one of them top-ranked, as score_structures.py writes them. Official AF3's first seed
of a job takes ``FIRST_SECONDS`` and its later seeds ``LATER_SECONDS``. StreamFold's seed ``s`` takes ``40 + s``.
"""

import csv
import hashlib
import importlib.util

from tests.conftest import REPO


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


collect = load("tier3_collect_plot_fixtures", REPO / "benchmarks/accuracy/collect.py")
verdict = load("tier3_verdict_plot_fixtures", REPO / "benchmarks/accuracy/verdict.py")
META = {r["pdb_id"]: r for r in csv.DictReader(open(verdict.TARGETS, newline=""))}
GPU = {"A100": "NVIDIA A100-PCIE-40GB", "RTX PRO 6000": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
       "H100": "NVIDIA H100 PCIe"}
BUCKET = {"500-1500": 1024, "1500-3000": 2048, "5377-7168": 6144}
FIRST_SECONDS, LATER_SECONDS = 300.0, 100.0
COMMIT_A100, COMMIT_PRO6000 = "aaaaaaa", "bbbbbbb"
SETS = {"A": range(1, 6), "B": range(101, 106), "C": range(201, 206)}


def pick(category, stratum, n):
    return sorted(t for t, m in META.items() if (category is None or m["category"] == category)
                  and m["stratum"] == stratum)[:n]


A100_TARGETS = pick("protein-ligand", "500-1500", 6) + pick("protein-complex", "500-1500", 3)
PRO6000_STORE = pick("protein-ligand", "1500-3000", 5)
PRO6000_RECOMPUTE = pick(None, "5377-7168", 3)


def noise(*key):
    return int(hashlib.sha256("-".join(map(str, key)).encode()).hexdigest()[:8], 16) % 1000 / 20000


def rows(target, program, seeds, tms, gpu, set_name, folder, job, commit, af3_memory=""):
    """The rows of one run: 5 samples per scored seed, the first sample top-ranked, with the seed's time."""
    out = []
    first = min(seeds)
    for seed, value in zip(seeds, tms):
        base = {c: "" for c in collect.COLUMNS}
        seconds = ((FIRST_SECONDS if seed == first else LATER_SECONDS) if program == verdict.OFFICIAL
                   else 40.0 + seed)
        base.update(target=target, category=META[target]["category"], stratum=META[target]["stratum"],
                    gpu_type=gpu, gpu=GPU[gpu], set=set_name, run_folder=folder, program=program, seed=seed,
                    status="scored", bucket=BUCKET[META[target]["stratum"]], fold_seconds=f"{seconds:.2f}",
                    job=job, commit=commit, af3_memory=af3_memory if program == verdict.OFFICIAL else "",
                    mode={verdict.STORE: "store", verdict.RECOMPUTE: "recompute"}.get(program, ""))
        for sample in range(5):
            out.append(dict(base, sample=sample, top_ranked=str(sample == 0),
                            tm_score=f"{value - 0.05 * sample:.4f}"))
    return out


def official_tms(target, seeds):
    return [0.75 + noise(target, s) * 4 for s in seeds]


def a100_rows(targets=A100_TARGETS, job=500000):
    out = []
    for t in targets:
        for set_name, seeds in SETS.items():
            job += 1
            out += rows(t, verdict.OFFICIAL, list(seeds), official_tms(t, seeds), "A100", set_name,
                        f"accuracy_t3_{set_name.lower()}", str(job), COMMIT_A100, "card")
        job += 1
        sf = [x + noise(t, s, "sf") - 0.025 for s, x in zip(SETS["A"], official_tms(t, SETS["A"]))]
        out += rows(t, verdict.STORE, list(SETS["A"]), sf, "A100", "A", "accuracy_t3_a", str(job), COMMIT_A100)
    return out


def pro6000_rows():
    out, job = a100_rows(), 20000
    for t in PRO6000_STORE + PRO6000_RECOMPUTE:
        one = t in PRO6000_RECOMPUTE
        seeds = [1] if one else list(SETS["A"])
        job += 1
        out += rows(t, verdict.OFFICIAL, seeds, official_tms(t, seeds), "RTX PRO 6000", "A",
                    "accuracy_t3_f3_unified" if one else "accuracy_t3_f3", str(job), COMMIT_PRO6000,
                    "unified-docker" if one else "card")
        job += 1
        sf = [x + noise(t, s, "sf") - 0.025 for s, x in zip(SETS["A"], official_tms(t, SETS["A"]))]
        out += rows(t, verdict.RECOMPUTE if one else verdict.STORE, list(SETS["A"]), sf, "RTX PRO 6000", "A",
                    "accuracy_t3_f3", str(job), COMMIT_PRO6000)
    return out


RULE3_A100_EXTRA = pick("protein-complex", "500-1500", 5)[3:] + pick("protein-nucleic-acid", "500-1500", 3)
RULE3_ITEMS = {"protein-ligand": (("ligand", "B", True), ("ligand", "B-2", True)),
               "protein-complex": (("protein-protein", "A:B", True), ("protein-protein", "A:C", True)),
               "protein-nucleic-acid": (("protein-nucleic-acid", "A:R", True), ("nucleic-acid pair", "R:S", False))}


def rule3_a100_rows():
    """The A100 rows and 5 more targets with interfaces, each with sets A, B and C of official AF3 and set A of store
    mode."""
    return a100_rows() + a100_rows(RULE3_A100_EXTRA, job=510000)


def rule3_of(rows_, pb=True):
    """The rule-3 rows of each scored top-ranked fold row, in the format of collect.py --rule3-out. With
    ``pb=False`` no ligand copy has a PoseBusters result, as score_interfaces_ligands.py --no-posebusters writes."""
    out = []
    for r in rows_:
        if r["status"] != "scored" or r["top_ranked"] != "True":
            continue
        for kind, item, counted in RULE3_ITEMS[META[r["target"]]["category"]]:
            key = (r["target"], r["program"], r["set"], r["seed"], item)
            row = {c: r.get(c, "") for c in collect.RULE3_COLUMNS}
            row.update(kind=kind, item=item, model_item=item, counted=str(counted),
                       success=str(counted and noise(*key) < 0.03), rule3_status="scored")
            if kind == "ligand":
                row["pb_valid"] = str(noise(*key, "pb") < 0.04) if pb else ""
            out.append(row)
    return out


def write_rows(path, rows_):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=collect.COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows_)


def run_verdict(folder, folds, draws=2000, rule3=None):
    """Write ``tier3_verdict.csv`` and ``tier3_targets.csv`` beside ``folds`` through verdict.main, and with
    ``rule3``, the rule-3 rows of the collector, ``tier3_rule3_verdict.csv`` and ``tier3_rule3_targets.csv``. Returns
    its exit code."""
    extra = [] if rule3 is None else ["--rule3", str(rule3), "--rule3-csv", str(folder / "tier3_rule3_verdict.csv"),
                                      "--rule3-targets-csv", str(folder / "tier3_rule3_targets.csv")]
    return verdict.main([str(folds), "--draws", str(draws), "--csv", str(folder / "tier3_verdict.csv"),
                         "--targets-csv", str(folder / "tier3_targets.csv"), *extra])


def write_through_verdict(folder, rows_, rule3=None):
    """The three data files of plot_accuracy.py in ``folder``, from collector rows, and with ``rule3`` rows the two
    rule-3 files. Returns the folder."""
    folder.mkdir(parents=True, exist_ok=True)
    folds = folder / "tier3_folds.csv"
    write_rows(folds, rows_)
    path = None
    if rule3 is not None:
        path = folder / "tier3_rule3_rows.csv"
        with open(path, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=collect.RULE3_COLUMNS)
            writer.writeheader()
            writer.writerows(rule3)
    rc = run_verdict(folder, folds, rule3=path)
    assert rc == 0, rc
    return folder
