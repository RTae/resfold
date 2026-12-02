#!/usr/bin/env python3
"""Measure sample agreement with each program's control by CA lDDT, without superposition.

Only accepted warm timing rows enter. Native mmCIF and raw-coordinate samples must agree
through their token maps, chain lengths and residue names. Control spread is descriptive;
same-index claims require both lDDT and frame-RMSD tests, not file ranking alone.
Inputs, sample ordering and output columns: benchmarks/accuracy/README.md.
"""

import argparse
import csv
import itertools
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path[1:1] = [str(REPO / "benchmarks"), str(REPO / "benchmarks" / "run")]

from accuracy import score_structures as ss  # noqa: E402

from tools.bioir_reference.adapter import ca_rows  # noqa: E402
from tools.hashing import sha256  # noqa: E402
from tools.tier2_reference import curves  # noqa: E402
from tools.tier2_reference import queues as plan  # noqa: E402
from tools.tier2_reference.collect import arm_kind, part_of  # noqa: E402

OUT = REPO / "benchmarks/figures/data/streamfold"
TIMING = "tier2_timing_h100.csv"
FILE = "tier2_agreement_h100.csv"
BIOIR = "BioIR-Boltz2"
RAW_ARMS = (BIOIR, "BioIR-OF3p2", plan.OF3_CONTROL)   # the arms whose samples the scorer reads from coords_raw.npz
ARM_ORDER = (plan.CONTROL, "LMI4Boltz", BIOIR, plan.OF3_CONTROL, "BioIR-OF3p2")
GRAPH_JOB = f"{plan.EXTRAS_PREFIX}-time-graph"   # the graph job of the OpenFold3 part: a time result only
SAME_SAMPLER = ("LMI4Boltz",)  # the arms whose sampler is the control's, so each sample has a same-index sample
SAMPLES = 5                  # every run of every arm (the gate's Settings of this part)
SAME_XYZ = 1e-3              # Å: the largest difference of a CA coordinate between BioIR's mmCIF and its raw sample
DIGITS = 4                   # decimals of the lDDT, as score_structures.fmt writes it
FRAME_DIGITS = 2             # decimals of the frame RMSD in Å
COLUMNS = [
    "gpu", "job", "job_name", "N", "repeat", "comparison", "arm", "program", "reference_arm", "reference_sample",
    "reference_order", "sample", "sample_order", "ca_lddt", "lddt_pairs", "frame_rmsd", "same_index", "forward",
    "reference_file", "reference_sha256", "model_file", "model_sha256", "sequence_sha256", "reference_input_sha256",
    "input_file_sha256", "checkpoint_sha256", "pci_bus", "gpu_uuid", "node", "driver", "commit"]


class Sample(NamedTuple):
    index: int        # the rank of confidence (native) or the diffusion index (BioIR)
    order: str        # "confidence_rank" or "diffusion_index"
    keys: tuple       # (chain ordinal, residue number) of each token, in chain and residue order
    xyz: np.ndarray   # [tokens, 3], the CA atom of each token
    names: tuple      # the residue name of each token
    file: str         # the structure file, by its path in the run folder
    sha256: str


def check_numbering(keys, where):
    """Refuse chains that do not number their residues 1 to L in order, or that come out of order."""
    chains = defaultdict(list)
    for chain, number in keys:
        chains[chain].append(number)
    if list(chains) != list(range(len(chains))):
        raise SystemExit(f"{where}: the chains come in the order {list(chains)}, not 0 to {len(chains) - 1}")
    for chain, numbers in chains.items():
        if numbers != list(range(1, len(numbers) + 1)):
            raise SystemExit(f"{where}: chain {chain} numbers its CA atoms {numbers[:5]}..., not 1 to {len(numbers)}: "
                             "a residue lacks its CA atom")


# ---- the CA atoms of one structure ---------------------------------------------------------------------------------

def native_ca(path):
    """The keys, CA coordinates and residue names of a predicted mmCIF, one CA atom for each residue.

    The atoms are those of polymer_ca (benchmarks/accuracy/score_structures.py:106-148). It keeps the first CA atom
    of a residue and drops duplicates, so this counts the input rows itself (benchmarks/accuracy/score_structures.py:142-144)."""
    structure = ss.polymer_ca(Path(path))
    if len({model for model, _ in structure}) > 1:
        raise SystemExit(f"{path}: the file holds more than one model")
    columns, rows = ss.atom_site(ss.read_text(Path(path)))
    col = {name: k for k, name in enumerate(columns)}

    def get(row, *names):
        return next((row[col[name]] for name in names if name in col), None)

    count = Counter()
    for row in rows:
        group = get(row, "group_PDB") or "ATOM"
        if get(row, "label_atom_id", "auth_atom_id") != "CA" or get(row, "label_seq_id") in (None, ".", "?"):
            continue
        if group != "ATOM" and not (group == "HETATM" and get(row, "label_comp_id", "auth_comp_id")
                                    in ss.HETATM_POLYMER):
            continue  # a ligand or an ion, for example calcium, whose atom is also named CA
        count[(get(row, "auth_asym_id", "label_asym_id"), get(row, "label_seq_id"))] += 1
    double = sorted(key for key, n in count.items() if n > 1)
    if double:
        raise SystemExit(f"{path}: {len(double)} residues hold more than one CA atom, the first chain {double[0][0]} "
                         f"residue {double[0][1]}")
    keys, xyz, names = [], [], []
    for chain, residues in enumerate(structure.values()):
        for number in ss.ordered(residues):
            if not number.isdigit():
                raise SystemExit(f"{path}: residue number {number!r} is no sequence position")
            keys.append((chain, int(number)))
            names.append(residues[number][0])
            xyz.append(residues[number][1])
    check_numbering(keys, path)
    return tuple(keys), np.array(xyz, dtype=float).reshape(-1, 3), tuple(names)


def raw_ca(path):
    """The keys and the CA coordinates [samples, tokens, 3] of BioIR's coords_raw.npz, one CA atom for each token.

    ca_rows (tools/bioir_reference/adapter.py:110-130) refuses a token with no CA atom or with two among the real atoms.
    A token without any real atom escapes that test, so this also asks for the CA atom of every token."""
    with np.load(path, allow_pickle=False) as raw:
        try:
            rows, chain, number = ca_rows(raw)
        except ValueError as error:
            raise SystemExit(f"{path}: {error}") from None
        token = np.asarray(raw["atom_token"])[rows]
        tokens = int(np.asarray(raw["token_residue"]).shape[0])
        coords = np.asarray(raw["coords"], dtype=float)
    if sorted(token.tolist()) != list(range(tokens)):
        raise SystemExit(f"{path}: the CA atoms cover {len(set(token.tolist()))} tokens, not each of the {tokens} "
                         "tokens once")
    if coords.ndim != 4 or coords.shape[0] != 1 or coords.shape[-1] != 3:
        raise SystemExit(f"{path}: the coordinates have the shape {coords.shape}, not [1, samples, atoms, 3]")
    ordinal = {c: k for k, c in enumerate(sorted(set(chain.tolist())))}
    keys = tuple((ordinal[int(c)], int(n)) for c, n in zip(chain, number, strict=True))
    check_numbering(keys, path)
    return keys, coords[0][:, rows]


def written_sample(path, keys, xyz):
    """The raw sample that a written mmCIF holds, and its residue names.

    BioIR writes its most confident sample (tools/bioir_reference/adapter.py:64-65), and native OpenFold3 one file for
    each sample. The file's CA atoms must equal those of exactly one raw sample through the token map of
    coords_raw.npz, or that map does not hold."""
    cif_keys, cif_xyz, names = native_ca(path)
    if cif_keys != keys:
        raise SystemExit(f"{path}: the written structure holds {len(cif_keys)} residues in other chains or "
                         f"positions than the {len(keys)} tokens of coords_raw.npz")
    match = [s for s in range(len(xyz)) if float(np.abs(xyz[s] - cif_xyz).max()) <= SAME_XYZ]
    if len(match) != 1:
        raise SystemExit(f"{path}: the written structure equals {len(match)} raw samples of coords_raw.npz within "
                         f"{SAME_XYZ} Å, not exactly one: the token map of coords_raw.npz does not hold")
    return match[0], names


# ---- one run ---------------------------------------------------------------------------------------------------------

def local(mirror, probe_dir, cluster_path):
    """The mirror's copy of a file that a run's status names by its path on the cluster."""
    _, found, tail = str(cluster_path).partition(f"/{probe_dir}/")
    if not found or not tail.startswith("output/"):
        raise SystemExit(f"{probe_dir}: the status names {cluster_path}, outside the run's output folder")
    return Path(mirror) / probe_dir / tail


def native_files(mirror, probe_dir, structures, keys, xyz, where):
    """The residue names of native OpenFold3's samples. Its wrapper names one mmCIF for each sample, in sample order
    (tools/openfold3_reference/p2.py:512-517), and each file k must hold raw sample k of coords_raw.npz through its
    token map. So the scorer reads the samples from coords_raw.npz, in diffusion order, as for BioIR."""
    names = None
    for k, cluster_path in enumerate(structures):
        path = local(mirror, probe_dir, cluster_path)
        if not path.name.endswith(f"_sample_{k + 1}_model.cif"):
            raise SystemExit(f"{where}: structure {k} is {path.name}, not the file of sample {k + 1}")
        index, names_k = written_sample(path, keys, xyz)
        if index != k:
            raise SystemExit(f"{where}: {path.name} holds raw sample {index}, not sample {k} of coords_raw.npz")
        if names is not None and names_k != names:
            raise SystemExit(f"{where}: {path.name} names other residues than the file of sample 1")
        names = names_k
    if names is None:
        raise SystemExit(f"{where}: the record names no structure")
    return names


def load_run(mirror, row):
    """The 5 samples of one run, each with one CA atom for each of its N tokens, and BioIR's written sample."""
    mirror, probe_dir = Path(mirror), row["probe_dir"]
    where = f"job {row['job']} {row['arm']} at {row['N']} tokens"
    st = json.loads((mirror / probe_dir / "status.json").read_text())
    if st.get("status") != "fit" or st.get("coords_finite") is not True:
        raise SystemExit(f"{where}: its status is {st.get('status')}, not a fit with finite samples")
    written = None
    if row["arm"] in RAW_ARMS:
        raw = local(mirror, probe_dir, st.get("raw_coordinates", ""))
        keys, xyz = raw_ca(raw)
        if row["arm"] == plan.OF3_CONTROL:
            names = native_files(mirror, probe_dir, st.get("structures") or [], keys, xyz, where)
        else:
            written, names = written_sample(local(mirror, probe_dir, st.get("output_path", "")), keys, xyz)
        digest, name = sha256(raw), str(raw.relative_to(mirror))
        samples = [Sample(s, "diffusion_index", keys, xyz[s], names, name, digest) for s in range(len(xyz))]
    else:
        samples = []
        for k, cluster_path in enumerate(st.get("structures") or []):
            path = local(mirror, probe_dir, cluster_path)
            if not path.name.endswith(f"_model_{k}.cif"):
                raise SystemExit(f"{where}: structure {k} is {path.name}, not the file of rank {k}")
            keys, xyz, names = native_ca(path)
            samples.append(Sample(k, "confidence_rank", keys, xyz, names, str(path.relative_to(mirror)), sha256(path)))
    if len(samples) != SAMPLES:
        raise SystemExit(f"{where}: {len(samples)} samples, not {SAMPLES}")
    n = int(row["N"])
    for s in samples:
        if len(s.keys) != n:
            raise SystemExit(f"{where}: sample {s.index} holds {len(s.keys)} CA atoms, not one for each of {n} tokens")
        if not np.isfinite(s.xyz).all():
            raise SystemExit(f"{where}: sample {s.index} holds a CA atom that is not finite")
    return samples, written


# ---- the score -----------------------------------------------------------------------------------------------------

def as_structure(sample):
    """The sample in the form of polymer_ca: {(model, chain): {number: (name, xyz, name)}}."""
    out = {}
    for (chain, number), xyz, name in zip(sample.keys, sample.xyz, sample.names, strict=True):
        out.setdefault(("1", str(chain)), {})[str(number)] = (name, xyz, name)
    return out


def ca_lddt(model, reference):
    """score_structures.lddt of the model sample against the reference sample, matched by token."""
    if model.keys != reference.keys:
        raise SystemExit(f"{model.file} and {reference.file} hold different tokens: they fold different inputs")
    ref = as_structure(reference)
    result = ss.lddt(as_structure(model), ref, [(key, key) for key in ref], "number")
    if result["mismatches"]:
        raise SystemExit(f"{model.file} and {reference.file} differ in {result['mismatches']} residue names")
    if result["matched"] != len(reference.keys):
        raise SystemExit(f"{model.file}: {result['matched']} of {len(reference.keys)} CA atoms matched")
    return result


def frame_rmsd(model, reference):
    """The CA RMSD of two samples of the same tokens without superposition, in Å."""
    return float(np.sqrt(((model.xyz - reference.xyz) ** 2).sum(axis=1).mean()))


def same_index(lddt, frame, own_lddt, own_frame):
    """The inferred same-index pairs of one job, {(reference, model): "twin" | "forced"}.

    lddt[i][j] and frame[i][j] compare model sample j with reference sample i. own_lddt is the largest CA lDDT and
    own_frame the smallest frame RMSD between two different samples of either arm in the job. A twin has the largest
    lDDT and the smallest frame RMSD of its row and of its column, above own_lddt and below own_frame. The one pair left
    after four twins is forced, as each arm's samples hold each diffusion index once."""
    rows, cols = range(len(lddt)), range(len(lddt[0]))
    pairs = {}
    for i in rows:
        for j in cols:
            best_row = all(lddt[i][k] < lddt[i][j] and frame[i][k] > frame[i][j] for k in cols if k != j)
            best_col = all(lddt[k][j] < lddt[i][j] and frame[k][j] > frame[i][j] for k in rows if k != i)
            if lddt[i][j] > own_lddt and frame[i][j] < own_frame and best_row and best_col:
                pairs[(i, j)] = "twin"
    left = [i for i in rows if all(i != a for a, _ in pairs)]
    right = [j for j in cols if all(j != b for _, b in pairs)]
    if len(left) == len(right) == 1:
        pairs[(left[0], right[0])] = "forced"
    return pairs


def control_of(arm):
    """The control of an arm's model: native OpenFold3 for the OpenFold3 arms, native Boltz-2 for the others."""
    return plan.OF3_CONTROL if arm in plan.OF3_ARMS else plan.CONTROL


class Scorer:
    def __init__(self, mirrors):
        self.mirrors = [Path(m) for m in ([mirrors] if isinstance(mirrors, (str, Path)) else mirrors)]
        self.cache = {}

    def mirror_of(self, row):
        """The one mirror that holds the status file of a row's run."""
        hits = [m for m in self.mirrors if (m / row["probe_dir"] / "status.json").is_file()]
        if len(hits) != 1:
            raise SystemExit(f"job {row['job']} {row['arm']}: {len(hits)} mirrors hold {row['probe_dir']}/status.json, "
                             "not one")
        return hits[0]

    def score(self, model, reference):
        """The rounded CA lDDT, its count of pairs and the rounded frame RMSD of the model against the reference."""
        key = (reference.sha256, reference.index, model.sha256, model.index)
        if key not in self.cache:
            result = ca_lddt(model, reference)
            self.cache[key] = (round(result["lddt"], DIGITS), result["pairs"],
                               round(frame_rmsd(model, reference), FRAME_DIGITS))
        return self.cache[key]

    def row(self, comparison, arm_run, ref_run, model, reference, same=""):
        value, pairs, frame = self.score(model, reference)
        return dict(
            gpu=arm_run["gpu"], job=arm_run["job"], job_name=arm_run["job_name"], N=int(arm_run["N"]),
            repeat=int(arm_run["repeat"]), comparison=comparison, arm=arm_run["arm"], program=arm_run["program"],
            reference_arm=ref_run["arm"], reference_sample=reference.index, reference_order=reference.order,
            sample=model.index, sample_order=model.order, ca_lddt=f"{value:.{DIGITS}f}", lddt_pairs=pairs,
            frame_rmsd=f"{frame:.{FRAME_DIGITS}f}", same_index=same, forward="warm", reference_file=reference.file,
            reference_sha256=reference.sha256, model_file=model.file, model_sha256=model.sha256,
            sequence_sha256=arm_run["sequence_sha256"], reference_input_sha256=ref_run["input_file_sha256"],
            input_file_sha256=arm_run["input_file_sha256"], checkpoint_sha256=arm_run["checkpoint_sha256"],
            pci_bus=arm_run["pci_bus"], gpu_uuid=arm_run["gpu_uuid"], node=arm_run["node"], driver=arm_run["driver"],
            commit=arm_run["commit"])

    def job_rows(self, runs, cold, notes, control_arm=plan.CONTROL):
        """The rows of one job. runs maps each arm to its warm row of the time file, cold to its cold row, and
        control_arm names the control of the job's model."""
        samples, written = {}, {}
        for arm, run in runs.items():
            if run["accepted"] == "yes":
                samples[arm], written[arm] = load_run(self.mirror_of(run), run)
                continue
            c = cold.get(arm) or {}
            why = (f"the cold forward ended {c['status']} ({c.get('failure_class') or 'no class'})"
                   if c.get("status") not in (None, "", "fit") else f"its warm row was rejected: {run['reasons']}")
            notes.append(f"N={run['N']} job {run['job']} {arm}: no structure scored: {why}")
        arms = sorted(samples, key=lambda a: (ARM_ORDER.index(a) if a in ARM_ORDER else len(ARM_ORDER), a))
        control = samples.get(control_arm)
        rows = []
        for arm in arms:
            run = runs[arm]
            if control is not None and arm != control_arm:
                ref_run = runs[control_arm]
                for key in ("sequence_sha256", "checkpoint_sha256", "commit", "gpu_uuid"):
                    if run[key] != ref_run[key]:
                        raise SystemExit(f"job {run['job']}: {arm} and the control differ in {key}")
                pairs = {}
                if arm in SAME_SAMPLER:
                    own = [self.score(m, r) for arm_samples in (control, samples[arm])
                           for r in arm_samples for m in arm_samples if m.index != r.index]
                    scores = [[self.score(m, r) for m in samples[arm]] for r in control]
                    pairs = same_index([[s[0] for s in row] for row in scores], [[s[2] for s in row] for row in scores],
                                       max(s[0] for s in own), min(s[2] for s in own))
                rows += [self.row("to_control", run, ref_run, m, r, pairs.get((i, j), ""))
                         for i, r in enumerate(control) for j, m in enumerate(samples[arm])]
            rows += [self.row("own_spread", run, run, m, r) for r in samples[arm] for m in samples[arm]
                     if m.index != r.index]
            if written.get(arm) is not None:
                notes.append(f"N={run['N']} job {run['job']} {arm}: the written mmCIF holds raw sample "
                             f"{written[arm]}, through the token map")
        return rows


def score_all(mirrors, timing_rows):
    """Every row of the agreement file, and the notes of the runs without a scored structure. Only the Tier 2 programs
    of the jobs that ran the control of their model enter it: native Boltz-2 for the Boltz-2 programs, native
    OpenFold3 for BioIR OpenFold3. StreamFold and official AF3 fold another model (the driver's kinds,
    collect.arm_kind), and a time job of another queue may run no control, such as the time jobs of StreamFold and
    official AF3 at Tier 2's settings. The graph job of the OpenFold3 part gives a time result only (the gate's results
    plan of that part), so it stays out too. So do the jobs of the time curves (prefix curves.PREFIX, by the job's
    prefix as collect.references takes it): they give time results only (curves.py), though each runs its control.
    The time file may hold all of them (collect.py, "Several run folders")."""
    warm, cold = defaultdict(dict), defaultdict(dict)
    graph_jobs, curve_jobs = set(), set()
    for r in timing_rows:
        if part_of(r["job_name"]) == GRAPH_JOB:
            graph_jobs.add(r["job"])
            continue
        if r["job_name"].split("-", 1)[0] == curves.PREFIX:
            curve_jobs.add(r["job"])
            continue
        if arm_kind(r["arm"]) == "rival":
            (warm if r["kind"] == "warm" else cold)[r["job"]][r["arm"]] = r
    controls = {j: {control_of(a) for a in warm[j]} for j in warm}
    controls = {j: c.pop() if len(c) == 1 else None for j, c in controls.items()}
    jobs = [j for j in warm if controls[j] and (controls[j] in warm[j] or controls[j] in cold[j])]
    scorer, rows, notes = Scorer(mirrors), [], []
    if graph_jobs:
        notes.append(f"jobs {', '.join(sorted(graph_jobs, key=int))}: the graph job of the OpenFold3 part, a time "
                     "result only, so they enter no agreement row")
    if curve_jobs:
        notes.append(f"jobs {', '.join(sorted(curve_jobs, key=int))}: the time curves, a time result only, so they "
                     "enter no agreement row")
    left = sorted(set(warm) - set(jobs), key=int)
    if left:
        notes.append(f"jobs {', '.join(left)}: no row of the control, so they enter no agreement row")
    for job in sorted(jobs, key=lambda j: (int(next(iter(warm[j].values()))["N"]),
                                           int(next(iter(warm[j].values()))["repeat"]), int(j))):
        rows += scorer.job_rows(warm[job], cold[job], notes, controls[job])
    order = {"to_control": 0, "own_spread": 1}
    rows.sort(key=lambda r: (r["N"], r["repeat"], int(r["job"]),
                             ARM_ORDER.index(r["arm"]) if r["arm"] in ARM_ORDER else len(ARM_ORDER),
                             order[r["comparison"]], r["reference_sample"], r["sample"]))
    return rows, notes


# ---- the report ----------------------------------------------------------------------------------------------------

def spread(rows):
    """The count, median and range of the CA lDDT of some rows, with the count of distinct pairs of samples."""
    values = [float(r["ca_lddt"]) for r in rows]
    distinct = {(r["reference_sha256"], r["reference_sample"], r["model_sha256"], r["sample"]) for r in rows}
    return (f"{len(values)} rows of {len(distinct)} distinct sample pairs, median {statistics.median(values):.{DIGITS}f},"
            f" range {min(values):.{DIGITS}f} to {max(values):.{DIGITS}f}")


def pair_text(r):
    return f"control {r['reference_sample']}~{r['sample']} lDDT {r['ca_lddt']} frame {r['frame_rmsd']} Å"


def same_text(rows):
    """The same-index pairs of one job and arm in words, then each pair of the samples that no pair decides."""
    known = sorted((r for r in rows if r["same_index"]), key=lambda r: r["reference_sample"])
    text = [f"{pair_text(r)} {r['same_index']}" for r in known]
    taken = {r["reference_sample"] for r in known}, {r["sample"] for r in known}
    rest = [r for r in rows if r["reference_sample"] not in taken[0] and r["sample"] not in taken[1]]
    if rest:
        text.append("not decided, any of: " + ", ".join(pair_text(r) for r in rest))
    return "; ".join(text)


def report(rows):
    """The median and range of each comparison at each length, the control's floor and the same-index pairs."""
    out = []
    by_n = defaultdict(list)
    for r in rows:
        by_n[(r["N"], ARM_ORDER.index(control_of(r["arm"])))].append(r)
    for n, family in sorted(by_n):
        rs = by_n[(n, family)]
        control = ARM_ORDER[family]
        jobs = sorted({r["job"] for r in rs}, key=int)
        out.append(f"N={n}, control {control}: {len(jobs)} jobs ({', '.join(jobs)})")
        files = defaultdict(lambda: defaultdict(set))
        for r in rs:
            files[r["arm"]][r["job"]].add(r["model_sha256"])
        for arm in sorted(files, key=lambda a: ARM_ORDER.index(a) if a in ARM_ORDER else len(ARM_ORDER)):
            sets = {frozenset(v) for v in files[arm].values()}
            same = "the same structure files" if len(sets) == 1 else f"{len(sets)} different sets of structure files"
            out.append(f"  {arm}: {same} in its {len(files[arm])} jobs")
        own = [r for r in rs if r["arm"] == control and r["comparison"] == "own_spread"]
        floor = min(float(r["ca_lddt"]) for r in own) if own else None
        if own:
            out.append(f"  {control} own spread: {spread(own)}; the floor is {floor:.{DIGITS}f}")
        else:
            out.append(f"  {control}: no structure at this length, so no floor and no row to the control")
        for arm in [a for a in ARM_ORDER if a != control] + sorted({r["arm"] for r in rs} - set(ARM_ORDER)):
            to = [r for r in rs if r["arm"] == arm and r["comparison"] == "to_control"]
            if to:
                median = statistics.median(float(r["ca_lddt"]) for r in to)
                out.append(f"  {arm} to the control: {spread(to)}; median "
                           f"{'at or above' if median >= floor else 'below'} the floor")
            if to and arm in SAME_SAMPLER:
                by_job = defaultdict(list)
                for r in to:
                    by_job[r["job"]].append(r)
                for text, group in itertools.groupby(sorted(by_job, key=int), key=lambda j: same_text(by_job[j])):
                    out.append(f"    same-index pairs (jobs {', '.join(group)}): {text}")
            mine = [r for r in rs if r["arm"] == arm and r["comparison"] == "own_spread"]
            if mine:
                out.append(f"  {arm} own spread: {spread(mine)}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mirror", required=True, action="append",
                    help="the local copy of a run folder, such as /mnt/fuse4_data/tae/run/t2h_<sha8>; repeat it for "
                         "each run folder whose runs the time file holds")
    ap.add_argument("--timing", default=str(OUT / TIMING), help="the time file of collect.py (default: %(default)s)")
    ap.add_argument("--out", default=str(OUT), help="the folder of the agreement file (default: %(default)s)")
    a = ap.parse_args(argv)
    for mirror in a.mirror:
        if not Path(mirror).is_dir():
            ap.error(f"no mirror {mirror}")
    with open(a.timing, newline="") as f:
        timing_rows = list(csv.DictReader(f))
    rows, notes = score_all(a.mirror, timing_rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / FILE, "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows into {out / FILE}")
    for line in report(rows):
        print(line)
    for line in dict.fromkeys(notes):
        print(f"NOTE {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
