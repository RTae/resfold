"""A small mirror of Tier 3's records, for tests/accuracy/test_collect.py and tests/accuracy/test_verdict.py.

The formats copy the real records of the earlier accuracy runs on fuse (accuracy_onegpu_long_20260930 and
accuracy_floor_b_long_20260930): the blocks of job.txt (benchmarks/accuracy/accuracy_gate.sh:232-246,333,361,441), the
Slurm log's header, prep lines and end (benchmarks/accuracy/accuracy_gate.sh:101-102,429, benchmarks/fuse/prep_target.py:376-381), the
seed lines of run_alphafold.log, StreamFold's _output.json and _output.status.json (benchmarks/run/fold_target.py:290-325)
and the columns of score_structures.py. No real record holds a failure, so the failures follow the harness: the
SIGTERM trap (accuracy_gate.sh:163-171), write_status (:248-256), classify_official (:266-286) and the seed failure
lines (:407-408). The values are A100 values: node octave and the weights under /home/tae.

Targets and what happens to them, set A on the A100 unless named:

- 7Z1Q: both programs fold and score its 5 seeds, and official AF3 folds set B too;
- 7ED2: official AF3 folds and scores. StreamFold folds seeds 1 and 2, then reaches its time limit at seed 3, before
  write_mmcif.py;
- 8TN8: official AF3 folds and the scorer scores it, then its featurisation differs at seed 2. StreamFold runs out of
  memory at seed 1;
- 7WY1: official AF3 folds and the scorer scores it, then the job reaches its time limit in its featurisation check;
- 7LCU: sbatch refuses the official line, and the throttle has not reached the StreamFold line;
- 7OZC: the official job runs, and scancel stops the StreamFold job;
- 7UJ5: the kernel kills the official job for host memory;
- 9Q1E, on the H100: official AF3 folds seed 1 in its own folder, and StreamFold folds 5 seeds in recompute mode;
- 8XR4, on the H100: official AF3 runs out of memory, and StreamFold reaches its time limit at seed 2;
- 22QV and 21RS, on the H100: StreamFold gives non-finite positions at seed 1 of 22QV, and auto mode refuses 21RS.

fuse keeps no accounting, so the Slurm log alone gives the end of each H100 job.

With ``rule3=True``, the run folders also hold the files of score_interfaces_ligands.py (decision rule 3): the 4 copies
of 7Z1Q's ligand in both programs, official AF3's 7ED2 and 8TN8, and the interfaces of 9Q1E in both programs. 8TN8's
rows stay out, as its features differ after the fold. StreamFold succeeds on one more copy of 7Z1Q at seed 1. Every
rule-3 row names ``TOOLS``. Two scoring logs name the files: ``scoring_ja.txt`` in the form of the A100's run_full.sh,
whose header names no count of modified files, and ``scoring_fuse.txt`` in the form of score.sh.
"""

import csv
import hashlib
import json
from pathlib import Path

A100_ROOT = "/home/tae/sf_data/accuracy_t3"
A100_ROOT_B = "/home/tae/sf_data/accuracy_t3_floor_b"
H100_ROOT = "/mnt/fuse4_data/tae/run/accuracy_t3_h100"
H100_UNIFIED = "/mnt/fuse4_data/tae/run/accuracy_t3_h100_unified"
CHECKOUT = "/home/tae/checkouts/t3_1a2b3c4"
COMMIT = "1a2b3c4"
A100 = ("octave", "NVIDIA A100-PCIE-40GB", "/home/tae/alphafold3-weights/af3.bin.zst")
H100 = ("fuse1", "NVIDIA H100 PCIe", "/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst")
NAMES = {"7Z1Q": "7z1q", "7ED2": "7ed2", "8TN8": "8tn8", "7WY1": "7wy1", "7LCU": "7lcu", "7OZC": "7ozc",
         "7UJ5": "7uj5", "9Q1E": "9q1e", "8XR4": "8xr4", "22QV": "22qv", "21RS": "21rs"}
A100_TARGETS = ("7Z1Q", "7ED2", "8TN8", "7WY1", "7LCU", "7OZC", "7UJ5")
H100_TARGETS = ("9Q1E", "8XR4", "22QV", "21RS")
TOKENS = {"7Z1Q": (500, 512), "7ED2": (516, 768), "8TN8": (524, 768), "9Q1E": (5618, 6043)}
TABLE = ("target", "program", "seed", "ranking_score", "tm_score", "lddt", "floor", "streamfold_minus_official",
         "job", "sample", "tm_score_by_prediction", "rmsd", "aligned_residues", "reference_residues",
         "predicted_residues", "lddt_residues", "lddt_pairs", "resname_mismatches", "reference_mse", "top_ranked",
         "residue_match", "chain_map", "lddt_chain_map", "chain_pairs_added", "usalign_options", "model_cif",
         "reference_cif")   # score_structures.TABLE_4B + EXTRA; tests/accuracy/test_collect.py checks it
RULE3_TABLE = ("target", "program", "seed", "sample", "top_ranked", "ranking_score", "kind", "item", "model_item",
               "reference_item", "counted", "dockq", "fnat", "irmsd", "lrmsd", "native_contacts", "ligand_rmsd",
               "pocket_atoms", "ligand_atoms", "reference_pocket_chain", "model_pocket_chain", "pb_valid",
               "pb_failed", "pb_rmsd", "success", "status", "mapping_method", "mapping_evaluations", "dockq_total",
               "swap_total", "swap_crossings", "note", "job", "tools", "model_cif",
               "reference_cif")   # score_interfaces_ligands.COLUMNS; tests/accuracy/test_collect.py checks it
TOOLS = "DockQ 2.1.3; RDKit 2026.9.1; PoseBusters 0.6.5; Biopython 1.88; CCD 7a56bed853e5"
SCORER_JA = "1193bfb5fccf41554d31b607103be9cef87b0353"
SCORER_FUSE = "5e" * 20
LIGAND_COPIES = ("B", "B-2", "C", "C-2")
INTERFACES = (("protein-protein", "A:B", True), ("protein-protein", "A:C", True), ("protein-protein", "B:C", True))


def sha(target, seed, fuse=True):
    return hashlib.sha256(f"{target}-{seed}-{'fuse' if fuse else 'octave'}".encode()).hexdigest()


def tm(target, program, seed, sample, shift=0.0):
    """A TM-score that depends on the target, the seed and the sample, the same in both programs plus ``shift``."""
    h = int(hashlib.sha256(f"{target}-{seed}-{sample}".encode()).hexdigest()[:8], 16)
    return round(0.80 + (h % 1000) / 10000 + shift, 4)


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def local(mirror, path):
    return Path(mirror) / str(path).lstrip("/")


def line(set_name, program, target, root, seeds, gpu="a100", time="00:25:00", sf_dir=None, sf_flags=None,
         af3_memory=None):
    env = (f"ALL,SF_REQUIRE_PCI_BUS=,ACC_ROOT={root},ACC_SEEDS={seeds},AF3_MODEL_DIR=/home/tae/alphafold3-weights,"
           f"BOLTZ_CP_REPO={CHECKOUT}")
    if sf_dir:
        env += f",ACC_SF_DIR={sf_dir}"
    if sf_flags:
        env += f",ACC_SF_FLAGS={sf_flags}"
    if af3_memory:
        env += f",ACC_AF3_MEMORY={af3_memory}"
    step = "official" if program == "off" else "streamfold"
    head = ("sbatch -p a100 -A a100 --nodelist=octave --gres=gpu:a100:1" if gpu == "a100"
            else "sbatch --partition=Star --nodelist=fuse1 --gres=gpu:H100:1")
    return (f"{head} --cpus-per-task=8 --mem=48G --time={time} --job-name=t3{set_name}-{program}-{target} "
            f"--open-mode=append --output={root}/logs/%j.out --export=\"{env}\" "
            f"{CHECKOUT}/benchmarks/accuracy/accuracy_gate.sh {step} {root}/tsv/{target}.tsv")


def job_block(job, where, sf_dir="streamfold", flags="none", finished=True, status=(), af3_memory=None):
    node, gpu, weights = where
    text = (f"slurm_job={job}\ncommit={COMMIT}\ncode=clean\naf3_revision=c0f97eda2f1f\n"
            f"weights={weights} bytes=1020545840 mtime=2026-09-23T19:29:01+08:00\nnode={node}\n"
            f"streamfold_flags={flags} program_dir={sf_dir}\ngpu={gpu}\nstarted=2026-10-09T13:05:00+08:00\n")
    if af3_memory:   # step_official's line after the block (accuracy_gate.sh:333)
        text += f"af3_memory={af3_memory}\n"
    text += "".join(s + "\n" for s in status)
    return text + ("finished=2026-10-09T13:20:00+08:00\n" if finished else "")


def slurm_log(step, job, root, node, seeds, body, done=True):
    text = (f"== step {step}  git {COMMIT} (0 modified tracked files)  af3 c0f97eda2f1f  root {root}\n"
            f"== node {node}  job {job}  seeds {seeds}\n0, NVIDIA A100-PCIE-40GB, 40960 MiB\n")
    return text + "".join(s + "\n" for s in body) + (f"== step {step} done\n" if done else "")


def prep_lines(target, root, seeds, fuse=True, written=False, differs=None):
    name, out = NAMES[target], []
    tokens, bucket = TOKENS.get(target, (600, 768))
    out.append(f"== featurise {target}")
    for s in seeds:
        stem = f"{root}/features/{target}/{name}_seed-{s}"
        if differs == s:
            out.append(f"{stem}_batch.pkl.zst differs from this featurisation in 2 arrays: msa, deletion_matrix. "
                       "The featuriser is not deterministic on this input, so StreamFold may not see official AF3's "
                       "features (stop rule 6). The file is kept as it is.")
            break
        if not written:
            out += [f"exists, same features: {stem}_batch.pkl.zst", f"exists, same features: {stem}_example.pkl.zst"]
        out.append(json.dumps({"seed": s, "tokens": tokens, "bucket": bucket, "msa_rows_padded": 16384,
                               "atoms": 4021, "features_sha256": sha(target, s, fuse),
                               "written": [f"{stem}_batch.pkl.zst", f"{stem}_example.pkl.zst"] if written else []}))
    return out


def alphafold_log(seeds):
    out = [f"Featurising data with seed {s} took {20 + s}.10 seconds." for s in seeds]
    for s in seeds:
        out.append(f"Running model inference with seed {s} took {200 + (60 if s == seeds[0] else 0)}.50 seconds.")
        out.append(f"Extracting 5 inference samples with seed {s} took 3.70 seconds.")
    return "\n".join(out) + "\n"


def sf_seed(raw, target, seed, job, where, mode="store", status="fit", failure=None, line=None, fuse=True):
    """The files of one StreamFold seed. A non-finite seed (status error, ``non-finite atom positions``) also writes
    its output, as benchmarks/run/fold_target.py:290-325 does. A refusal has the fields of gate_status.refuse."""
    name = NAMES[target]
    tokens, bucket = TOKENS.get(target, (600, 768))
    stem = raw / f"{name}_seed-{seed}"
    fit = status == "fit"
    finished = fit or line == "non-finite atom positions"   # the forward ended
    st = {"status": status, "failure_class": failure, "stage": "mode" if status == "refused" else "forward",
          "first_error_line": line,
          "allocated_peak_gib": 2.7915 if finished else (31.2 if status == "oom" else None),
          "reserved_peak_gib": 3.1250 if finished else (36.8 if status == "oom" else None),
          "coords_finite": fit if finished else None, "seconds": 41.25 if finished else None,
          "allocator": "expandable_segments", "mode": mode, "mode_requested": mode}
    write(Path(f"{stem}_output.status.json"), json.dumps(st, indent=2) + "\n")
    write(Path(f"{stem}.log"), "forward\n")
    if finished:
        rec = {"commit": COMMIT, "gpu": where[1], "torch": "2.8.0+cu128", "slurm_job": job, "seed": seed,
               "features_sha256": sha(target, seed, fuse), "name": name, "tokens": tokens, "bucket": bucket,
               "mode": mode, "seconds": 41.25 + seed, "peak_allocated_gib": 2.7915, "peak_reserved_gib": 3.125,
               "positions_finite": fit, "allocator": "expandable_segments"}
        write(Path(f"{stem}_output.json"), json.dumps(rec, indent=2) + "\n")
        write(Path(f"{stem}_output.npz"), "")


def score_files(root_dir, entries):
    """accuracy.csv and accuracy_all_samples.csv of one run folder. ``entries`` holds (target, program, jobs, seeds,
    shift, residue_match)."""
    top_rows, all_rows = [], []
    for target, program, jobs, seeds, shift, match in entries:
        for s in seeds:
            samples = [dict(sample=i, tm=tm(target, program, s, i, shift)) for i in range(5)]
            best = (s * 7) % 5   # the top-ranked sample of the seed
            for smp in samples:
                row = {k: "" for k in TABLE}
                row.update(target=target, program=program, seed=s, ranking_score=f"{0.7 + smp['sample'] / 100:.4f}",
                           tm_score=f"{smp['tm']:.4f}", lddt=f"{smp['tm'] - 0.01:.4f}", job=jobs,
                           sample=smp["sample"], top_ranked=str(smp["sample"] == best), residue_match=match,
                           usalign_options="-mm 1 -ter 0", chain_map="A>A")
                all_rows.append(row)
                if smp["sample"] == best:
                    top_rows.append(dict(row, top_ranked="True"))
        mean = {k: "" for k in TABLE}
        mean.update(target=target, program=program, seed="mean", job=jobs, tm_score="0.8")
        top_rows.append(mean)
    for name, rows in (("accuracy.csv", top_rows), ("accuracy_all_samples.csv", all_rows)):
        root_dir.mkdir(parents=True, exist_ok=True)
        with open(root_dir / name, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(TABLE))
            writer.writeheader()
            writer.writerows(rows)


def rule3_files(root_dir, entries):
    """interfaces_ligands.csv and interfaces_ligands_all_samples.csv of one run folder. ``entries`` holds (target,
    program, jobs, seeds, items, extra) with items ``LIGAND_COPIES`` or ``INTERFACES``. In the top-ranked sample,
    copies B and B-2 succeed, C and C-2 fail, ``extra`` names (seed, item) pairs that succeed too, and every
    interface succeeds. Every item of another sample fails, so a rate that takes in other samples changes."""
    top_rows, all_rows = [], []
    for target, program, jobs, seeds, items, extra in entries:
        for s in seeds:
            best = (s * 7) % 5   # the top-ranked sample of score_files
            for sample in range(5):
                for item in items:
                    row = {k: "" for k in RULE3_TABLE}
                    if isinstance(item, tuple):
                        kind, name, counted = item
                        top = sample == best
                        row.update(kind=kind, item=name, model_item=name, counted=str(counted),
                                   dockq="0.8000" if top else "0.1000", success=str(top),
                                   mapping_method="exhaustive of 6")
                    else:
                        ok = sample == best and (item in ("B", "B-2") or (s, item) in extra)
                        row.update(kind="ligand", item=item, model_item=item, counted="True",
                                   ligand_rmsd="1.0000" if ok else "4.0000", success=str(ok),
                                   pb_valid=str(item != "B-2"))
                    row.update(target=target, program=program, seed=s, sample=sample,
                               top_ranked=str(sample == best), ranking_score=f"{0.7 + sample / 100:.4f}",
                               status="scored", job=jobs, tools=TOOLS)
                    all_rows.append(row)
                    if sample == best:
                        top_rows.append(row)
    for name, rows in (("interfaces_ligands.csv", top_rows), ("interfaces_ligands_all_samples.csv", all_rows)):
        root_dir.mkdir(parents=True, exist_ok=True)
        with open(root_dir / name, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(RULE3_TABLE))
            writer.writeheader()
            writer.writerows(rows)


def relog(tmp, modified=0):
    """Write the scoring logs from the rule-3 files on disk, one entry per file with its row count:
    ``scoring_ja.txt`` as run_full.sh wrote it, and ``scoring_fuse.txt`` as score.sh writes it, with ``modified``
    in its header and a TM-score line, which is no rule-3 entry."""
    logs = (("scoring_ja.txt", tmp / "mirror_ja", (A100_ROOT, A100_ROOT_B),
             [f"commit {SCORER_JA} start 2026-10-10T13:06:24+08:00"]),
            ("scoring_fuse.txt", tmp / "mirror_fuse", (H100_UNIFIED, H100_ROOT),
             [f"commit {SCORER_FUSE} {modified} modified tracked files start 2026-10-12T09:00:00+08:00",
              "# workers 4", f"h100 tm exit 0 secs 12 wrote 5 rows to {H100_ROOT}/accuracy.csv"]))
    for name, mirror, roots, lines in logs:
        for i, root in enumerate(roots):
            for file in ("interfaces_ligands.csv", "interfaces_ligands_all_samples.csv"):
                path = local(mirror, root) / file
                if path.exists():
                    rows = sum(1 for _ in csv.DictReader(open(path, newline="")))
                    lines.append(f"r{i} exit 0 secs 30 wrote {rows} rows to {root}/{file}")
        lines.append("done 2026-10-12T09:10:00+08:00")
        (tmp / name).write_text("\n".join(lines) + "\n")


def rule3_argv(tmp, out):
    """The collector's rule-3 options for a mirror of ``build(rule3=True)``: the output and both scoring logs."""
    return ["--rule3-out", str(out), "--rule3-log", str(tmp / "scoring_ja.txt"), "--rule3-log",
            str(tmp / "scoring_fuse.txt")]


def official_run(mirror, root, target, job, seeds, where, end="done", status="fit", finished=True, differs=None,
                 block_status=(), written=False, body_extra=(), prep_seeds=None, af3_memory=None):
    d = local(mirror, f"{root}/official/{target}")
    write(d / "job.txt", job_block(job, where, finished=finished, status=block_status, af3_memory=af3_memory))
    if status:
        st = {"status": status, "failure_class": None, "stage": "run_alphafold", "first_error_line": None}
        if status != "fit":
            st.update(failure_class=status_class_of(status), first_error_line="RESOURCE_EXHAUSTED: Out of memory")
        write(d / "status.json", json.dumps(st, indent=2) + "\n")
    if status == "fit":
        write(d / "run_alphafold.log", alphafold_log(seeds))
        write(d / NAMES[target] / f"{NAMES[target]}_ranking_scores.csv", "seed,sample,ranking_score\n")
    body = [f"exists, same content: {root}/inputs/{target}.json", f"== official AF3 {target}"]
    if status == "fit":
        body += alphafold_log(seeds).splitlines()
        body += prep_lines(target, root, seeds if prep_seeds is None else prep_seeds, written=written,
                           differs=differs)
    body += list(body_extra)
    seeds_text = " ".join(map(str, seeds))
    write(local(mirror, f"{root}/logs/{job}.out"), slurm_log("official", job, root, where[0], seeds_text, body,
                                                             done=end == "done"))


def status_class_of(status):
    return "framework_oom" if status == "oom" else "other"


def streamfold_run(mirror, root, target, job, seeds, where, fit_seeds, sf_dir="streamfold", mode="store",
                   failed_seed=None, failure=None, end="done", block_status=(), body_extra=(), finished=True):
    d = local(mirror, f"{root}/{sf_dir}/{target}")
    write(d / "job.txt", job_block(job, where, sf_dir=sf_dir, flags=f"--mode {mode}", finished=finished,
                                   status=block_status))
    for s in fit_seeds:
        sf_seed(d / "raw", target, s, job, where, mode=mode)
    if failed_seed is not None:
        status, cls, line = failure
        sf_seed(d / "raw", target, failed_seed, job, where, mode=mode, status=status, failure=cls, line=line)
    body = prep_lines(target, root, seeds)
    for s in fit_seeds:
        body += [f"== StreamFold {target} seed {s}", "forward 41.3 s  peak allocated 2.7915 GiB"]
    if failed_seed is not None:
        body.append(f"== StreamFold {target} seed {failed_seed}")
    body += list(body_extra)
    if end == "done":
        body.append(f"== write mmCIF {target}")
        write(d / NAMES[target] / f"{NAMES[target]}_ranking_scores.csv", "seed,sample,ranking_score\n")
    write(local(mirror, f"{root}/logs/{job}.out"), slurm_log("streamfold", job, root, where[0],
                                                             " ".join(map(str, seeds)), body, done=end == "done"))


def build(tmp, sha_mismatch=False, residue_match="align", rule3=False):
    """The mirrors, queues, records and summaries. Returns the collector's arguments."""
    ja, fuse = tmp / "mirror_ja", tmp / "mirror_fuse"
    five, five_b = [1, 2, 3, 4, 5], [101, 102, 103, 104, 105]
    seeds, seeds_b = "1 2 3 4 5", "101 102 103 104 105"
    for root in (A100_ROOT, A100_ROOT_B):
        for t in A100_TARGETS:
            write(local(ja, f"{root}/tsv/{t}.tsv"), f"{t} /home/tae/sf_data/inputs/{t}.json "
                                                    f"/home/tae/sf_data/structures/{t}.cif\n")
    for root in (H100_ROOT, H100_UNIFIED):
        for t in H100_TARGETS:
            write(local(fuse, f"{root}/tsv/{t}.tsv"), f"{t} /x/{NAMES[t]}.json /x/{NAMES[t]}.cif\n")

    # the A100 queue
    lines = [line("A", "off", "7Z1Q", A100_ROOT, seeds), line("A", "sf", "7Z1Q", A100_ROOT, seeds),
             line("A", "off", "7ED2", A100_ROOT, seeds), line("A", "sf", "7ED2", A100_ROOT, seeds),
             line("A", "off", "8TN8", A100_ROOT, seeds), line("A", "sf", "8TN8", A100_ROOT, seeds),
             line("A", "off", "7LCU", A100_ROOT, seeds), line("A", "off", "7OZC", A100_ROOT, seeds),
             line("A", "sf", "7OZC", A100_ROOT, seeds), line("A", "off", "7UJ5", A100_ROOT, seeds),
             line("B", "off", "7Z1Q", A100_ROOT_B, seeds_b), line("A", "off", "7WY1", A100_ROOT, seeds),
             line("A", "sf", "7LCU", A100_ROOT, seeds)]
    queue = tmp / "a100_t3.txt"
    queue.write_text("# part 1: smoke\n" + "\n".join(lines) + "\n")
    # each job by its line of the queue: line 1 is the comment, line 8 is refused, line 14 is not reached
    jobs = {2: "400001", 3: "400002", 4: "400003", 5: "400004", 6: "400005", 7: "400006", 9: "400009",
            10: "400010", 11: "400011", 12: "400012", 13: "400013"}
    (tmp / "a100_t3.txt.submitted").write_text("".join(
        f"2026-10-09T13:0{i % 10}:00+08:00\t{j}\t{n}\t{lines[n - 2]}\n" for i, (n, j) in enumerate(jobs.items())))
    (tmp / "a100_t3.txt.failed").write_text(f"2026-10-09T13:04:00+08:00\t8\t{lines[6]}\n")
    (tmp / "a100_t3.txt.log").write_text("2026-10-09T13:00:00+08:00 submitted 400001 (line 2): sbatch ...\n")
    sacct = {"400001": "COMPLETED|0:0", "400002": "COMPLETED|0:0", "400003": "COMPLETED|0:0",
             "400004": "TIMEOUT|0:0", "400005": "FAILED|1:0", "400006": "FAILED|3:0", "400009": "RUNNING|0:0",
             "400010": "CANCELLED by 1001|0:15", "400011": "OUT_OF_MEMORY|0:125", "400012": "COMPLETED|0:0",
             "400013": "TIMEOUT|0:0"}
    (tmp / "sacct_a100.psv").write_text("".join(
        f"{j}|t3|{s.split('|')[0]}|{s.split('|')[1]}|00:10:00|00:25:00|octave|2026-10-09T13:05:00|"
        f"2026-10-09T13:15:00|48G|a100|2026-10-09T13:00:00|0\n" for j, s in sacct.items()))
    official_run(ja, A100_ROOT, "7Z1Q", "400001", five, A100)
    streamfold_run(ja, A100_ROOT, "7Z1Q", "400002", five, A100, five)
    official_run(ja, A100_ROOT, "7ED2", "400003", five, A100)
    streamfold_run(ja, A100_ROOT, "7ED2", "400004", five, A100, [1, 2], failed_seed=3, end="time_limit",
                   failure=("error", "time_limit", "SIGTERM: the Slurm time limit, or scancel"), finished=False,
                   block_status=['status=time_limit during="StreamFold 7ED2 seed 3" at=2026-10-09T13:30:00+08:00'],
                   body_extra=["slurmstepd: error: *** JOB 400004 ON octave CANCELLED AT 2026-10-09T13:30:00 DUE TO "
                               "TIME LIMIT ***",
                               "FAIL: SIGTERM during StreamFold 7ED2 seed 3: the Slurm time limit, or scancel"])
    official_run(ja, A100_ROOT, "8TN8", "400005", five, A100, end="failed", differs=2)
    oom = "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB."
    streamfold_run(ja, A100_ROOT, "8TN8", "400006", five, A100, [], failed_seed=1, end="failed", finished=False,
                   failure=("oom", "framework_oom", oom),
                   block_status=["status=failed seed=1 exit=3 status_file=/x/8tn8_seed-1_output.status.json"],
                   body_extra=["FAIL: StreamFold 8TN8 seed 1 exited 3 (3 memory, 4 non-finite coordinates, 5 --mode "
                               "auto refused, other a crash)"])
    official_run(ja, A100_ROOT, "7OZC", "400009", five, A100, end="unfinished", status=None, finished=False)
    streamfold_run(ja, A100_ROOT, "7OZC", "400010", five, A100, [1], failed_seed=2, end="cancelled",
                   failure=("error", "time_limit", "SIGTERM: the Slurm time limit, or scancel"), finished=False,
                   block_status=['status=time_limit during="StreamFold 7OZC seed 2" at=2026-10-09T13:40:00+08:00'],
                   body_extra=["slurmstepd: error: *** JOB 400010 ON octave CANCELLED AT 2026-10-09T13:40:00 ***",
                               "FAIL: SIGTERM during StreamFold 7OZC seed 2: the Slurm time limit, or scancel"])
    official_run(ja, A100_ROOT, "7UJ5", "400011", five, A100, end="host_oom", status=None, finished=False,
                 body_extra=["slurmstepd: error: Detected 1 oom_kill event in StepId=400011.batch. Some of the step "
                             "tasks have been OOM Killed."])
    official_run(ja, A100_ROOT_B, "7Z1Q", "400012", five_b, A100, written=True)
    # the fold ends and writes finished=, then the SIGTERM trap finds no program run (accuracy_gate.sh:163-171)
    official_run(ja, A100_ROOT, "7WY1", "400013", five, A100, end="time_limit", prep_seeds=[1, 2],
                 body_extra=["slurmstepd: error: *** JOB 400013 ON octave CANCELLED AT 2026-10-09T14:00:00 DUE TO "
                             "TIME LIMIT ***",
                             "FAIL: SIGTERM during no program run: the Slurm time limit, or scancel"])
    score_files(local(ja, A100_ROOT), [
        ("7Z1Q", "official AF3", "400001", five, 0.0, "align"),
        ("7Z1Q", "StreamFold", "400002", five, 0.002, residue_match),
        ("7ED2", "official AF3", "400003", five, 0.0, "align"),
        ("8TN8", "official AF3", "400005", five, 0.0, "align"),   # its ranking file exists, so the scorer scores it
        ("7WY1", "official AF3", "400013", five, 0.0, "align")])
    score_files(local(ja, A100_ROOT_B), [("7Z1Q", "official AF3", "400012", five_b, 0.001, "align")])
    if rule3:
        rule3_files(local(ja, A100_ROOT), [
            ("7Z1Q", "official AF3", "400001", five, LIGAND_COPIES, ()),
            ("7Z1Q", "StreamFold", "400002", five, LIGAND_COPIES, ((1, "C"),)),
            ("7ED2", "official AF3", "400003", five, LIGAND_COPIES[:1], ()),
            ("8TN8", "official AF3", "400005", five, INTERFACES[:1], ())])
        rule3_files(local(ja, A100_ROOT_B), [("7Z1Q", "official AF3", "400012", five_b, LIGAND_COPIES, ())])

    # the H100 queue on fuse: no sacct
    hlines = [line("A", "off", "9Q1E", H100_UNIFIED, "1", gpu="h100", time="08:00:00",
                   af3_memory="unified-docker"),
              line("A", "sf", "9Q1E", H100_ROOT, seeds, gpu="h100", time="06:00:00", sf_dir="streamfold-recompute",
                   sf_flags="--mode recompute"),
              line("A", "off", "8XR4", H100_ROOT, seeds, gpu="h100", time="04:00:00", af3_memory="card"),
              line("A", "sf", "8XR4", H100_ROOT, seeds, gpu="h100", time="04:00:00"),
              line("A", "sf", "22QV", H100_ROOT, seeds, gpu="h100", time="04:00:00"),
              line("A", "sf", "21RS", H100_ROOT, seeds, gpu="h100", time="04:00:00", sf_flags="--mode auto")]
    hqueue = tmp / "h100_t3.txt"
    hqueue.write_text("\n".join(hlines) + "\n")
    (tmp / "h100_t3.txt.submitted").write_text("".join(
        f"2026-10-12T01:00:0{i}+08:00\t{17001 + i}\t{i + 1}\t{text}\n" for i, text in enumerate(hlines)))
    (tmp / "h100_t3.txt.log").write_text(f"2026-10-12T01:00:09+08:00 queue done: {len(hlines)} lines handled\n")
    official_run(fuse, H100_UNIFIED, "9Q1E", "17001", [1], H100, af3_memory="unified-docker")
    streamfold_run(fuse, H100_ROOT, "9Q1E", "17002", five, H100, five, sf_dir="streamfold-recompute",
                   mode="recompute")
    xla_oom = "RESOURCE_EXHAUSTED: Out of memory while trying to allocate 21474836480 bytes."
    classified = f"status=oom failure_class=framework_oom exit=3 first_error_line={xla_oom}"   # classify_official
    official_run(fuse, H100_ROOT, "8XR4", "17003", five, H100, end="failed", status="oom", finished=False,
                 block_status=[classified], body_extra=[xla_oom, classified], af3_memory="card")
    streamfold_run(fuse, H100_ROOT, "8XR4", "17004", five, H100, [1], failed_seed=2, end="time_limit",
                   failure=("error", "time_limit", "SIGTERM: the Slurm time limit, or scancel"), finished=False,
                   block_status=['status=time_limit during="StreamFold 8XR4 seed 2" at=2026-10-12T05:00:00+08:00'],
                   body_extra=["slurmstepd: error: *** JOB 17004 ON fuse1 CANCELLED AT 2026-10-12T05:00:00 DUE TO "
                               "TIME LIMIT ***",
                               "FAIL: SIGTERM during StreamFold 8XR4 seed 2: the Slurm time limit, or scancel"])
    streamfold_run(fuse, H100_ROOT, "22QV", "17005", five, H100, [], failed_seed=1, end="failed", finished=False,
                   failure=("error", "other", "non-finite atom positions"),
                   block_status=["status=failed seed=1 exit=4 status_file=/x/22qv_seed-1_output.status.json"],
                   body_extra=["FAIL: StreamFold 22QV seed 1 exited 4 (3 memory, 4 non-finite coordinates, 5 --mode "
                               "auto refused, other a crash)"])
    refusal = "no memory table serves 3000 tokens on this card: pass --mode store or --mode recompute"
    streamfold_run(fuse, H100_ROOT, "21RS", "17006", five, H100, [], failed_seed=1, end="failed", finished=False,
                   mode="auto", failure=("refused", "refused", refusal),
                   block_status=["status=failed seed=1 exit=5 status_file=/x/21rs_seed-1_output.status.json"],
                   body_extra=[f"REFUSED: {refusal}", "FAIL: StreamFold 21RS seed 1 exited 5 (3 memory, 4 non-finite "
                               "coordinates, 5 --mode auto refused, other a crash)"])
    score_files(local(fuse, H100_UNIFIED), [("9Q1E", "official AF3", "17001", [1], 0.0, "align")])
    score_files(local(fuse, H100_ROOT), [("9Q1E", "StreamFold recompute", "17002", five, -0.001, "align")])
    if rule3:
        rule3_files(local(fuse, H100_UNIFIED), [("9Q1E", "official AF3", "17001", [1], INTERFACES, ())])
        rule3_files(local(fuse, H100_ROOT), [("9Q1E", "StreamFold recompute", "17002", five, INTERFACES, ())])
        relog(tmp)

    # the featurisation summaries: fuse3's prep and the EPYC check on ja
    head = "id\tseed\ttokens\tbucket\tfeatures_sha256\tseconds\tstatus\tnode\tjob\tcommit\tthreads\tfirst_error_line\n"
    prep, check = [head], [head]
    for t in A100_TARGETS + H100_TARGETS:
        tokens, bucket = TOKENS.get(t, (600, 768))
        for s in five:
            digest = sha(t, s)
            if sha_mismatch and (t, s) == ("7ED2", 1):
                digest = sha(t, s, fuse=False)
            prep.append(f"{t}\t{s}\t{tokens}\t{bucket}\t{digest}\t30\twritten\tfuse3\t9001\t{COMMIT}\t8\t-\n")
            if t in H100_TARGETS:
                continue
            if t == "8TN8":
                st = "differ" if s == 1 else "not_compared"
                check.append(f"{t}\t{s}\t-\t-\t-\t40\t{st}\tja3\t500001\t{COMMIT}\t8\tdiffers\n")
            else:
                check.append(f"{t}\t{s}\t{tokens}\t{bucket}\t{sha(t, s)}\t40\tsame\tja3\t500001\t{COMMIT}\t8\t-\n")
    prep_path = local(fuse, "/mnt/fuse4_data/tae/run/accuracy_t3/logs/prep_parallel/prep/summary_targets_fuse.tsv")
    check_path = local(ja, f"{A100_ROOT}/logs/prep_parallel/check/summary_targets_a100.tsv")
    write(prep_path, "".join(prep))
    write(check_path, "".join(check))
    out = tmp / "tier3_folds.csv"
    argv = ["--queue", str(queue), str(ja), "--queue", str(hqueue), str(fuse), "--sacct", str(tmp / "sacct_a100.psv"),
            "--sacct", "-", "--prep-summary", str(prep_path), "--prep-summary", str(check_path), "--out", str(out)]
    return argv, out
