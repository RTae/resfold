"""Records of the port accuracy test for ``collect.py`` and ``verdict.py``, written by the real job script.

``build`` runs ``benchmarks/accuracy/port_accuracy.sh`` with the stubs of ``tests/accuracy/test_port_accuracy.py`` (no GPU, no
cluster) for two pairs and one target, 8SVA, and keeps each job's output as its Slurm log. The paths are absolute, so
the mirror is ``/``. It then writes the queue, its throttle record and the score files in the columns of
``score_structures.py`` (``fixtures_records.score_files``), as ``score.sh`` would. The scenario:

- boltz2: set A reference in one job; set A port in two jobs under a seed cap of 3; sets B and C of the reference.
  Every seed is scored.
- openfold3: set A reference in one job; the port's first seed fails, and its status file is OpenFold3's shape of a
  non-finite run (``status`` nonfinite, ``coords_finite`` false, the settings and runs nested). Not scored.
- a smoke line of each pair (``PACC_SMOKE=1``), which ran, and an identity line, which gives no row.
"""

import csv
import importlib.util
import json
from pathlib import Path


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pa = load("test_port_accuracy_for_fixtures", Path(__file__).with_name("test_port_accuracy.py"))
fx = load("tier3_fixtures_for_port_accuracy", Path(__file__).with_name("fixtures_records.py"))
CHECKOUT = "/home/tae/checkouts/pacc_1a2b3c4"
SEEDS = {"A": "1 2 3 4 5", "B": "101 102 103 104 105", "C": "201 202 203 204 205", "smoke": "1", "identity": "1",
         "A2": "6 7 8 9 10"}


def qline(lab, set_name, step, root, extra=""):
    pair = lab.pair
    seeds = SEEDS[set_name]
    kind = {"reference": "ref", "port": "port", "identity": "identity"}[step]
    return (f"sbatch -p a100 -A a100 --gres=gpu:a100:1 --cpus-per-task=8 --mem=32G --time=00:30:00 "
            f"--job-name=pacc-{pair}-{set_name}-{kind}-8SVA --open-mode=append --output={root}/logs/%j.out "
            f"--export=\"ALL,ACC_ROOT={root},ACC_SEEDS={seeds},PACC_PAIR={pair},BOLTZ_CP_REPO={CHECKOUT}{extra}\" "
            f"{CHECKOUT}/benchmarks/accuracy/port_accuracy.sh {step} {lab.base}/tsv/8SVA.tsv")


def job(lab, step, job_id, root, set_name, **env):
    """One job: the script's output becomes the Slurm log of ``job_id``, appended as Slurm does."""
    r = lab.run(step, ACC_ROOT=str(root), ACC_SEEDS=SEEDS[set_name], SLURM_JOB_ID=job_id, **env)
    log = root / "logs" / f"{job_id}.out"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as handle:
        handle.write(r.stdout + r.stderr)
    return r


def nonfinite(path):
    """A legacy OpenFold3 non-finite status consumed by the collector."""
    path.write_text(json.dumps({"status": "nonfinite", "failure_class": None, "stage": "done",
                                "first_error_line": None, "allocated_peak_gib": 11.2, "reserved_peak_gib": 12.0,
                                "coords_finite": False, "settings": {"mode": "store", "release": "preview2"},
                                "runs": [{"forward_s": 140.5}]}, indent=2) + "\n")


def build(tmp):
    """``(argv of collect.main, out, rule3 out, labs)``."""
    lines, jobs, n = [], [], 0

    def submit(text, *ids):
        lines.append(text)
        for job_id in ids:
            jobs.append((len(lines), job_id, text))

    labs = {}
    for pair, offset in (("boltz2", 1000), ("openfold3", 2000)):
        lab = labs[pair] = pa.Lab(tmp / pair, pair)
        lab.prepare()
        run = {s: lab.base / "run" / f"{pair}_{s}" for s in "ABC"}
        smoke = lab.base / "smoke" / pair
        n = 500000 + offset
        assert job(lab, "reference", str(n + 1), run["A"], "A").returncode == 0
        submit(qline(lab, "A", "reference", run["A"]), str(n + 1))
        if pair == "boltz2":
            for j in (n + 2, n + 3):
                assert job(lab, "port", str(j), run["A"], "A", PACC_MAX_SEEDS="3").returncode == 0
            submit(qline(lab, "A", "port", run["A"], ",PACC_MAX_SEEDS=3"), str(n + 2), str(n + 3))
            for s, j in (("B", n + 4), ("C", n + 5)):
                assert job(lab, "reference", str(j), run[s], s).returncode == 0
                submit(qline(lab, s, "reference", run[s]), str(j))
        else:
            assert job(lab, "port", str(n + 2), run["A"], "A", STUB_PORT="oom").returncode == 3
            nonfinite(run["A"] / "streamfold" / "8SVA" / "raw" / "8sva_seed-1_output.status.json")
            submit(qline(lab, "A", "port", run["A"]), str(n + 2))
        assert job(lab, "reference", str(n + 9), smoke, "smoke").returncode == 0
        submit(qline(lab, "smoke", "reference", smoke, ",PACC_SMOKE=1"), str(n + 9))
        submit(qline(lab, "identity", "identity", lab.base / "identity" / pair))   # as port_accuracy_queues.py names it
    boltz = labs["boltz2"]
    for s in "ABC":
        root = boltz.base / "run" / f"boltz2_{s}"
        seeds = [int(x) for x in SEEDS[s].split()]
        # the score step labels the reference by its program (port_accuracy.sh, SCORE_REFERENCE_LABEL)
        entries = [("8SVA", "native Boltz-2", job_of(root / "official" / "8SVA"), seeds, 0.0, "align")]
        if s == "A":
            entries.append(("8SVA", "StreamFold", job_of(root / "streamfold" / "8SVA"), seeds, 0.002, "align"))
        fx.score_files(root, entries)
    queue = tmp / "pacc_all.txt"
    queue.write_text("# the port accuracy test, fixture\n" + "\n".join(lines) + "\n")
    (tmp / "pacc_all.txt.submitted").write_text("".join(
        f"2026-10-15T09:0{i % 10}:00+08:00\t{j}\t{line + 1}\t{text}\n" for i, (line, j, text) in enumerate(jobs)))
    targets = tmp / "targets_drawn.csv"
    with open(targets, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["pdb_id", "category", "stratum", "tokens", "bucket", "draw_rank"])
        writer.writeheader()
        writer.writerow(dict(pdb_id="8SVA", category="protein-ligand", stratum="769-1024", tokens=888, bucket="upper",
                             draw_rank=3))
    out = tmp / "port_accuracy_folds.csv"
    return ["--queue", str(queue), "/", "--targets", str(targets), "--out", str(out)], out, targets, labs


def job_of(folder):
    """The ``job`` cell of score_structures.py: every slurm_job= of job.txt, joined by + (score_structures.py:431-442)."""
    jobs = []
    for text in (folder / "job.txt").read_text().splitlines():
        if text.startswith("slurm_job=") and text[10:] not in jobs:
            jobs.append(text[10:])
    return "+".join(jobs)
