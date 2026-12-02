"""Write and check AF3 kit smoke, paired timing and ceiling queues.

The queue folder must equal the run root. A checked smoke precedes time runs;
search priors must be explicit. Nothing is submitted here. See README.md.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
import tempfile
from itertools import combinations
from pathlib import Path

RUN_ROOT = "/mnt/fuse4_data/tae/run"
INPUTS = "/mnt/fuse4_data/tae/inputs/synthetic/ladder-20261002"   # tier1_queues.py:121, the batches of S and C-docker
KIT_PATHS = {"KIT_SRC": "/mnt/fuse4_data/tae/src/ubm", "KIT_ENVS": "/mnt/fuse4_data/tae/venvs/kit_af3_torch",
             "KIT_PARAMS": "/mnt/fuse4_data/tae/weights/ubm/af3_torch", "KIT_JAX_SRC": "/mnt/fuse4_data/tae/src/ubm_jax",
             "KIT_JAX_ENVS": "/mnt/fuse4_data/tae/envs/kit_af3_jax", "KIT_CONFIG": "h100"}
LANE = {1: "27:00.0", 2: "38:00.0"}   # the gen-5 H100 of record and the gen-2 H100 of fuse1
HEAD = ["sbatch", "-p", "Star", "--nodelist=fuse1", "--gres=gpu:H100:1", "--cpus-per-task=16"]
KIT_JOB, TIME_JOB = "benchmarks/fuse/kit_job.sh", "benchmarks/fuse/kit_time_job.sh"
PROGRAMS = ("S", "jax_off", "torch_exact", "jax_fast", "C-docker", "torch_off", "jax_exact", "torch_fast")
# The order of each repeat: the base order, its reverse and its rotation by four. Each program runs at three places,
# no program runs first twice, and each pair runs in both orders (the gate's Job plan, "Order").
ORDERS = {1: PROGRAMS, 2: PROGRAMS[::-1], 3: PROGRAMS[4:] + PROGRAMS[:4]}
LENGTHS, REPEATS = (1024, 2048), (1, 2, 3)
# --time and --mem of each job (the gate's Job plan)
LIMITS = {"kb-smoke": ("01:30:00", "192G"), 1024: ("01:30:00", "192G"), 2048: ("02:30:00", "192G"),
          "kb-search-jax-s5": ("08:00:00", "320G"), "kb-search-jax-s1": ("03:00:00", "320G"),
          "kb-search-torch": ("04:00:00", "192G")}
SMOKE_CALLS = [f"{kit}_{mode} {mode} 1 {n} {k} 3 200 0 kit={kit} samples=5 cache=fresh"
               for kit in ("jax", "torch") for mode, n, k in (("off", 512, 2), ("exact", 512, 2), ("fast", 512, 2),
                                                              ("big", 1536, 1))]
SMOKE_CALLS.insert(2, "jax_off_ident off 1 512 2 3 200 0 kit=jax samples=5 cache_from=jax_exact")
# The settings that kit_time_job.sh gives its children: a line must not set them
OWNED = ("KIT_NODE_FREE", "KIT_EXTRA_META", "KIT_RUN_ROOT", "TIMING_ALLOW_SHARED", "TIMING_FIRST_REPEAT",
         "TIMING_ALTERNATE", "TIMING_RUNS", "TIMING_SAMPLES", "TIMING_RECYCLES", "TIMING_STEPS")
LAUNCH_MARKS = (".pos", ".submitted", ".lock", ".pid")   # throttle_submit.sh and queue_to_chain.sh records
PLACEHOLDER = "# placeholder kb-search-torch"   # a throttle that has read queue.txt keeps it: check refuses it
QUEUES = ("queue_k0.txt", "queue.txt")   # K0, then K1 and K2 after the lead reads the smoke


def commit_of(checkout):
    """The commit that ends the checkout's name, <name>_<commit>, or None."""
    m = re.fullmatch(r"[A-Za-z0-9.-]+(?:_[A-Za-z0-9.-]+)*_([0-9a-f]{7,40})", Path(checkout).name)
    return m.group(1) if m else None


def time_name(length, repeat):
    return f"kb-time-n{length}-r{repeat}"


def sbatch(checkout, run, name, script, args, env, limit):
    if any("," in str(v) for v in env.values()):
        raise ValueError(f"{name}: an --export value holds a comma")
    time, mem = limit
    return shlex.join([*HEAD, f"--mem={mem}", f"--time={time}", "--open-mode=append", "-J", name,
                       "-o", f"{run}/logs/slurm-%j.out",
                       "--export=ALL," + ",".join(f"{k}={v}" for k, v in env.items()), f"{checkout}/{script}",
                       *map(str, args)])


def plan(checkout, date, inputs=INPUTS, run=None, torch_fit=None, torch_fail=None, no_torch_prior=False):
    """{file name: text} of the two queues and the calls file."""
    commit = commit_of(checkout)
    if not commit or not checkout.startswith("/"):
        raise ValueError("--checkout must be an absolute worktree path <name>_<commit>")
    if not re.fullmatch(r"\d{8}", date):
        raise ValueError("--date must be YYYYMMDD")
    run = run or f"{RUN_ROOT}/kitbench_{date}"
    calls = f"{run}/kb-smoke.calls"
    head = ("# AF3 kit smoke, paired timing and ceiling queue, written "
            "by benchmarks/fuse/kitbench_queues.py write. Check it with kitbench_queues.py check --dry-run before the "
            "throttle reads it.")
    smoke = [head, "# K0, the smoke. The lead reads its statuses (stop rule 2) before a throttle reads queue.txt.",
             "@drain", sbatch(checkout, run, "kb-smoke", KIT_JOB, ["calls", calls],
                              {**KIT_PATHS, "BOLTZ_CP_REPO": checkout, "KIT_RUN_ROOT": f"{run}/smoke",
                               "KIT_NODE_FREE": "log", "SF_REQUIRE_PCI_BUS": LANE[1]}, LIMITS["kb-smoke"])]
    lines = [head, "# K1, the paired time jobs at 1024 and then 2048 tokens"]
    for length in LENGTHS:
        for repeat in REPEATS:
            env = {**KIT_PATHS, "BOLTZ_CP_REPO": checkout, "CEILING_COMMIT": commit,
                   "TIMING_ROOT": f"{run}/time/n{length}/r{repeat}", "TIMING_CLUSTER": "fuse", "TIMING_INPUTS": inputs,
                   "SF_REQUIRE_PCI_BUS": LANE[1]}
            lines += ["@drain", sbatch(checkout, run, time_name(length, repeat), TIME_JOB,
                                       [length, repeat, *ORDERS[repeat]], env, LIMITS[length])]
    search = {**KIT_PATHS, "BOLTZ_CP_REPO": checkout, "KIT_RUN_ROOT": f"{run}/search", "KIT_NODE_FREE": "0"}
    lines += ["# K2, the length searches: the JAX kit on lane 1, the PyTorch kit on lane 2", "@drain",
              sbatch(checkout, run, "kb-search-jax-s5", KIT_JOB, ["search", "jax_s5"],
                     {**search, "KIT_MONITOR_DIR": f"{run}/monitor/kb-search-jax-s5", "SF_REQUIRE_PCI_BUS": LANE[1]},
                     LIMITS["kb-search-jax-s5"])]
    if torch_fit or no_torch_prior:
        prior = {"KIT_PRIOR_FIT": torch_fit} if torch_fit else {}
        prior.update({"KIT_PRIOR_FAIL": torch_fail} if torch_fail else {})
        lines.append(sbatch(checkout, run, "kb-search-torch", KIT_JOB, ["search", "torch"],
                            {**search, **prior, "KIT_MONITOR_DIR": f"{run}/monitor/kb-search-torch",
                             "SF_REQUIRE_PCI_BUS": LANE[2]}, LIMITS["kb-search-torch"]))
    else:
        lines.append(f"{PLACEHOLDER}: write the queue again with --torch-fit N [--torch-fail M], the "
                     "result of mgpu-s1-kit-h100, or --no-torch-prior")
    lines += ["@await kb-search-jax-s5",
              sbatch(checkout, run, "kb-search-jax-s1", KIT_JOB, ["search", "jax_s1"],
                     {**search, "KIT_MONITOR_DIR": f"{run}/monitor/kb-search-jax-s1", "SF_REQUIRE_PCI_BUS": LANE[1]},
                     LIMITS["kb-search-jax-s1"]), "@drain"]
    return {"queue_k0.txt": "".join(f"{x}\n" for x in smoke), "queue.txt": "".join(f"{x}\n" for x in lines),
            "kb-smoke.calls": "".join(f"{x}\n" for x in SMOKE_CALLS)}


def parse(line):
    """(options, exports, script, arguments) of an sbatch line."""
    words = shlex.split(line)
    opts, k = {}, 1
    while k < len(words) and words[k].startswith("-"):
        if words[k] in ("-p", "-J", "-o"):
            opts[words[k]] = words[k + 1]
            k += 2
        else:
            key, _, value = words[k].partition("=")
            opts[key] = value
            k += 1
    exports = dict(x.split("=", 1) for x in opts.get("--export", "").split(",")[1:])
    return opts, exports, words[k], words[k + 1:]


def order_problems(orders=ORDERS):
    """Why an order table breaks the gate's rule, as a list."""
    out, firsts = [], [order[0] for order in orders.values()]
    for prog in PROGRAMS:
        places = [order.index(prog) for order in orders.values()]
        if len(set(places)) != len(places):
            out.append(f"{prog} runs twice at one place: {places}")
    if len(set(firsts)) != len(firsts):
        out.append(f"a program runs first twice: {firsts}")
    for a, b in combinations(PROGRAMS, 2):
        seen = {order.index(a) < order.index(b) for order in orders.values()}
        if seen != {True, False}:
            out.append(f"{a} and {b} run in one order only")
    if any(sorted(order) != sorted(PROGRAMS) for order in orders.values()):
        out.append("a repeat does not run each program once")
    return out


def line_problems(text):
    """Why the queue's lines break the gate's rules, as a list."""
    out = []
    for x in text.splitlines():
        if not x.startswith("sbatch "):
            continue
        opts, env, script, args = parse(x)
        name = opts.get("-J")
        if opts.get("--gres") != "gpu:H100:1" or opts.get("--nodelist") != "fuse1":
            out.append(f"{name}: one typed H100 on fuse1")
        if any(script.endswith(s) for s in (KIT_JOB, TIME_JOB)) and \
                script not in (f"{env.get('BOLTZ_CP_REPO')}/{s}" for s in (KIT_JOB, TIME_JOB)):
            out.append(f"{name}: exports no BOLTZ_CP_REPO of its script's checkout, which the job script needs, as "
                       "Slurm runs a copy of it from its spool folder")
        if script.endswith(TIME_JOB):
            owned = [k for k in OWNED if k in env]
            if owned:
                out.append(f"{name}: sets {', '.join(owned)}, which kit_time_job.sh sets for its children")
            if env.get("SF_MONITOR_DIR") != env.get("KIT_MONITOR_DIR"):
                out.append(f"{name}: SF_MONITOR_DIR and KIT_MONITOR_DIR must agree, or both be absent")
            if env.get("SF_REQUIRE_PCI_BUS") != LANE[1]:
                out.append(f"{name}: a time job runs on the card of record {LANE[1]}")
        elif name == "kb-smoke" and (env.get("KIT_NODE_FREE") != "log" or env.get("SF_REQUIRE_PCI_BUS") != LANE[1]):
            out.append(f"{name}: the smoke refuses a shared node (KIT_NODE_FREE=log) on {LANE[1]}")
        elif name and name.startswith("kb-search") and env.get("KIT_NODE_FREE") != "0":
            out.append(f"{name}: a search measures memory only (KIT_NODE_FREE=0)")
    return out


def dry_run(text, repo):
    """Run each line through its script's dry run in repo, with the line's exports and arguments.
    Returns (lines, problems)."""
    out, problems = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for x in text.splitlines():
            if not x.startswith("sbatch "):
                continue
            opts, env, script, args = parse(x)
            name = opts["-J"]
            rel = script[script.index("benchmarks/"):]
            run_env = {**{k: v for k, v in os.environ.items() if not k.startswith(("KIT_", "TIMING_", "SF_", "SLURM"))},
                       **env, "SF_DATA": tmp, "SF_REPO": str(repo), "BOLTZ_CP_REPO": str(repo), "KIT_DRY_RUN": "1",
                       "TIMING_DRY_RUN": "1"}
            r = subprocess.run(["bash", str(Path(repo) / rel), *args], capture_output=True, text=True, env=run_env)
            got = r.stdout.splitlines()
            preds = [g for g in got if g.startswith("== dry pred ")]
            refs = [g for g in got if g.startswith("run ")]
            want_preds, flags = {"kb-smoke": 9, "kb-search-torch": 1}.get(name, 6 if "time" in name else 1), []
            if r.returncode:
                problems.append(f"{name}: the dry run exited {r.returncode}: {(r.stdout + r.stderr).strip()[-300:]}")
            if len(preds) != want_preds:
                problems.append(f"{name}: {len(preds)} kit calls in the dry run, not {want_preds}")
            if "time" in name and len(refs) != 2:
                problems.append(f"{name}: {len(refs)} runs of store mode and official AF3, not 2")
            for p in preds:
                if "--num_recycles 3" not in p or ("af3_torch/run.sh" in p and "--diffusion_steps 200" not in p):
                    flags.append(p)
                if name.startswith("kb-") and "search-jax-s1" not in name and "search-torch" not in name \
                        and "--num_diffusion_samples 5" not in p:
                    flags.append(p)
                if "af3_jax/run.sh" in p and not re.search(r"--buckets (\d+)\b", p):
                    flags.append(p)
            for ref in refs:
                if "--samples 5 --recycles 3 --steps 200" not in ref:
                    flags.append(ref)
            problems += [f"{name}: a command without the gate's settings: {f[:300]}" for f in flags]
            out.append(f"{name}: dry run exit {r.returncode}, {len(preds)} kit calls, {len(refs)} reference runs")
            out += [f"   {g[:400]}" for g in preds + refs]
    return out, problems


def readme(run, files):
    jobs = [parse(x) for q in QUEUES for x in files[q].splitlines() if x.startswith("sbatch ")]
    tests = [shlex.join([*HEAD, f"--mem={o['--mem']}", f"--time={o['--time']}", "-J", o["-J"], "--test-only",
                         "--wrap=true"]) for o, *_ in jobs]
    jax = [x for x in files["queue.txt"].splitlines() if x.startswith("sbatch ") and " -J kb-search-jax-s" in x]
    return "\n".join([
        "AF3 kit smoke, paired timing and ceiling queue.",
        "",
        "1. Check it in an approved CPU job, from the checkout of the lines:",
        f"   python3 -I benchmarks/fuse/kitbench_queues.py check {run} --checkout <checkout> --date <date> "
        "[the options of write] --dry-run --repo <checkout>",
        "   Before the research gate gives the torch search's prior, queue.txt holds its placeholder, and this check",
        "   refuses it. Then add --allow-placeholder: the check reads queue_k0.txt alone, which is enough for K0.",
        "2. Ask Slurm whether it can place each job, submitting nothing:",
        *[f"   {t}" for t in tests],
        "3. Start K0 by one of the two routes of decision 220. An @drain sees only the jobs that a throttle has",
        "   submitted, so it can pass in a gap of another queue.",
        "   Route 1, when these builds are on main and the JAX kit is installed before 137's throttle starts: start",
        "   the throttle of K0 first. Start 137's throttle only after kb-smoke is in Slurm's queue",
        "   (squeue -u $USER -n kb-smoke lists it), so 137's @drain waits for K0's job.",
        "   Route 2, otherwise: start the throttle of K0 only after 137's throttle has handled its last line, that is",
        "   when the first number in its QUEUE.pos equals the lines of its queue file. That throttle runs with",
        "   THROTTLE_FOLLOW=1 and never exits, so do not wait for its process to end. When 136 runs first (decision",
        "   225: these builds missed 137's end), wait for 136's throttle in the same way. Then K0's @drain waits for",
        "   the last job of those queues.",
        "   The throttle, the route of the gate's stop rule 11, keeps at most 10 of our jobs on fuse, with the other",
        "   throttles of fuse:",
        f"   nohup benchmarks/cluster/throttle_submit.sh {run}/queue_k0.txt 10 >> {run}/queue_k0.log 2>&1 &",
        "   queue_to_chain.sh is no route here: it drops @drain and runs K2's two lanes one after another.",
        f"4. When kb-smoke ends, the lead reads its statuses in {run}/smoke against stop rule 2. Each call exits 0",
        "   and ends on a DONE line of status ok. Its ACTIVE line names the mode's whole lever set. Each item has a",
        "   time line, 5 finite samples of N tokens and the converted file's digest. The lead reports a JAX PARTIAL",
        "   line before K1. A failed mode holds back its lines: stop here and report it, as queue.txt runs every mode.",
        "   No throttle has read queue.txt yet, so the K1 and K2 limits may still be derived again and written.",
        "5. Check the whole queue again, without --allow-placeholder, as a check of queue.txt refuses its placeholder:",
        f"   python3 -I benchmarks/fuse/kitbench_queues.py check {run} --checkout <checkout> --date <date> "
        "[the options of write] --dry-run --repo <checkout>",
        "   When it names the placeholder, write the queue again with --torch-fit N or --no-torch-prior, and check",
        "   again. Then start the throttle of K1 and K2:",
        f"   THROTTLE_FOLLOW=1 nohup benchmarks/cluster/throttle_submit.sh {run}/queue.txt 10 >> {run}/queue.log 2>&1 &",
        "6. A search that hits its time limit resumes from its history: append the same line to queue.txt again.",
        "   When kb-search-jax-s5 hits it, the @await skips kb-search-jax-s1 (queue.txt.failed). Append these four",
        "   lines, so that jax_s1 starts from the ended 5-sample search:",
        *[f"   {x}" for x in (jax[0], "@await kb-search-jax-s5", jax[1], "@drain")],
        f"7. Collect with benchmarks/fuse/kit_collect.py --bench {run} --slurm-logs {run}/logs.",
        "",
    ])


def launched(path):
    """Whether a throttle or a chain has read the queue file."""
    return any(Path(f"{path}{m}").exists() for m in LAUNCH_MARKS) or any(path.parent.glob(f"{path.name}.chain_*.tsv"))


def options(a):
    if a.torch_fail and not a.torch_fit:
        raise ValueError("--torch-fail needs --torch-fit")
    if a.no_torch_prior and a.torch_fit:
        raise ValueError("--no-torch-prior takes no --torch-fit")
    run = a.run_root or f"{RUN_ROOT}/kitbench_{a.date}"
    if Path(a.queues).resolve() != Path(run).resolve():
        raise ValueError(f"the queue folder {a.queues} is not the run folder {run}: the jobs read kb-smoke.calls and "
                         "write their logs in the run folder, and README.txt names it as QUEUES. Pass --run-root "
                         "QUEUES, or name the run folder as QUEUES")
    return run, plan(a.checkout, a.date, a.inputs_dir, run, a.torch_fit, a.torch_fail, a.no_torch_prior)


def write(a):
    run, files = options(a)
    out = Path(a.queues)
    if any((out / n).exists() and launched(out / n) and (out / n).read_text() != t for n, t in files.items()):
        print(f"FAIL: a queue in {out} went to a throttle or a chain and would change; nothing written",
              file=sys.stderr)
        return 1
    if not a.no_mkdir:
        Path(run, "logs").mkdir(parents=True, exist_ok=True)   # Slurm opens the log before the job starts
    out.mkdir(parents=True, exist_ok=True)
    for n, t in {**files, "README.txt": readme(run, files)}.items():
        (out / n).write_text(t)
    print(f"{out}: " + ", ".join(f"{sum(x.startswith('sbatch') for x in files[q].splitlines())} jobs in {q}"
                                  for q in QUEUES) + ", kb-smoke.calls and README.txt")
    return 0


def check(a):
    run, files = options(a)
    queues = ("queue_k0.txt",) if a.allow_placeholder else QUEUES   # --allow-placeholder: K0 alone
    if a.allow_placeholder:
        files.pop("queue.txt")
        print("queue.txt: not checked, as --allow-placeholder checks K0's queue alone")
    out, problems = Path(a.queues), order_problems() + [p for q in queues for p in line_problems(files[q])]
    for n, t in files.items():
        got = (out / n).read_text() if (out / n).exists() else None
        if got != t:
            problems.append(f"{n} differs from what write writes for these options" if got else f"no {n} in {out}")
    if "queue.txt" in queues and (out / "queue.txt").exists() and PLACEHOLDER in (out / "queue.txt").read_text():
        problems.append("queue.txt holds the placeholder of kb-search-torch: write it again with --torch-fit N or "
                        "--no-torch-prior (--allow-placeholder checks queue_k0.txt alone)")
    for q in queues:
        if (out / q).exists():
            problems += line_problems((out / q).read_text())
            if a.dry_run:
                lines, more = dry_run((out / q).read_text(), Path(a.repo))
                print("\n".join(lines))
                problems += more
    for p in dict.fromkeys(problems):
        print(f"FAIL: {p}")
    print("check: " + ("refused" if problems else "ok"))
    return 1 if problems else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("write", "check"))
    ap.add_argument("queues")
    ap.add_argument("--checkout", required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--torch-fit", type=int)
    ap.add_argument("--torch-fail", type=int)
    ap.add_argument("--no-torch-prior", action="store_true")
    ap.add_argument("--inputs-dir", default=INPUTS)
    ap.add_argument("--run-root")
    ap.add_argument("--no-mkdir", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--allow-placeholder", action="store_true")
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    a = ap.parse_args(argv)
    try:
        return write(a) if a.cmd == "write" else check(a)
    except ValueError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
