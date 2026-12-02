#!/usr/bin/env python3
"""A fake Slurm controller for the CPU tests of the job scripts: sbatch, squeue, scontrol, fakectl.

The tests link each tool name to this file, and the program name picks the tool. The state lives in
$FAKE_DIR/jobs.json, under a lock. It copies the behaviour of the clusters' Slurm 24.11 that the scripts rely on:

  sbatch   reads --parsable, --comment=, -J/--job-name=, -d/--dependency=, --gres=, -w/--nodelist= and
           --export=, and skips the rest. $FAKE_DIR/mode: ok (default); accept_fail (queue the job, then exit 1,
           as on "Socket timed out"); refuse (exit 1, nothing queued); slow (queue the job, sleep 1, answer);
           lag (sleep 1, then queue and answer); end_fast (queue the job, end it COMPLETED at once, then exit
           1). $FAKE_DIR/kill_pid: after queueing, send SIGTERM to that PID once, then answer after 1 s.
  squeue   -h -a -u USER -t STATES -o FORMAT -w NODE -j ID. Without -t it lists only jobs that have not
           ended, as Slurm does; -t all lists every state. An ended job stays listed until "fakectl purge",
           as Slurm keeps it for MinJobAge. -j with an ID it does not hold fails with Slurm's message.
           $FAKE_DIR/squeue_fail makes every call fail.
  scontrol show config | show node -d NODE | -d show node NODE: Gres, GresUsed with the indices in use
           (gpu:H100:1(IDX:0)), State ($FAKE_DIR/node_state), CPUAlloc, AllocTRES, CPULoad and FreeMem.
           $FAKE_DIR/scontrol_fail makes "show node" fail.
  fakectl  start ID [IDX] | finish ID [STATE] | remove ID | purge [ID] | other TYPE STATE [IDX [NODE]] |
           reason ID REASON | schedule | cycle | count [NAME] | dump
           cycle ends every running job of the user, with the state that $FAKE_DIR/end_states gives its name
           ("NAME STATE" lines, default COMPLETED), frees the jobs that wait for it, and starts each pending
           job whose GPU is free. A job that exports SF_REQUIRE_PCI_BUS and starts on another bus
           ($FAKE_BUSES, index=bus, any GPU type) goes back to the queue with reason BeginTime, as the card
           guard does, and $FAKE_DIR/requeues counts it.

GPU indices: FAKE_GRES (default gpu:H100:2,gpu:4090:2) lists the types, and the indices run over them in
order, as Slurm numbers fuse1's GPUs: H100 0-1, 4090 2-3. A job starts on the lowest free index of its type.

A fake GPU:
  nvidia-smi --query-gpu=FIELDS --format=csv[,noheader][,nounits]: one row for the GPU that $FAKE_DIR/gpu.json
           describes (missing keys take an H100 at bus 27:00.0, busy, at PCIe generation 5 x16). A field named in
           FAKE_SMI_REJECT (commas) fails as an unknown field does, as an older driver does.

Two stand-ins for tools that a test machine may lack, linked only where the real tool is missing or differs:
  flock    -n FD, -w SECONDS FD and -u FD, on a descriptor the shell holds, as util-linux flock does.
  date     -Is, which BSD date spells -Iseconds; every other argument goes to /bin/date unchanged.
make_bin(root, tools) links the tools into root/bin and adds the stand-ins that the machine needs.
"""
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ENDED = {"BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED",
         "REVOKED", "TIMEOUT"}
SHORT = {"PD": "PENDING", "R": "RUNNING", "CG": "COMPLETING", "CD": "COMPLETED", "F": "FAILED", "TO": "TIMEOUT",
         "CA": "CANCELLED"}


def fake_dir():
    return Path(os.environ["FAKE_DIR"])


def gres_types():
    """[(type, count, first index)] in the order of FAKE_GRES."""
    out, first = [], 0
    for g in os.environ.get("FAKE_GRES", "gpu:H100:2,gpu:4090:2").split(","):
        _, typ, count = g.split(":")
        out.append((typ, int(count), first))
        first += int(count)
    return out


def buses():
    """{index: bus} from FAKE_BUSES, such as 0=27:00.0,1=38:00.0."""
    text = os.environ.get("FAKE_BUSES", "0=27:00.0,1=38:00.0")
    return {int(k): v.lower() for k, v in (x.split("=", 1) for x in text.split(",") if x)}


@contextmanager
def state():
    d = fake_dir()
    with open(d / "state.lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        path = d / "jobs.json"
        s = json.loads(path.read_text()) if path.exists() else {"next": 1000, "jobs": []}
        yield s
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(s, indent=1))
        tmp.replace(path)


def gpu_type(job):
    return job["gres"].split(":")[1] if job.get("gres") else None


def used_indices(jobs, node, typ):
    return sorted(i for j in jobs if j["state"] == "RUNNING" and j["node"] == node and gpu_type(j) == typ
                  for i in j.get("idx", []))


def start_job(jobs, job, idx=None):
    """Start a job on IDX, or on the lowest free index of its type. False when no index is free."""
    typ = gpu_type(job)
    if typ is not None:
        for t, count, first in gres_types():
            if t == typ:
                free = [i for i in range(first, first + count) if i not in used_indices(jobs, job["node"], typ)]
                break
        else:
            free = []
        if idx is None:
            if not free:
                return False
            idx = free[0]
        job["idx"] = [int(idx)]
    job.update(state="RUNNING", reason="None")
    return True


def end_job(job, end_state):
    job.update(state=end_state, reason="None", idx=[])


def sbatch(argv):
    d = fake_dir()
    parsable = False
    job = dict(comment="(null)", name="job", dep="", gres="", node="fuse1", export="",
               user=os.environ.get("USER", "tae"), state="PENDING", reason="None", idx=[])
    rest, i = [], 0
    takes = {"-p", "-o", "-e", "-A", "-t", "-c", "-n", "-N", "-D", "--mem", "--time", "--partition", "--output"}
    names = {"-J": "name", "-d": "dep", "-w": "node", "--job-name": "name", "--dependency": "dep",
             "--gres": "gres", "--nodelist": "node", "--export": "export"}
    while i < len(argv):
        x = argv[i]
        if x == "--parsable":
            parsable = True
        elif x.startswith("--comment="):
            job["comment"] = x.split("=", 1)[1]
        elif x in ("-J", "-d", "-w"):
            job[names[x]] = argv[i + 1]
            i += 1
        elif x.startswith("--") and "=" in x and x.split("=", 1)[0] in names:
            k, v = x.split("=", 1)
            job[names[k]] = v
        elif x in takes:
            i += 1
        elif x.startswith("-"):
            pass
        else:
            rest = argv[i:]
            break
        i += 1
    mode = (d / "mode").read_text().strip() if (d / "mode").exists() else "ok"
    with open(d / "calls.log", "a") as f:
        f.write(json.dumps(dict(mode=mode, argv=argv)) + "\n")
    if mode == "refuse":
        print("sbatch: error: Batch job submission failed: Invalid account", file=sys.stderr)
        return 1
    if mode == "lag":            # the controller takes 1 s before the job shows in squeue
        time.sleep(1)
    with state() as s:
        jid = s["next"]
        s["next"] += 1
        if job["dep"]:
            job["reason"] = "Dependency"
        job.update(id=jid, script=rest)
        if mode == "end_fast":   # the job runs and ends before sbatch answers
            end_job(job, "COMPLETED")
        s["jobs"].append(job)
    kp, ek = d / "kill_pid", d / "expect_kill"
    if ek.exists():              # the test writes the PID just after it starts the throttle
        for _ in range(50):
            if kp.exists():
                break
            time.sleep(0.1)
        ek.unlink()
    if kp.exists():
        pid = int(kp.read_text())
        kp.unlink()
        os.kill(pid, signal.SIGTERM)
        time.sleep(1)
    if mode == "slow":
        time.sleep(1)
    if mode in ("accept_fail", "end_fast"):
        print("sbatch: error: Batch job submission failed: Socket timed out on send/recv operation", file=sys.stderr)
        return 1
    print(f"{jid}" if parsable else f"Submitted batch job {jid}")
    return 0


def squeue(argv):
    d = fake_dir()
    user, states, fmt, node, ids = None, None, "%i %T", None, None
    i = 0
    while i < len(argv):
        x = argv[i]
        if x in ("-u", "-t", "-o", "-w", "-j"):
            v = argv[i + 1]
            i += 1
            if x == "-u":
                user = v
            elif x == "-t":
                states = "all" if v.lower() == "all" else {SHORT.get(t, t) for t in v.split(",")}
            elif x == "-o":
                fmt = v
            elif x == "-w":
                node = v
            else:
                ids = {int(t) for t in v.split(",")}
        i += 1
    if (d / "squeue_fail").exists():
        print("squeue: error: Socket timed out on send/recv operation", file=sys.stderr)
        return 1
    with state() as s:
        jobs = list(s["jobs"])
    if ids is not None and not any(j["id"] in ids for j in jobs):
        print("slurm_load_jobs error: Invalid job id specified", file=sys.stderr)
        return 1
    for j in jobs:
        if ids is not None and j["id"] not in ids:
            continue
        if user and j["user"] != user:
            continue
        if states is None and j["state"] in ENDED:
            continue
        if states not in (None, "all") and j["state"] not in states:
            continue
        if node and j["node"] != node:
            continue
        out = fmt
        gres = f"gres/gpu:{gpu_type(j)}:1" if gpu_type(j) else "N/A"
        for k, v in (("%i", j["id"]), ("%T", j["state"]), ("%r", j["reason"]), ("%k", j["comment"]),
                     ("%j", j["name"]), ("%u", j["user"]), ("%b", gres), ("%C", 8), ("%P", "Star"),
                     ("%M", "0:01"), ("%L", "1:00:00")):
            out = out.replace(k, str(v))
        print(out)
    return 0


def idx_text(indices):
    if not indices:
        return "N/A"
    lo, hi = indices[0], indices[-1]
    if hi - lo + 1 == len(indices):
        return f"{lo}-{hi}" if hi > lo else f"{lo}"
    return ",".join(str(i) for i in indices)


def scontrol(argv):
    d = fake_dir()
    args = [a for a in argv if a != "-d"]
    if args[:2] == ["show", "config"]:
        print("ClusterName             = faketest")
        print("MinJobAge               = 300 sec")
        return 0
    if args[:2] == ["show", "node"]:
        if (d / "scontrol_fail").exists():
            print("scontrol: error: Socket timed out on send/recv operation", file=sys.stderr)
            return 1
        node = args[2] if len(args) > 2 else "fuse1"
        with state() as s:
            jobs = list(s["jobs"])
        st = (d / "node_state").read_text().strip() if (d / "node_state").exists() else "MIXED"
        types = gres_types()
        gres = ",".join(f"gpu:{t}:{c}" for t, c, _ in types)
        parts = []
        for t, _, _ in types:
            busy = used_indices(jobs, node, t)
            parts.append(f"gpu:{t}:{len(busy)}(IDX:{idx_text(busy)})")
        used = ",".join(parts)
        running = sum(1 for j in jobs if j["state"] == "RUNNING" and j["node"] == node)
        print(f"NodeName={node} Arch=x86_64 CoresPerSocket=32")
        print(f"   CPUAlloc={8 * running} CPUEfctv=128 CPUTot=128 CPULoad=1.00")
        print(f"   Gres={gres}")
        print("   GresDrain=N/A")
        print(f"   GresUsed={used}")
        print("   RealMemory=1024000 AllocMem=0 FreeMem=900000 Sockets=2 Boards=1")
        print(f"   State={st} ThreadsPerCore=2")
        print(f"   AllocTRES=cpu={8 * running}")
        return 0
    if args[:1] in (["requeue"], ["update"]):
        with open(d / "scontrol.log", "a") as f:
            f.write(" ".join(argv) + "\n")
        return 0
    return 1


def bus_of(job):
    for part in job.get("export", "").split(","):
        if part.startswith("SF_REQUIRE_PCI_BUS="):
            return part.split("=", 1)[1].lower()[-7:]
    return None


def schedule(s):
    """Start each pending job without a dependency whose GPU is free; the card guard requeues a wrong card."""
    d = fake_dir()
    jobs = s["jobs"]
    bus_map = buses()
    for j in sorted(jobs, key=lambda x: x["id"]):
        if j["state"] != "PENDING" or j["reason"] in ("Dependency", "DependencyNeverSatisfied", "JobHeld"):
            continue
        if j["reason"] == "BeginTime":     # the guard's delay: one cycle
            j["reason"] = "None"
            continue
        if not start_job(jobs, j):
            j["reason"] = "Resources"
            continue
        want = bus_of(j)
        got = bus_map.get(j["idx"][0]) if j.get("idx") else None
        if want and got != want:
            j.update(state="PENDING", reason="BeginTime", idx=[])
            n = int((d / "requeues").read_text()) if (d / "requeues").exists() else 0
            (d / "requeues").write_text(str(n + 1))


def fakectl(argv):
    d = fake_dir()
    cmd = argv[0]
    with state() as s:
        jobs = s["jobs"]
        by_id = {j["id"]: j for j in jobs}
        if cmd == "start":
            start_job(jobs, by_id[int(argv[1])], int(argv[2]) if len(argv) > 2 else None)
        elif cmd == "finish":
            end_job(by_id[int(argv[1])], argv[2] if len(argv) > 2 else "COMPLETED")
        elif cmd == "remove":
            jobs.remove(by_id[int(argv[1])])
        elif cmd == "purge":    # Slurm drops ended jobs after MinJobAge
            keep = [j for j in jobs if j["state"] not in ENDED or (len(argv) > 1 and j["id"] != int(argv[1]))]
            jobs[:] = keep
        elif cmd == "reason":
            by_id[int(argv[1])]["reason"] = argv[2]
        elif cmd == "other":     # another user's job, on fuse1 unless a node is named
            job = dict(id=s["next"], user="other", state="PENDING", reason="None", comment="(null)", name="other",
                       dep="", gres=f"gpu:{argv[1]}:1", node=argv[4] if len(argv) > 4 else "fuse1", export="",
                       script=[], idx=[])
            s["next"] += 1
            jobs.append(job)
            if argv[2] == "RUNNING":
                start_job(jobs, job, int(argv[3]) if len(argv) > 3 else None)
            print(job["id"])
        elif cmd == "schedule":
            schedule(s)
        elif cmd == "cycle":
            ends = {}
            if (d / "end_states").exists():
                ends = dict(line.split()[:2] for line in (d / "end_states").read_text().splitlines() if line.strip())
            for j in jobs:
                if j["state"] == "RUNNING" and j["user"] != "other":
                    end_job(j, ends.get(j["name"], "COMPLETED"))
            done = {j["id"]: j["state"] for j in jobs if j["state"] in ENDED}
            for j in jobs:
                if j["state"] == "PENDING" and j["reason"] == "Dependency":
                    dep = j["dep"]
                    if dep.startswith("afterok:"):
                        want = int(dep.split(":")[1])
                        if done.get(want) == "COMPLETED":
                            j["reason"] = "None"
                        elif want in done:
                            j["reason"] = "DependencyNeverSatisfied"
                    elif dep == "singleton" and not any(
                            o is not j and o["name"] == j["name"] and o["state"] not in ENDED and
                            (o["state"] == "RUNNING" or o["reason"] != "Dependency") for o in jobs):
                        j["reason"] = "None"
            schedule(s)
        elif cmd == "count":     # jobs that sbatch queued, in any state
            print(sum(1 for j in jobs if len(argv) < 2 or j["name"] == argv[1]))
        elif cmd == "dump":
            for j in jobs:
                print(j["id"], j["user"], j["state"], j["reason"], j["comment"], j["name"], j["dep"] or "-",
                      j["gres"] or "-", ",".join(str(i) for i in j.get("idx", [])) or "-",
                      "script=" + json.dumps(j["script"]))
    return 0


def flock(argv):
    """util-linux flock on a descriptor that the calling shell holds: -n FD, -w SECONDS FD, -u FD."""
    nonblock, wait, unlock, fd, i = False, None, False, None, 0
    while i < len(argv):
        x = argv[i]
        if x == "-n":
            nonblock = True
        elif x == "-u":
            unlock = True
        elif x == "-w":
            wait = float(argv[i + 1])
            i += 1
        else:
            fd = int(x)
        i += 1
    if unlock:
        fcntl.flock(fd, fcntl.LOCK_UN)
        return 0
    deadline = time.time() + (0 if nonblock else (wait if wait is not None else 1e9))
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return 0
        except BlockingIOError:
            if time.time() >= deadline:
                return 1
            time.sleep(0.05)


def date(argv):
    os.execv("/bin/date", ["date"] + ["-Iseconds" if a == "-Is" else a for a in argv])


GPU = {"index": 0, "name": "NVIDIA H100 PCIe", "uuid": "GPU-15847631-6cbb-ec60-3479-71a2c88eb9be",
       "pci.bus_id": "00000000:27:00.0", "driver_version": "595.71.05", "pstate": "P0", "clocks.sm": 1755,
       "clocks.mem": 1593, "clocks.max.sm": 1755, "power.draw": 280.5, "power.limit": 350.0, "temperature.gpu": 61,
       "clocks_event_reasons.active": "0x0000000000000000", "clocks_throttle_reasons.active": "0x0000000000000000",
       "utilization.gpu": 97, "memory.used": 40960, "memory.total": 81559, "pcie.link.gen.current": 5,
       "pcie.link.gen.max": 5, "pcie.link.width.current": 16, "pcie.link.width.max": 16}


def nvidia_smi(argv):
    query = next((a.split("=", 1)[1] for a in argv if a.startswith("--query-gpu=")), None)
    fmt = next((a.split("=", 1)[1] for a in argv if a.startswith("--format=")), "csv")
    if query is None:
        print("fake nvidia-smi: only --query-gpu")
        return 0
    gpu = dict(GPU)
    path = fake_dir() / "gpu.json"
    if path.exists():
        gpu.update(json.loads(path.read_text()))
    fields = query.split(",")
    reject = [f for f in os.environ.get("FAKE_SMI_REJECT", "").split(",") if f]
    for f in fields:
        if f in reject or f not in gpu and f != "timestamp":
            print(f'Field "{f}" is not a valid field to query.\n')
            return 2
    gpu["timestamp"] = time.strftime("%Y/%m/%d %H:%M:%S.000")
    if "noheader" not in fmt:
        print(", ".join(fields))
    print(", ".join(str(gpu[f]) for f in fields))
    return 0


def make_bin(root, tools=("sbatch", "squeue", "scontrol", "fakectl")):
    """root/bin with each tool linked to this file, plus flock and date where the machine lacks them."""
    tools = list(tools)
    if shutil.which("flock") is None:
        tools.append("flock")
    try:
        bsd_date = subprocess.run(["date", "-Is"], capture_output=True, timeout=10).returncode != 0
    except OSError:
        bsd_date = True
    if bsd_date:
        tools.append("date")
    bin_dir = Path(root) / "bin"
    bin_dir.mkdir(exist_ok=True)
    me = Path(__file__).resolve()
    me.chmod(0o755)
    for tool in tools:
        (bin_dir / tool).symlink_to(me)
    return bin_dir


if __name__ == "__main__":
    tool = Path(sys.argv[0]).name
    sys.exit({"sbatch": sbatch, "squeue": squeue, "scontrol": scontrol, "fakectl": fakectl, "flock": flock,
              "date": date, "nvidia-smi": nvidia_smi}[tool](sys.argv[1:]))
