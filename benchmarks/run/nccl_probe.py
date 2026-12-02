"""Measure GPU link collectives and record their topology, transports and per-rank provenance.

Each arm starts fresh processes with explicit NCCL settings and rank-ordered GPU UUIDs.
Timing excludes the barrier, synchronizes both boundaries and uses the slowest rank.
Rates distinguish message bytes, algorithm bandwidth and bytes sent to other ranks.
Strict NUMA placement and shifted-all-to-all correctness checks remain part of the protocol.

See README.md for launch options and the CPU gloo path.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import statistics
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

GRID = tuple(2 ** k for k in range(23, 32))   # 8 MiB to 2 GiB, 9 sizes
# The kit's sizes (the gate's Harness): the ring step, 512 rows x N x 128 x 2 B; the transpose block, (N/P)^2 x 128 x 2 B;
# the bias gather, [N/P, N, 4] in bf16. Those at 4096 tokens lie on the grid.
KIT = {
    536_870_912: "ring step, 4096",
    353_894_400: "ring step, 2700",
    1_073_741_824: "transpose block, P=2, 4096",
    116_640_000: "transpose block, P=4, 2700",
    67_108_864: "bias gather, P=2, 4096",
}
# The channel switch's message (phase 2's desk, B5, section 5.4): the pair grid G/P per rank, G/P^2 per peer, with
# G = N^2 x 128 x 2 B at N = 8192 and P = 8. It lies on the grid.
SWITCH = 8192 ** 2 * 128 * 2 // 8 ** 2
OPS = ("sendrecv", "oneway", "all_gather", "all_to_all", "shifted_all_to_all", "shift")
GATE_OPS = OPS[:4]   # the multi-GPU gate's operations, the default of run
N_MESSAGES = ("all_gather", "all_to_all", "shifted_all_to_all")   # the operations of n messages
ARMS = {"A": {}, "B": {"NCCL_P2P_LEVEL": "SYS"}, "C": {"NCCL_P2P_DISABLE": "1"}}
DEBUG_SUBSYS = "INIT,GRAPH,ENV,P2P,SHM,TUNING"
RESULT_KEYS = ("versions", "hostname", "backend", "ranks", "arm", "arm_env", "cleared_env", "buses", "uuids",
               "numa_nodes", "sockets", "binding", "cpus", "peer_access", "warmup_runs", "timed_runs", "ops", "start",
               "end")
OP_KEYS = ("op", "direction", "label", "message_bytes", "size_bytes", "kit_size", "runs", "median_s", "p25_s",
           "p75_s", "min_s", "max_s", "per_run_s", "algbw_gbps", "busbw_gbps")


# ---- pure helpers (no PyTorch) ----------------------------------------------------------------------------------------

def short_bus(bus):
    """``00000000:27:00.0`` or ``27:00.0`` -> ``27:00.0``, upper case as nvidia-smi prints it."""
    bus = bus.strip()
    parts = bus.split(":")
    if len(parts) < 2 or len(parts[-1]) != 4 or parts[-1][2] != ".":
        raise ValueError(f"not a PCI bus: {bus!r}")
    return f"{parts[-2]}:{parts[-1]}".upper()


def split_list(text):
    return [x for x in text.replace(",", "+").split("+") if x]


def parse_sizes(text):
    """``grid``, ``kit`` and byte counts, joined by "+", as a sorted tuple of unique message bytes."""
    out = set()
    for item in split_list(text):
        if item == "grid":
            out.update(GRID)
        elif item == "kit":
            out.update(b for b in KIT if b not in GRID)
        elif item == "switch":
            out.add(SWITCH)
        elif item.isdigit() and int(item) > 0:
            out.add(int(item))
        else:
            raise ValueError(f"not a size: {item!r} (grid, kit, switch or a positive byte count)")
    return tuple(sorted(out))


def parse_ops(text, ranks):
    ops = split_list(text)
    bad = [o for o in ops if o not in OPS]
    if bad:
        raise ValueError(f"unknown operations {bad}; known: {', '.join(OPS)}")
    if "oneway" in ops and ranks != 2:
        raise ValueError("oneway runs on a pair only")
    return [o for o in OPS if o in ops]


def size_bytes(op, message, ranks):
    """nccl-tests' size of one operation: the message for send/recv, n messages for the collectives."""
    return message * ranks if op in N_MESSAGES else message


def bus_factor(op, ranks):
    """busbw over algbw, as nccl-tests defines it."""
    return (ranks - 1) / ranks if op in N_MESSAGES else 1.0


def shift_peers(rank, ranks, t):
    """(the rank it sends to, the rank it receives from) in round ``t`` of the shifted all-to-all."""
    return (rank + t) % ranks, (rank - t) % ranks


def rates(op, message, ranks, seconds):
    """(algbw, busbw) in GB/s of 1e9 bytes."""
    alg = size_bytes(op, message, ranks) / seconds / 1e9
    return alg, alg * bus_factor(op, ranks)


def arm_env(arm, environ, out_dir):
    """The environment of one arm's launch: (env, the arm's settings, the cleared NCCL variables). Every NCCL_*
    variable of ``environ`` is cleared, then the debug capture and the arm's settings are set."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; arms: {', '.join(ARMS)}")
    cleared = {k: v for k, v in environ.items() if k.startswith("NCCL_")}
    env = {k: v for k, v in environ.items() if not k.startswith("NCCL_")}
    env.update(NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS=DEBUG_SUBSYS,
               NCCL_DEBUG_FILE=str(Path(out_dir) / "nccl.%h.%p.log"),
               NCCL_TOPO_DUMP_FILE=str(Path(out_dir) / "topo.xml"))
    env.update(ARMS[arm])
    return env, dict(ARMS[arm]), cleared


def parse_cpulist(text):
    """``0-3,8,10-11`` -> {0, 1, 2, 3, 8, 10, 11}."""
    out = set()
    for part in text.strip().split(","):
        if not part:
            continue
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return out


def bus_uuids(smi_text, buses):
    """The UUID of each bus, in the order of ``buses``, from ``nvidia-smi --query-gpu=uuid,pci.bus_id
    --format=csv,noheader``."""
    found = {}
    for line in smi_text.splitlines():
        if "," not in line:
            continue
        uuid, bus = (x.strip() for x in line.split(",", 1))
        found[short_bus(bus)] = uuid
    missing = [b for b in buses if short_bus(b) not in found]
    if missing:
        raise SystemExit(f"FAIL: no GPU of this job at {', '.join(missing)}; nvidia-smi shows {', '.join(found)}")
    return [found[short_bus(b)] for b in buses]


def numa_node(bus, sysroot="/sys"):
    """The NUMA node of a GPU's PCI device, or None when sysfs names none. sysfs writes the bus in lower case."""
    path = Path(sysroot) / "bus/pci/devices" / f"0000:{short_bus(bus).lower()}" / "numa_node"
    try:
        node = int(path.read_text().strip())
    except (OSError, ValueError):
        return None
    return node if node >= 0 else None


def socket_of(node, sysroot="/sys"):
    """The socket (physical package) of NUMA ``node``: that of its first CPU, or None when sysfs names none."""
    root = Path(sysroot) / "devices/system"
    try:
        first = min(parse_cpulist((root / f"node/node{node}/cpulist").read_text()))
        return int((root / f"cpu/cpu{first}/topology/physical_package_id").read_text().strip())
    except (OSError, ValueError):
        return None


def binding_cpus(node, allowed, sysroot="/sys"):
    """(kind, CPUs) for a rank whose GPU sits on NUMA ``node``, within the job's CPUs ``allowed``: the node's CPUs
    ("numa"), else the CPUs of the node's socket ("socket"), else every allowed CPU ("none")."""
    allowed = set(allowed)
    root = Path(sysroot) / "devices/system"
    if node is not None:
        try:
            local = parse_cpulist((root / f"node/node{node}/cpulist").read_text())
        except OSError:
            local = set()
        if local & allowed:
            return "numa", sorted(local & allowed)

        def package(cpu):
            try:
                return (root / f"cpu/cpu{cpu}/topology/physical_package_id").read_text().strip()
            except OSError:
                return None
        sockets = {package(c) for c in local} - {None}
        same = {c for c in allowed if package(c) in sockets}
        if same:
            return "socket", sorted(same)
    return "none", sorted(allowed)


def require_numa_binding(buses, allowed, sysroot="/sys"):
    """Stop a launch before any timing when a rank cannot bind to its GPU's NUMA node within the job's CPUs ``allowed``
    (the gate's Harness, "Links"). SHM sends go through host memory, so a rank on another node can move the rate."""
    loose = [(b, numa_node(b, sysroot), binding_cpus(numa_node(b, sysroot), allowed, sysroot)[0]) for b in buses]
    loose = [x for x in loose if x[2] != "numa"]
    if loose:
        raise SystemExit("FAIL: no CPU of this job on the NUMA node of " + ", ".join(
            f"{b} (node {n}, binding {k})" for b, n, k in loose) + "; ask for CPUs on every GPU's node, or pass "
            "--loose-binding for a run of no record")


def allowed_cpus():
    """The CPUs that this process may run on (every CPU where the platform cannot say, as on macOS)."""
    get = getattr(os, "sched_getaffinity", None)
    return set(get(0)) if get else set(range(os.cpu_count() or 1))


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ---- the ranks ---------------------------------------------------------------------------------------------------

def _rank_main(rank, cfg):
    import torch
    import torch.distributed as dist

    n, cuda = cfg["ranks"], cfg["backend"] == "nccl"
    bus = cfg["buses"][rank] if cfg["buses"] else None
    node = numa_node(bus) if bus else None
    kind, cpus = binding_cpus(node, allowed_cpus()) if bus else ("none", sorted(allowed_cpus()))
    if kind != "none" and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, cpus)
    uuid_ok = None
    if cuda:
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
        uuid = str(torch.cuda.get_device_properties(rank).uuid).lower()
        uuid_ok = uuid in cfg["uuids"][rank].lower()
        if not uuid_ok:
            raise SystemExit(f"FAIL: rank {rank} runs on GPU {uuid}, not on {cfg['uuids'][rank]} at {bus}")

        def sync():
            torch.cuda.synchronize(device)
    else:
        device = torch.device("cpu")

        def sync():
            pass
    kw = {"device_id": device} if cuda else {}
    dist.init_process_group(cfg["backend"], init_method=f"tcp://127.0.0.1:{cfg['port']}", rank=rank, world_size=n,
                            timeout=timedelta(minutes=20), **kw)
    me = dict(rank=rank, bus=bus, numa_node=node, socket=None if node is None else socket_of(node), binding=kind,
              cpus=cpus, uuid_ok=uuid_ok)
    every = [None] * n
    dist.all_gather_object(every, me)
    peer = None
    if cuda and rank == 0:
        peer = [[i == j or torch.cuda.can_device_access_peer(i, j) for j in range(n)] for i in range(n)]

    def max_rank_elapsed(operation):
        sync()
        start = time.perf_counter()
        operation()
        sync()
        elapsed = torch.tensor(time.perf_counter() - start, dtype=torch.float64, device=device)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        return float(elapsed.item())

    def timed(operation):
        for _ in range(cfg["warmup"]):
            dist.barrier()
            max_rank_elapsed(operation)
        values = []
        for _ in range(cfg["timed"]):
            dist.barrier()
            values.append(max_rank_elapsed(operation))
        q = statistics.quantiles(values, n=4, method="inclusive")
        return dict(runs=len(values), median_s=round(statistics.median(values), 9), p25_s=round(q[0], 9),
                    p75_s=round(q[2], 9), min_s=round(min(values), 9), max_s=round(max(values), 9),
                    per_run_s=[round(v, 9) for v in values])

    def exchange(send, recv, to, frm):
        ops = []
        if to is not None:
            ops.append(dist.P2POp(dist.isend, send, to))
        if frm is not None:
            ops.append(dist.P2POp(dist.irecv, recv, frm))
        if to is not None and frm is not None and rank > min(to, frm):
            ops.reverse()   # the archived probe's order: the lower rank sends first
        for work in dist.batch_isend_irecv(ops) if ops else []:
            work.wait()

    def shifted_all_to_all(recv, send):
        """all_to_all_single's transform as n - 1 rounds of one send/recv group each, in the order of t."""
        m = send.numel() // n
        recv[rank * m:(rank + 1) * m].copy_(send[rank * m:(rank + 1) * m])
        for t in range(1, n):
            to, frm = shift_peers(rank, n, t)
            exchange(send[to * m:(to + 1) * m], recv[frm * m:(frm + 1) * m], to, frm)

    def check_shifted(m=4096):
        """Stop the launch unless the shifted all-to-all gives all_to_all_single's output on a small buffer."""
        send = ((torch.arange(n * m, device=device) + rank * n * m) % 251).to(torch.uint8)
        want, got = torch.zeros_like(send), torch.zeros_like(send)
        dist.all_to_all_single(want, send)
        shifted_all_to_all(got, send)
        sync()
        if not torch.equal(want, got):
            raise SystemExit(f"FAIL: rank {rank}: the shifted all-to-all differs from all_to_all_single")

    # PyTorch 2.14 renames all_gather_into_tensor to all_gather_single; take whichever this PyTorch has
    gather = getattr(dist, "all_gather_single", None) or dist.all_gather_into_tensor
    results = []
    for op in cfg["ops"]:
        if op == "shifted_all_to_all":
            check_shifted()
            if rank == 0:
                print("shifted_all_to_all gives all_to_all_single's output", flush=True)
        for message in cfg["sizes"]:
            cases = ([("0->1", 0, 1), ("1->0", 1, 0)] if op == "oneway" else
                     [(f"+{t}", t, None) for t in range(1, n)] if op == "shift" else [("", None, None)])
            for direction, src, dst in cases:
                send = torch.empty(message if op == "all_gather" else size_bytes(op, message, n), dtype=torch.uint8,
                                   device=device)
                recv = torch.empty(size_bytes(op, message, n), dtype=torch.uint8, device=device)
                if op == "sendrecv":
                    def operation(send=send, recv=recv):
                        exchange(send, recv, (rank + 1) % n, (rank - 1) % n)
                elif op == "oneway":
                    def operation(send=send, recv=recv, src=src, dst=dst):
                        exchange(send, recv, dst if rank == src else None, src if rank == dst else None)
                elif op == "shift":
                    def operation(send=send, recv=recv, t=src):
                        exchange(send, recv, *shift_peers(rank, n, t))
                elif op == "all_gather":
                    def operation(send=send, recv=recv):
                        gather(recv, send)
                elif op == "shifted_all_to_all":
                    def operation(send=send, recv=recv):
                        shifted_all_to_all(recv, send)
                else:
                    def operation(send=send, recv=recv):
                        dist.all_to_all_single(recv, send)
                row = dict(op=op, direction=direction, label="ceiling" if op == "oneway" else "",
                           message_bytes=message, size_bytes=size_bytes(op, message, n), kit_size=KIT.get(message, ""),
                           **timed(operation))
                row["algbw_gbps"], row["busbw_gbps"] = (round(x, 4) for x in rates(op, message, n, row["median_s"]))
                results.append(row)
                if rank == 0:
                    print(f"{op}{' ' + direction if direction else ''} {message} B: median {row['median_s']:.6f} s,"
                          f" busbw {row['busbw_gbps']:.3f} GB/s", flush=True)
                del operation, send, recv   # free the buffers before the next size
                if cuda:
                    torch.cuda.empty_cache()
    if rank == 0:
        out = dict(cfg["record"], binding=[x["binding"] for x in every], cpus=[x["cpus"] for x in every],
                   numa_nodes=[x["numa_node"] for x in every], sockets=[x["socket"] for x in every],
                   peer_access=peer, ops=results,
                   end=datetime.now().astimezone().isoformat(timespec="seconds"))
        out["versions"]["nccl"] = ".".join(map(str, torch.cuda.nccl.version())) if cuda else None
        path = Path(cfg["out"]) / "result.json"
        path.with_suffix(".tmp").write_text(json.dumps({k: out[k] for k in RESULT_KEYS}, indent=1) + "\n")
        path.with_suffix(".tmp").replace(path)
    dist.barrier()
    dist.destroy_process_group()


def run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.backend == "nccl":
        buses = [short_bus(b) for b in split_list(a.buses or "")]
        if len(buses) < 2 or len(set(buses)) != len(buses):
            raise SystemExit("FAIL: --buses names two or more different buses")
        smi = subprocess.run(["nvidia-smi", "--query-gpu=uuid,pci.bus_id", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout
        uuids = bus_uuids(smi, buses)
        if not a.loose_binding:
            require_numa_binding(buses, allowed_cpus())
        ranks = len(buses)
    else:
        buses, uuids, ranks = [], [], a.cpu_ranks
    ops = parse_ops(a.ops, ranks)
    env, settings, cleared = arm_env(a.arm, os.environ, out)
    if a.backend == "nccl":
        env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(uuids))
    saved = dict(os.environ)
    os.environ.clear()
    os.environ.update(env)   # the spawned ranks take this environment
    import torch
    import torch.multiprocessing as mp

    record = dict(versions=dict(torch=torch.__version__, cuda=torch.version.cuda), hostname=socket.gethostname(),
                  backend=a.backend, ranks=ranks, arm=a.arm, arm_env=settings, cleared_env=cleared, buses=buses,
                  uuids=uuids, warmup_runs=a.warmup, timed_runs=a.timed,
                  start=datetime.now().astimezone().isoformat(timespec="seconds"))
    cfg = dict(backend=a.backend, ranks=ranks, buses=buses, uuids=uuids, ops=ops, sizes=parse_sizes(a.sizes),
               warmup=a.warmup, timed=a.timed, port=a.port or free_port(), out=str(out), record=record)
    print(f"== nccl_probe: arm {a.arm} {settings or '(default)'}, {ranks} ranks on {' '.join(buses) or a.backend}, "
          f"cleared {sorted(cleared) or 'nothing'}", flush=True)
    try:
        mp.spawn(_rank_main, args=(cfg,), nprocs=ranks, join=True)
    finally:
        os.environ.clear()
        os.environ.update(saved)
    return 0


# ---- the transports of a launch -------------------------------------------------------------------------------------
# NCCL's INFO log names each connection. The format strings of NCCL 2.30 (libnccl.so.2 of the environments on fuse and
# ja) take three forms: "Channel 02/1 : 0[0] -> 1[1] via P2P/CUMEM/read", whose number after the slash is the connection
# index, 0 for the channels of the collectives and 1 for send/recv (all-to-all runs on send/recv); "Channel 00 : 0[0] ->
# 1[1] via SHM/direct", with no index; and the NET form, which adds "[send]" or "[receive]" before "via". An SHM line
# takes its kind from its place in the log: the collectives connect first (the init's all_gather_object, the barrier
# and the timer's all-reduce), and each such setup ends with a "Connected all rings" or "Connected all trees" line
# (``SETUP_DONE``). So an SHM line before a later such line belongs to a collective, and one after the last such line to
# send/recv. That order is a reading of NCCL's setup that no real log of ours has tested yet. So the parser stops where
# the order breaks: a setup line after a line that names a send/recv connection, with SHM lines between them, leaves
# the kind of those SHM lines open. A line of the "Channel ... -> ..." kind in any other form stops the parser too: a
# transport is read from the log, never assumed.

CONNECTION = re.compile(r"NCCL INFO Channel (\d+)(?:/(\d+))? : (\d+)\[[0-9a-fA-Fx]+\] -> (\d+)\[[0-9a-fA-Fx]+\]"
                        r" (?:\[(send|receive)\] )?via (.+?)\s*$")
SETUP_DONE = re.compile(r"NCCL INFO Connected (?:all rings|all trees|binomial trees|NVLS|Collnet|CollNet)")
VERSION = re.compile(r"NCCL INFO NCCL version (\S+)")
LEVEL = re.compile(r"NCCL INFO (NCCL_P2P_(?:LEVEL|DISABLE)) set by environment to (\S+)")


def transports(folder):
    """The transports of one launch from the INFO logs nccl.*.log in ``folder``: for the p2p and the collective
    channels and for all of them, the transports ("P2P", "SHM", "NET", joined by "+"), their full names and the count of
    connections (channel, sender, receiver), with the NCCL version and the P2P setting that the environment gave."""
    logs = sorted(Path(folder).glob("nccl.*.log"))
    if not logs:
        raise SystemExit(f"FAIL: no NCCL INFO log in {folder}")
    seen = {"p2p": {}, "collective": {}}
    version, level = "", "default"
    for log in logs:
        pending = []   # SHM lines whose kind waits for the next setup line
        sendrecv = None   # the first line of this log that names a send/recv connection
        for line in log.read_text(errors="replace").splitlines():
            if m := VERSION.search(line):
                version = m.group(1)
            if m := LEVEL.search(line):
                level = f"{m.group(1)}={m.group(2)}"
            if SETUP_DONE.search(line):
                if pending and sendrecv:
                    raise SystemExit(f"FAIL: {log}: SHM lines sit between a send/recv connection ({sendrecv}) and a "
                                     f"later setup line ({line.strip()}), so their kind is open")
                for key, name in pending:
                    seen["collective"][key] = name
                pending = []
                continue
            if "NCCL INFO Channel " not in line or " -> " not in line:
                continue
            m = CONNECTION.search(line)
            if m is None:
                raise SystemExit(f"FAIL: {log}: not a connection line of a known form: {line}")
            key, name = (int(m.group(1)), int(m.group(3)), int(m.group(4))), m.group(6)
            if m.group(5) or (m.group(2) is not None and int(m.group(2)) > 0):
                seen["p2p"][key] = name
                sendrecv = sendrecv or line.strip()
            elif m.group(2) is not None:
                seen["collective"][key] = name
            else:
                pending.append((key, name))
        for key, name in pending:
            seen["p2p"][key] = name
    out = {"nccl_version": version, "p2p_level": level}
    every = [n for conns in seen.values() for n in conns.values()]
    for kind, names in (*((k, list(v.values())) for k, v in seen.items()), ("all", every)):
        names = sorted(set(names))
        out[kind] = "+".join(sorted({n.split("/")[0] for n in names}))
        out[f"{kind}_detail"] = "+".join(names)
    for kind, conns in seen.items():
        out[f"{kind}_channels"] = len(conns)
    out["all_channels"] = sum(len(c) for c in seen.values())
    return out


def topology(a):
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    smi = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id,name", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout
    gpus = [dict(zip(("index", "uuid", "bus", "name"), (x.strip() for x in line.split(","))))
            for line in smi.splitlines() if line.strip()]
    for g in gpus:
        g["bus"] = short_bus(g["bus"])
        g["numa_node"] = numa_node(g["bus"])
    import torch

    n = torch.cuda.device_count()
    peer = [[i == j or torch.cuda.can_device_access_peer(i, j) for j in range(n)] for i in range(n)]
    text = json.dumps(dict(gpus=gpus, peer_access=peer), indent=1) + "\n"
    Path(a.out).write_text(text)
    print(text, end="")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="one arm's launch: one rank per bus")
    r.add_argument("--buses", help="the GPUs in rank order, joined by +, such as 27:00.0+38:00.0")
    r.add_argument("--arm", required=True, choices=sorted(ARMS))
    r.add_argument("--ops", default="+".join(GATE_OPS))
    r.add_argument("--sizes", default="grid+kit")
    r.add_argument("--warmup", type=int, default=5)
    r.add_argument("--timed", type=int, default=20)
    r.add_argument("--out", required=True)
    r.add_argument("--port", type=int, help="the rendezvous port (default: a free one)")
    r.add_argument("--backend", default="nccl", choices=("nccl", "gloo"), help="gloo is the CPU test path")
    r.add_argument("--cpu-ranks", type=int, default=2, help="the ranks of the gloo test path")
    r.add_argument("--loose-binding", action="store_true",
                   help="time even when a rank cannot bind to its GPU's NUMA node (a run of no record)")
    t = sub.add_parser("topology", help="CUDA's peer-access matrix over every visible GPU")
    t.add_argument("--out", required=True)
    x = sub.add_parser("transports", help="the transports of one launch, from its NCCL INFO logs")
    x.add_argument("folder")
    a = ap.parse_args(argv)
    if a.cmd == "transports":
        print(json.dumps(transports(a.folder), indent=1))
        return 0
    if a.cmd == "run":
        if a.warmup < 1 or a.timed < 3:
            ap.error("timing needs one untimed run and three timed runs at least")
        return run(a)
    return topology(a)


if __name__ == "__main__":
    sys.exit(main())
