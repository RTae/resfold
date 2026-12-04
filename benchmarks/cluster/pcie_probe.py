"""Measure pinned host/device copy rates and sample the active PCIe link for each visible GPU."""

import csv
import os
import subprocess
import sys
import threading
import time

import torch

OUT = sys.argv[1]
GIB = 2**30
Q = "index,uuid,name,pci.bus_id,pstate,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max"


def smi_target(dev_idx: int) -> str:
    bus = os.environ.get("SF_CARD_BUS", "").strip()
    visible = [v.strip() for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip()]
    if bus and (len(visible) <= 1 or torch.cuda.device_count() == 1):
        return bus
    if dev_idx < len(visible):
        return visible[dev_idx]
    return str(dev_idx)


def smi(target: str):
    r = subprocess.run(["nvidia-smi", "-i", target, f"--query-gpu={Q}", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.strip()
    return [x.strip() for x in r.split(",")]


def sysfs(bus):
    d = "/sys/bus/pci/devices/0000:" + bus.split(":", 1)[1].lower()
    out = {}
    for name in ("current_link_speed", "max_link_speed", "current_link_width", "max_link_width"):
        try:
            out["dev_" + name] = open(os.path.join(d, name)).read().strip()
        except OSError:
            out["dev_" + name] = ""
        try:
            parent = os.path.dirname(os.path.realpath(d))
            out["bridge_" + name] = open(os.path.join(parent, name)).read().strip()
        except OSError:
            out["bridge_" + name] = ""
    return out


rows = []
host = os.uname().nodename
job = os.environ.get("SLURM_JOB_ID", "")
for i in range(torch.cuda.device_count()):
    torch.cuda.set_device(i)
    idx = smi_target(i)
    before = smi(idx)
    size = 2 * GIB
    h = torch.empty(size, dtype=torch.uint8, pin_memory=True)
    g = torch.empty(size, dtype=torch.uint8, device=f"cuda:{i}")
    for _ in range(2):
        g.copy_(h, non_blocking=True)
        h.copy_(g, non_blocking=True)
    torch.cuda.synchronize()
    for direction in ("host_to_gpu", "gpu_to_host"):
        samples, stop = [], threading.Event()

        def sample():
            while not stop.is_set():
                samples.append(smi(idx)[5])
                time.sleep(0.2)
        t = threading.Thread(target=sample)
        t.start()
        reps = 10
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            if direction == "host_to_gpu":
                g.copy_(h, non_blocking=True)
            else:
                h.copy_(g, non_blocking=True)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        sys_during = sysfs(before[3])
        stop.set()
        t.join()
        rows.append(dict(host=host, job=job, index=before[0], uuid=before[1], name=before[2], pci_bus=before[3],
                         direction=direction, gib_per_s=round(reps * size / GIB / dt, 2),
                         gen_idle=before[5], gen_max=before[6], width_idle=before[7], width_max=before[8],
                         gen_during_copy=";".join(sorted(set(samples))), **sys_during))
        print(rows[-1], flush=True)
    del h, g
    torch.cuda.empty_cache()
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("wrote", OUT)
