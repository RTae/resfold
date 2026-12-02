import csv
import re
import statistics
import sys

# Usage: python3 -I ncu_limiter_summary.py <raw.csv> <kernel-substring>
# Reads an ncu raw CSV export: row 1 names, row 2 units, later rows launches.

LIMITER = re.compile(
    r"(gpu__time_duration\.sum|sm__inst_executed_pipe_(xu|fma|alu|uniform)|"
    r"sm__pipe_tensor_cycles_active|sm__throughput|issue_active|warps_active|"
    r"dram__throughput\.avg\.pct|l1tex__m_xbar2l1tex_read_bytes\.sum\.pct|"
    r"launch__occupancy_limit|launch__registers|launch__shared_mem|"
    r"smsp__warp_issue_stalled)",
    re.IGNORECASE,
)


def main() -> int:
    path, kernel = sys.argv[1], sys.argv[2]
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    header, units = rows[0], rows[1]
    data = [r for r in rows[2:] if len(r) == len(header)]
    kcol = header.index("Kernel Name")
    selected = [r for r in data if kernel in r[kcol]]
    print(f"launches {len(data)} in file, {len(selected)} match '{kernel}'")
    if not selected:
        print("no matching launch: exit 1")
        return 1
    for j, name in enumerate(header):
        if not LIMITER.search(name):
            continue
        vals = []
        for r in selected:
            try:
                vals.append(float(r[j].replace(",", "")))
            except ValueError:
                pass
        if vals:
            unit = units[j] if j < len(units) else ""
            print(f"{name} [{unit}]: median {statistics.median(vals):.4g} (n={len(vals)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
