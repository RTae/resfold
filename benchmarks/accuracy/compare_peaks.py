"""Compare allocated and reserved GiB peaks in two run statuses.

Allocator statistics, pointer-keyed pool summaries and device total/free memory stay out.
Print differing or missing peaks and one PEAKS summary, consumed by commit_bits.sh.
Invocation and acceptance rules: benchmarks/accuracy/README-bits.md.
"""

import json
import re
import sys

PEAK = re.compile(r"(allocated|reserved)\w*_gib$")   # a key, or a key of the dict that holds the number
# The allocator's statistics, and the pool summaries of official_model.py, which key each pool by its CUDA stream's
# pointer (gate_status.py, pool_summary). That pointer differs in every process, so two runs of one fold never share it.
SKIP = ("memory_stats", "phase_pools", "pools_at_failure")


def peaks(record, path=""):
    """Every peak of ``record`` as ``{key path: number}``."""
    found = {}
    if isinstance(record, dict):
        for key, value in record.items():
            if key in SKIP:
                continue
            child = f"{path}/{key}" if path else str(key)
            if isinstance(value, (dict, list)):
                found.update(peaks(value, child))
            elif (isinstance(value, (int, float)) and not isinstance(value, bool)
                  and any(PEAK.search(part) for part in child.split("/"))):
                found[child] = value
    elif isinstance(record, list):
        for index, value in enumerate(record):
            found.update(peaks(value, f"{path}/{index}"))
    return found


def main(argv):
    if len(argv) != 3:
        sys.exit("usage: compare_peaks.py LABEL REFERENCE.status.json CANDIDATE.status.json")
    label, ref_path, new_path = argv
    with open(ref_path) as handle:
        ref = json.load(handle)
    with open(new_path) as handle:
        new = json.load(handle)
    a, b = peaks(ref), peaks(new)
    keys = sorted(set(a) | set(b))
    equal = 0
    for key in keys:
        if key in a and key in b and a[key] == b[key]:
            equal += 1
        else:
            print(f"  {label}: {key:55s} {a.get(key, 'missing')} against {b.get(key, 'missing')}")
    print(f"PEAKS {label}: {equal}/{len(keys)} peaks equal; status {ref.get('status')} and {new.get('status')}")


if __name__ == "__main__":
    main(sys.argv[1:])
