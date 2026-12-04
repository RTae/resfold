"""Compare saved arrays by dtype, shape and bytes, with a largest absolute difference.

Matching NaN positions affect the numerical difference count, not the byte-identity test.
Print a SUMMARY and optionally append per-array CSV rows.
Invocation and identity claims: benchmarks/accuracy/README-bits.md.
"""

import csv
import math
import os
import sys

import numpy as np

POSITIONS = "diffusion_samples/atom_positions"
CSV_FIELDS = ["label", "reference", "candidate", "array", "status", "differing", "total", "max_abs_diff",
              "ref_scale"]


def compare(ref_path, new_path):
    """One row per array of either file, the count of bit-identical arrays and the array with the largest difference."""
    a, b = np.load(ref_path), np.load(new_path)
    keys = sorted(set(a.files) | set(b.files))
    rows, identical, worst, worst_key = [], 0, 0.0, None
    for k in keys:
        if k not in a.files or k not in b.files:
            rows.append(dict(array=k, status="missing", differing=None, total=None, max_abs_diff=None,
                             ref_scale=None))
            continue
        x, y = a[k], b[k]
        if x.dtype != y.dtype or x.shape != y.shape:
            rows.append(dict(array=k, status=f"dtype_or_shape {x.dtype}{x.shape} vs {y.dtype}{y.shape}",
                             differing=None, total=x.size, max_abs_diff=None, ref_scale=None))
            continue
        if x.tobytes() == y.tobytes():
            identical += 1
            rows.append(dict(array=k, status="identical", differing=0, total=x.size, max_abs_diff=0.0,
                             ref_scale=None))
            continue
        xf, yf = x.astype(np.float64), y.astype(np.float64)
        both_nan = np.isnan(xf) & np.isnan(yf)
        differing = int(np.count_nonzero(~((xf == yf) | both_nan)))
        d = np.abs(xf - yf)
        d[both_nan] = 0.0
        nan_mismatch = int(np.count_nonzero(np.isnan(xf) != np.isnan(yf)))
        finite_d = d[~np.isnan(d)]
        max_d = float(finite_d.max()) if finite_d.size else (float("nan") if nan_mismatch else 0.0)
        finite_x = xf[~np.isnan(xf)]
        scale = float(np.max(np.abs(finite_x))) if finite_x.size else (float("nan") if np.isnan(xf).any() else 0.0)
        status = "differs" + (f" ({nan_mismatch} NaN mismatches)" if nan_mismatch else "")
        rows.append(dict(array=k, status=status, differing=differing, total=x.size, max_abs_diff=max_d,
                         ref_scale=scale))
        if worst_key is None or (math.isnan(max_d) and not math.isnan(worst)) or (
                not math.isnan(worst) and max_d > worst):
            worst, worst_key = max_d, k
    return keys, rows, identical, worst, worst_key


def main(argv):
    if len(argv) not in (3, 4):
        sys.exit("usage: compare_outputs.py LABEL REFERENCE.npz CANDIDATE.npz [CSV]")
    label, ref_path, new_path = argv[:3]
    csv_path = argv[3] if len(argv) > 3 else None
    keys, rows, identical, worst, worst_key = compare(ref_path, new_path)
    for r in rows:
        if r["status"].startswith("differs"):
            nan_note = " " + r["status"] if r["status"] != "differs" else ""
            print(f"  {label}: {r['array']:55s} {r['differing']:>10d}/{r['total']:<10d} differ, max abs diff "
                  f"{r['max_abs_diff']:.3e} (reference max abs {r['ref_scale']:.3e}){nan_note}")
    pos = next((r for r in rows if r["array"] == POSITIONS), None)
    pos_d = pos["max_abs_diff"] if pos else None
    print(f"SUMMARY {label}: {identical}/{len(keys)} arrays bit identical; "
          + (f"largest max abs diff {worst:.3e} in {worst_key}; " if worst_key else "")
          + (f"atom positions max abs diff {pos_d:.3e}" if pos_d is not None else "atom positions missing"))
    if csv_path:
        new = not os.path.exists(csv_path)
        with open(csv_path, "a", newline="") as handle:
            w = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            if new:
                w.writeheader()
            for r in rows:
                w.writerow(dict(label=label, reference=os.path.basename(ref_path),
                                candidate=os.path.basename(new_path), **r))


if __name__ == "__main__":
    main(sys.argv[1:])
