"""Write scoring target lists from the frozen CSV, ordered by descending token count and ID.

Use inline-MSA fold inputs, with the fixed 7SUC input. The A100 list keeps targets at or
below A100_MAX_TOKENS; larger targets go to the H100 list. Never overwrite different content.
Cluster bases, preparation and checksum workflow: benchmarks/accuracy/README.md.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

CSV = Path(__file__).resolve().parents[2] / "benchmarks/figures/data/streamfold/bench_v2_targets.csv"
A100_MAX_TOKENS = 2048  # the largest A100 bucket. The 2560-token bucket goes to the H100 (owner, 2026-10-09)
CHECK_IDS = ("9LAY", "9RVY", "7SUC")
BASES = {"fuse": "/mnt/fuse4_data/tae", "ja": "/home/tae/sf_data/accuracy_t3"}
FIXED = {"7SUC": "complexes/7suc/7suc.json"}


def read_targets(path: Path = CSV) -> list[dict]:
    """The CSV's rows, from the most tokens to the fewest, then by ID."""
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    return sorted(rows, key=lambda r: (-int(r["tokens"]), r["pdb_id"]))


def line(row: dict, base: str) -> str:
    pid = row["pdb_id"]
    targets, ladder = "bench_v2/targets", "bench_v2/tier1_inputs_20261002"
    if base == BASES["fuse"]:
        targets, ladder = "inputs/real/targets", "inputs/synthetic/ladder-20261002"
    fold_input = f"{ladder}/{FIXED[pid]}" if pid in FIXED else f"{targets}/fold_inputs_msa_v3/{pid.lower()}.json"
    return f"{pid}\t{base}/{fold_input}\t{base}/{targets}/{row['structure']}\n"


def lists(cluster: str, base: str, rows: list[dict]) -> dict[str, list[str]]:
    a100 = [line(r, base) for r in rows if int(r["tokens"]) <= A100_MAX_TOKENS]
    if cluster == "ja":
        return {"targets_a100.tsv": a100}
    every = [line(r, base) for r in rows]
    check = [x for x in every if x.split("\t", 1)[0] in CHECK_IDS]
    return {"targets_fuse.tsv": every, "targets_a100.tsv": a100,
            "targets_h100.tsv": [line(r, base) for r in rows if int(r["tokens"]) > A100_MAX_TOKENS],
            "targets_check.tsv": check}


def write(out_dir: Path, files: dict[str, list[str]]) -> int:
    texts = {name: "".join(lines) for name, lines in files.items()}
    clash = [name for name, text in texts.items()
             if (out_dir / name).exists() and (out_dir / name).read_text() != text]
    if clash:
        print(f"FAIL: {', '.join(clash)} in {out_dir} hold other content; nothing written", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        (out_dir / name).write_text(text)
        print(f"{out_dir / name}: {len(files[name])} targets")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cluster", choices=sorted(BASES), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--base", help="the data root (default: the cluster's; fuse uses inputs/, other roots bench_v2/)")
    args = parser.parse_args(argv)
    base = (args.base or BASES[args.cluster]).rstrip("/")
    return write(args.out_dir, lists(args.cluster, base, read_targets()))


if __name__ == "__main__":
    sys.exit(main())
