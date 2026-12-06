#!/usr/bin/env python3
"""Read card settings from the cluster README and print a row or an sbatch prefix."""

import argparse
import os
import re
from pathlib import Path

TABLE = Path(__file__).resolve().parent / "README.md"
COLUMNS = ("node", "card", "bus", "gres", "guard_buses", "guard_tries", "numa", "roles", "max_mem")
PARTITION = "Star"
PARTITIONS = {"octave": "a100 -A a100"}
_BUS = re.compile(r"(?:([0-9A-F]+):)?([0-9A-F]{2}:[0-9A-F]{2}\.[0-7])")
_SIZE = re.compile(r"([0-9]+)([KMGT]?)", re.IGNORECASE)
_KIB = {"K": 1, "M": 1024, "G": 1024 ** 2, "T": 1024 ** 3}


class TableError(ValueError):
    """A table, or its row of a card, that card_guard.sh refuses."""


def _table_lines(table):
    """The tab-separated fields in the document's one complete tsv block."""
    lines = []
    opened = closed = False
    for line in Path(table).read_text().split("\n"):
        if line == "```tsv":
            if opened:
                raise TableError(f"{table} must contain exactly one complete tsv fence.")
            opened = True
        elif line == "```" and opened and not closed:
            closed = True
        elif opened and not closed and line and not line.startswith("#"):
            lines.append(line.split("\t"))
    if not opened or not closed:
        raise TableError(f"{table} must contain exactly one complete tsv fence.")
    return lines


def bus_key(text):
    """The PCI bus TEXT in the form of the guard's _sfcg_key (card_guard.sh:48-59), DOMAIN:BB:DD.F in capitals with
    no leading zeros in the domain, or None when TEXT is not a PCI bus."""
    match = _BUS.fullmatch(re.sub("[ \t]", "", text).upper())
    if match is None:
        return None
    return f"{(match[1] or '0').lstrip('0') or '0'}:{match[2]}"


def kib(size):
    """The Slurm --mem SIZE in KiB, or None when SIZE is not a size."""
    match = _SIZE.fullmatch(size)
    return None if match is None else int(match[1]) * _KIB[(match[2] or "M").upper()]


def guard_buses(row):
    """The buses that the guard allows for ROW, in the order of the table. Spaces separate them."""
    return [bus for bus in row["guard_buses"].split(" ") if bus]


def candidate_buses(row):
    """The candidate buses that ROW selects from, in priority order. Spaces separate them."""
    return [bus for bus in row["bus"].split(" ") if bus]


def _table_path(table):
    return Path(table if table is not None else os.environ.get("SF_NODE_CARDS") or TABLE)


def read_row(node, card, table=None):
    """The row of NODE and CARD in TABLE, as a dict of its columns. Raises TableError where card_guard.sh stops."""
    # The first line that is not a comment names the columns. Only tabs separate fields, as in the guard's awk.
    table = _table_path(table)
    lines = _table_lines(table)
    if lines and " ".join(lines[0]) != " ".join(COLUMNS):
        raise TableError(f"the column names of {table} are \"{' '.join(lines[0])}\", not \"{' '.join(COLUMNS)}\"")
    rows = lines[1:]
    found = [fields for fields in rows if fields[:2] == [node, card]]
    names = f"SF_NODE={node} SF_CARD={card}"
    if not found:
        raise TableError(f"{table} has no row for {names}. Its rows: {', '.join(' '.join(f[:2]) for f in rows)}.")
    if len(found) > 1:
        raise TableError(f"{table} has {len(found)} rows for {names}.")
    [fields] = found
    where = f"the row of {names} in {table}"
    if len(fields) != len(COLUMNS):
        raise TableError(f"{where} has {len(fields)} fields, not {len(COLUMNS)}.")
    if "" in fields:
        raise TableError(f"{where} has an empty field.")
    row = dict(zip(COLUMNS, fields))
    candidates = candidate_buses(row)
    candidate_keys = [bus_key(bus) for bus in candidates]
    if not candidates or None in candidate_keys:
        raise TableError(f"{where} has the bus {row['bus']!r}, not a PCI bus such as 27:00.0")
    if not re.fullmatch("[0-9]+", row["guard_tries"]) or int(row["guard_tries"]) < 1:
        raise TableError(f"{where} has guard_tries {row['guard_tries']!r}, not a whole number of 1 or more")
    keys = [bus_key(bus) for bus in guard_buses(row)]
    if None in keys:
        raise TableError(f"{where} has guard_buses {row['guard_buses']!r}, which holds a word that is not a PCI bus")
    if any(key not in keys for key in candidate_keys):
        raise TableError(f"{where} has the bus {row['bus']}, which is not among its guard_buses "
                         f"{row['guard_buses']!r}")
    if not kib(row["max_mem"]):
        raise TableError(f"{where} has max_mem {row['max_mem']!r}, not a size such as 250G")
    return row


def rows_of_bus(node, bus, table=None):
    """The rows of NODE in TABLE whose bus list matches BUS, as dicts of their columns. BUS may be nvidia-smi's long form,
    such as 00000000:27:00.0, so a row matches when its short bus ends BUS in any case. A line that stops before the
    column roles counts as no row."""
    table = _table_path(table)
    lines = _table_lines(table)
    return [dict(zip(COLUMNS, fields)) for fields in lines[1:] if len(fields) > COLUMNS.index("roles")
            and fields[0] == node and any(bus.upper().endswith(b.upper()) for b in fields[2].split(" ") if b)]


def head(node, card, mem, table=None):
    """The head of a job line for the card of NODE and CARD with --mem=MEM: sbatch, its options from the row,
    --open-mode=append, and one --export that names the row to the guard. Raises ValueError for a MEM above the row's
    max_mem."""
    table = _table_path(table)
    row = read_row(node, card, table)
    want = kib(mem)
    if want is None:
        raise ValueError(f"--mem {mem!r} is not a size such as 160G")
    if want == 0:
        raise ValueError(f"--mem={mem} asks for all the memory of {node}. Give a size up to its max_mem, "
                         f"{row['max_mem']}.")
    if want > kib(row["max_mem"]):
        raise ValueError(f"--mem={mem} is above {row['max_mem']}, the max_mem of SF_NODE={node} SF_CARD={card} "
                         f"in {table}")
    return (f"sbatch -p {PARTITIONS.get(row['node'], PARTITION)} --nodelist={row['node']} --gres={row['gres']} "
            f"--mem={mem} --open-mode=append "
            f"--export=ALL,SF_NODE={row['node']},SF_CARD={row['card']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = ap.add_subparsers(dest="action", required=True)
    put = actions.add_parser("head", help="print the head of a job line for one card")
    put.add_argument("--node", required=True, help="the node of the row, such as fuse2")
    put.add_argument("--card", required=True, help="the card of the row, such as h100")
    put.add_argument("--mem", required=True, help="sbatch's --mem, at most the row's max_mem")
    put.add_argument("--table", type=Path, help="Markdown table (default: SF_NODE_CARDS or README.md)")
    show = actions.add_parser("row", help="print the columns of one card as NAME=VALUE lines")
    show.add_argument("--node", required=True, help="the node of the row, such as octave")
    show.add_argument("--card", required=True, help="the card of the row, such as a100")
    show.add_argument("--table", type=Path, help="Markdown table (default: SF_NODE_CARDS or README.md)")
    args = ap.parse_args(argv)
    try:
        if args.action == "row":
            line = "\n".join(f"{name}={value}" for name, value in read_row(args.node, args.card, args.table).items())
        else:
            line = head(args.node, args.card, args.mem, args.table)
    except (OSError, ValueError) as error:
        (show if args.action == "row" else put).error(str(error))
    print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
