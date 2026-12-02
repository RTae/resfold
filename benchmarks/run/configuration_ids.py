"""Map historical configuration IDs to the offload-list IDs of the same recorded runs.

Only configuration cells change. Labels, source paths, row order and other bytes stay intact.
Unknown old forms and phases without an equivalent offload list are refused.
The explicit exception keeps its old ID because its phases have no equivalent spelling.

See README.md for the check, table and in-place rewrite commands.
"""

import argparse
import csv
import importlib.util
import io
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from src.runtime import offload_list  # noqa: E402  (standard library only)


def _rules(model):
    """``RULES`` of ``src/models/<model>/offload_rules.py``, loaded by path: a model package's ``__init__`` imports
    torch."""
    spec = importlib.util.spec_from_file_location(f"configuration_ids_rules_{model}",
                                                  REPO / "src" / "models" / model / "offload_rules.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RULES


RULES = {prefix: _rules(model)
         for prefix, model in (("", "af3"), ("Boltz2", "boltz2"), ("OF3p2", "openfold3"), ("OpenDDE", "opendde"))}
# The old phases of the whole-run offload, in the order of its old steps 1 to 5 (benchmarks/fuse/ceiling_probe.py:51)
OLD_STEPS = ("diffusion", "confidence", "template", "trunk", "chained")
EVERY = frozenset(OLD_STEPS)
OLD_ID = re.compile(r"^(?:(Boltz2|OF3p2|OpenDDE)-)?S(-recompute)?-(offload-diffusion|offload-whole(?:-phases([a-z.]+))?"
                    r"|sampler-bands)$")
# Any text that starts like an old ID. One that OLD_ID does not decode is refused, not passed.
OLD_FORM = re.compile(r"^(?:(?:Boltz2|OF3p2|OpenDDE)-)?S(?:-recompute)?-(?:offload-(?:diffusion|whole)|sampler-bands)")
PHASE_COLUMNS = ("offload-whole steps", "offload_whole_phases", "offload_phases")
TEMPLATE_COLUMN = "template_output_in_bands"
# Columns that name the run's folder or label as the records do. A "-phases" part there must agree with the map.
CHECK_COLUMNS = ("label", "probe_dir", "summary", "source_file")

F = "benchmarks/figures/data/streamfold/"
# Supplied datasets and package calibration files whose configuration cells use the map.
DATA_FILES = ("benchmarks/figures/data/multigpu-pcie/v_timing_rows.csv", *(F + name for name in (
    "ceiling_probes_a100_records.csv", "ceiling_probes_offload.csv", "ceiling_probes_offload_limits.csv",
    "ceiling_probes_offload_whole.csv", "ceiling_probes_store_offload_whole.csv", "ceiling_probes_triton.csv",
    "every_mode_curves.csv", "every_mode_summary_n2048.csv", "gap_timing_h100.csv",
    "gate11_a100_repeat_acceptance.csv", "gate11_a100_repeat_coverage.csv", "host_logits_ceiling_h100.csv",
    "host_logits_length_h100.csv", "host_logits_time_h100.csv", "memory_configs_n1024_h100.csv",
    "memory_switches_h100.csv", "offload_exposure_h100.csv", "offload_trace_layer_h100.csv",
    "speed_breakdown_h100.csv", "tier1_af3_complex_time_h100.csv", "tier1_ceilings.csv",
    "tier1_headline_check_times_h100.csv", "tier1_memory_fit_h100.csv", "tier1_peak_checks.csv", "tier1_probes.csv",
    "tier1_timing_rows.csv", "tier2_timing_h100.csv", "timing_of_record_a100.csv", "timing_of_record_h100.csv",
    "timing_offload_across_n_h100.csv", "timing_store_offload_whole_h100.csv", "unified_search_h100.csv")))
SRC_FILES = ("src/models/af3/memory_calibration_a100.csv", "src/models/af3/memory_calibration_h100.csv",
             "src/models/af3/memory_model.json")
FILES = DATA_FILES + SRC_FILES
# The rows that keep their old ID, by the cells that name the run. The cancelled probe of the old steps 1 to 3
# (ceiling_probes_offload_whole.csv, job 13922) has no value, and its phases have no spelling in the list (owner
# decision D1 a, 2026-10-31).
EXCEPTIONS = ({"arm": "S-recompute-offload-whole", "job": "13922", "offload-whole steps": "1-3"},)


class Unmapped(ValueError):
    """An old ID that the map cannot give a new ID. The message names the ID and the reason."""


def phases_of(text):
    """The old phases of a phases cell: old steps such as ``1-5`` or ``1``, or phase names joined by commas, spaces
    or dots. None for an empty cell or ``none``."""
    text = (text or "").strip()
    if text in ("", "none"):
        return None
    if re.fullmatch(r"[1-5](?:-[1-5])?", text):
        first, _, last = text.partition("-")
        return frozenset(OLD_STEPS[int(first) - 1:int(last or first)])
    return frozenset(name for name in re.split(r"[ ,.]+", text) if name)


def new_id(old, *, phases=None, options="", prefetch=None):
    """The new ID of the old ID ``old``, for a row whose phases cell is ``phases`` (None without a phases column) and
    whose options cell is ``options``, ``;``-joined as the records write it. ``prefetch`` is the bands that each copy
    loaded ahead, when the run set them. A text that is no old ID passes unchanged.

    Raises :class:`Unmapped` for an old phase set with no spelling, and for a text that starts like an old ID but does
    not decode."""
    base, plus, suffix = old.partition("+")
    match = OLD_ID.match(base)
    if not match:
        if OLD_FORM.match(base):
            raise Unmapped(f"{old!r} starts like an old configuration ID but is none that the map decodes")
        return old
    prefix, recompute, kind, id_phases = match.group(1) or "", match.group(2), match.group(3), match.group(4)
    mode = "recompute" if recompute else "store"
    opts = set((options or "").split(";"))
    items, settings = [], {}
    if kind == "sampler-bands":
        settings["sampler_bands"] = "on"
    elif kind == "offload-diffusion":
        items.append("pair:diffusion")
    else:
        row = phases_of(phases)
        if phases is not None and (phases or "").strip() == "none":
            raise Unmapped(f"{old}: the row's phases column says none, and the ID names the whole-run offload")
        if id_phases and row is not None and row != phases_of(id_phases):
            raise Unmapped(f"{old}: the ID names the phases {sorted(phases_of(id_phases))}, the row {phases!r}")
        chosen = phases_of(id_phases) if id_phases else (row or EVERY)
        if prefix == "OpenDDE":
            chosen = chosen - {"structural"}
        if chosen == EVERY:
            items.append("pair:trunk+diffusion+confidence")
        elif chosen == EVERY - {"chained"}:
            items.append("pair:trunk+diffusion+confidence")
            settings["chain"] = "none"
        elif chosen == {"diffusion", "confidence"}:
            items.append("pair:diffusion+confidence")
        elif chosen == {"diffusion"}:
            settings["sampler_bands"] = "on"
            # AF3's old recompute arm ran the pageable diffusion offload beside the phases (--offload-diffusion)
            if recompute and not prefix:
                items.append("pair:diffusion")
        else:
            raise Unmapped(f"{old}: the old phases {sorted(chosen)} have no spelling in the offload list "
                           "(decision 10 a)")
    if "host_logits=true" in opts:
        items.append("logits:diffusion")
    if "template_output_in_bands=0" in opts:
        settings["template_output"] = "whole"
    if prefetch is not None:
        settings["prefetch"] = prefetch
    try:
        offload = offload_list.parse(",".join(items) or None, RULES[prefix], mode=mode, **settings)
    except offload_list.OffloadError as error:
        raise Unmapped(f"{old} (phases {phases!r}, options {options!r}): {error}") from None
    return offload_list.run_id(prefix, mode, offload) + plus + suffix


def columns(fieldnames):
    """``(configuration, phases, options, template)``: the names of a data file's configuration column and of its
    qualifier columns, each None when the file lacks it."""
    names = list(fieldnames)
    configuration = next((name for name in ("arm", "configuration") if name in names), None)
    phases = next((name for name in PHASE_COLUMNS if name in names), None)
    return (configuration, phases, "options" if "options" in names else None,
            TEMPLATE_COLUMN if TEMPLATE_COLUMN in names else None)


def is_exception(row):
    """True when ``row`` is one of :data:`EXCEPTIONS`, which keep their old ID."""
    return any(all(str(row.get(name, "")) == value for name, value in kept.items()) for kept in EXCEPTIONS)


def _label_phases(text):
    match = re.search(r"-phases([a-z.]+?)(?:-|$|/|_)", text or "")
    return phases_of(match.group(1)) if match else None


def _text(value):
    """A cell as a data file writes it: None is empty, and a list or tuple joins with commas."""
    if value is None:
        return ""
    return ",".join(map(str, value)) if isinstance(value, (list, tuple)) else str(value)


def map_row(row):
    """A copy of ``row``, a dict of one data file's row, with its configuration column given its new ID. The phases,
    options and template columns qualify the old ID. A row of :data:`EXCEPTIONS` keeps its old ID.

    Raises :class:`Unmapped` for an old ID with no new ID, and when a label or folder column names other phases than
    the map read."""
    configuration, phases, options, template = columns(row)
    if configuration is None or not isinstance(row[configuration], str):
        return dict(row)
    old = row[configuration]
    opts = _text(row[options]) if options else ""
    if template and _text(row[template]) == "False" and "template_output_in_bands=0" not in opts:
        opts += ";template_output_in_bands=0"
    try:
        new = new_id(old, phases=_text(row[phases]) if phases else None, options=opts)
    except Unmapped:
        if is_exception(row):
            return dict(row)
        raise
    match = OLD_ID.match(old.partition("+")[0])
    if new != old and match.group(3).startswith("offload-whole"):
        read = phases_of(match.group(4)) or (phases_of(_text(row[phases])) if phases else None) or EVERY
        for name in CHECK_COLUMNS:
            said = _label_phases(_text(row.get(name)))
            if said is not None and said != read and not (said == {"diffusion"} and "samplerbands" in new):
                raise Unmapped(f"{old}: the column {name} names the phases {sorted(said)}, the map read {sorted(read)}")
    return {**row, configuration: new}


def map_rows(rows):
    """:func:`map_row` of each of ``rows``, for a collector to call before it writes or merges its rows."""
    return [map_row(row) for row in rows]


# ---- the files ------------------------------------------------------------------------------------------------------

_ARM_FIELD = re.compile(r'("arm": ")([^"]+)(")')


def _rewrite_json(raw):
    """The text of memory_model.json with each ``"arm"`` field mapped, and the number of fields changed. Every byte
    outside the fields stays, and the JSON parses equal apart from them."""
    changed = 0

    def swap(match):
        nonlocal changed
        new = new_id(match.group(2))
        changed += new != match.group(2)
        return match.group(1) + new + match.group(3)

    text = _ARM_FIELD.sub(swap, raw)
    before, after = _ARM_FIELD.split(raw), _ARM_FIELD.split(text)
    outside = len(before) == len(after) and all(a == b for i, (a, b) in enumerate(zip(before, after)) if i % 4 != 2)

    def strip(value):
        if isinstance(value, dict):
            return {k: None if k == "arm" else strip(v) for k, v in value.items()}
        return [strip(v) for v in value] if isinstance(value, list) else value

    if not outside or strip(json.loads(raw)) != strip(json.loads(text)):
        raise ValueError("the map would change bytes outside the arm fields")
    return text, changed


def _rewrite_csv(raw):
    """The text of a CSV file with its configuration column mapped, and the number of cells changed. The file must
    round-trip through the csv module to its own bytes, and every byte outside the changed cells stays."""
    term = "\r\n" if "\r\n" in raw else "\n"
    rows = list(csv.reader(io.StringIO(raw, newline="")))

    def render(table):
        out = io.StringIO(newline="")
        csv.writer(out, lineterminator=term).writerows(table)
        return out.getvalue()

    if render(rows) != raw:
        raise ValueError("the file does not round-trip through the csv module, so a rewrite would change its bytes")
    head = rows[0]
    configuration = columns(head)[0]
    if configuration is None:
        return raw, 0
    index = head.index(configuration)
    mapped, changed = [head], 0
    for line, cells in enumerate(rows[1:], start=2):
        try:
            new = map_row(dict(zip(head, cells)))[configuration]
        except Unmapped as error:
            raise Unmapped(f"line {line}: {error}") from None
        changed += new != cells[index]
        mapped.append([*cells[:index], new, *cells[index + 1:]])
    text = render(mapped)
    restored = [[*new_cells[:index], old_cells[index], *new_cells[index + 1:]] for old_cells, new_cells in
                zip(rows, mapped)]
    if render(restored) != raw:
        raise ValueError("the map would change bytes outside the configuration column")
    return text, changed


def read(path):
    """The text of ``path`` with its line ends as they are."""
    with open(path, newline="") as fh:
        return fh.read()


def rewrite_text(path, raw):
    """``(new text, cells changed)`` of the data file ``path`` whose text is ``raw``."""
    return _rewrite_json(raw) if Path(path).suffix == ".json" else _rewrite_csv(raw)


def old_cells(path):
    """``[(line, ID)]``: each configuration cell of the data file ``path`` that holds an old ID, outside
    :data:`EXCEPTIONS`. Line 1 is the header; a JSON file gives the line of each ``"arm"`` field."""
    raw = read(path)
    if Path(path).suffix == ".json":
        return [(raw.count("\n", 0, m.start()) + 1, m.group(2)) for m in _ARM_FIELD.finditer(raw)
                if OLD_FORM.match(m.group(2))]
    reader = csv.DictReader(io.StringIO(raw, newline=""))
    configuration = columns(reader.fieldnames or ())[0]
    if configuration is None:
        return []
    return [(line, row[configuration]) for line, row in enumerate(reader, start=2)
            if OLD_FORM.match(row[configuration] or "") and not is_exception(row)]


# ---- the reference table ----------------------------------------------------------------------------------------------

# Each row of the table: the old ID, what the row also holds, and the keywords of new_id. None marks the exception.
TABLE = (
    ("S-offload-diffusion", "", {}),
    ("S-recompute-offload-diffusion", "", {}),
    ("S-offload-whole", "all five old steps, or no steps named", {}),
    ("S-offload-whole", "the old steps 1 and 2", {"phases": "diffusion,confidence"}),
    ("S-offload-whole", "the host logits", {"options": "host_logits=true"}),
    ("S-offload-whole-phasesdiffusion.confidence", "", {}),
    ("S-offload-whole-phasesdiffusion.confidence.template.trunk", "", {}),
    ("S-offload-whole-phasesdiffusion.confidence.template.trunk", "the host logits", {"options": "host_logits=true"}),
    ("S-recompute-offload-whole", "all five old steps, or no steps named", {}),
    ("S-recompute-offload-whole", "the template output product whole", {"options": "template_output_in_bands=0"}),
    ("S-recompute-offload-whole", "the old step 1", {"phases": "1"}),
    ("S-recompute-offload-whole", "the old steps 1 and 2", {"phases": "1-2"}),
    ("S-recompute-offload-whole", "the old steps 1 to 3, a cancelled probe", None),
    ("S-recompute-offload-whole-phasesdiffusion.confidence", "", {}),
    ("S-recompute-offload-whole-phasesdiffusion.confidence.template.trunk", "", {}),
    ("S-recompute-sampler-bands", "", {}),
    *((f"{port}-S-offload-whole", "", {}) for port in ("Boltz2", "OF3p2", "OpenDDE")),
    *((f"{port}-S-recompute-offload-whole", "", {}) for port in ("Boltz2", "OF3p2", "OpenDDE")),
    ("Boltz2-S-offload-whole-phasesdiffusion.confidence", "", {}),
    ("OF3p2-S-offload-whole-phasesdiffusion.confidence", "", {}),
    ("OpenDDE-S-offload-whole-phasesstructural.diffusion.confidence", "", {}),
)


def table():
    """The old-to-new mapping, one Markdown line per row of :data:`TABLE`."""
    lines = ["| old ID in the records | the row also holds | new ID |", "|---|---|---|"]
    for old, holds, keywords in TABLE:
        new = "none: the row keeps its old ID" if keywords is None else f"`{new_id(old, **keywords)}`"
        lines.append(f"| `{old}` | {holds or '-'} | {new} |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("rewrite", "check", "table"))
    parser.add_argument("files", nargs="*", help="data files, relative to --root (default: the files of FILES)")
    parser.add_argument("--root", type=Path, default=REPO, help="the tree of the files (default: this checkout)")
    args = parser.parse_args(argv)
    if args.command == "table":
        print(table())
        return 0
    paths = [args.root / name for name in (args.files or FILES)]
    if args.command == "check":
        found = [f"{path}:{line}: {old}" for path in paths for line, old in old_cells(path)]
        print("\n".join(found) or f"no old configuration ID in {len(paths)} files")
        return 1 if found else 0
    written, total = [], 0
    for path in paths:   # every file passes before any is written
        raw = read(path)
        try:
            text, changed = rewrite_text(path, raw)
        except ValueError as error:
            raise SystemExit(f"{path}: {error}") from None
        written.append((path, text, changed))
        total += changed
    for path, text, changed in written:
        if changed:
            path.write_text(text, newline="")
        print(f"{changed:5d}  {path}")
    print(f"{total:5d}  in {len(written)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
