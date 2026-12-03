"""Shared record I/O, revision helper, and schema constants for accuracy verification tools."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import torch

__all__ = [
    "CAPTURED",
    "DEFINITIONS",
    "DUMP_INPUTS",
    "MAXIMA",
    "NODES",
    "REPO",
    "SCOPES",
    "UPDATE_STATS",
    "axes",
    "bf16_bits",
    "bf16_from_bits",
    "commit",
    "read_record",
    "write_record",
]

REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

SCOPES = ("starting", "ending", "layer")
NODES = ("starting", "ending")
MAXIMA = ("running", "final", "running_chunk")
UPDATE_STATS = ("update_sq", "grid_sq", "elements", "under_half_bf16_step")
DUMP_INPUTS = ("q", "k", "v")
CAPTURED = ("q", "k", "v", "bias")


def commit() -> str:
    """Return a short git description of ``REPO``, or ``'unknown'`` when git is unavailable."""
    try:
        return subprocess.run(
            ["git", "-C", str(REPO), "describe", "--always", "--dirty", "--abbrev=7"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def bf16_bits(t: torch.Tensor) -> np.ndarray:
    """The bits of a BF16 tensor as an int16 numpy array."""
    if t.dtype != torch.bfloat16:
        raise ValueError(f"the dump keeps the node's BF16 inputs, got {t.dtype}")
    return t.contiguous().view(torch.int16).numpy()


def bf16_from_bits(bits) -> torch.Tensor:
    """The BF16 tensor of :func:`bf16_bits`'s int16 array."""
    return torch.from_numpy(np.ascontiguousarray(bits, dtype=np.int16)).view(torch.bfloat16)


def axes() -> dict:
    """The axes of each array of the records, as the JSON of a record names them."""
    tile = ["pass", "layer", "scope", "stat", "row_tile", "column_tile"]
    margin_tile = ["pass", "layer", "node", "row_tile", "query_tile"]
    by_t = ["pass", "layer", "node", "maximum", "t", "row_tile", "query_tile"]
    return dict(
        update=dict(
            tiles=tile,
            tokens=["pass", "layer", "scope", "side", "stat", "token"],
            present=["pass", "layer", "scope"],
            scopes=list(SCOPES),
            stats=list(UPDATE_STATS),
            sides=["row", "column"],
        ),
        margins=dict(
            scores=margin_tile,
            softmaxes=margin_tile,
            chunks=margin_tile,
            above=by_t,
            mass=by_t,
            chunks_above=by_t,
            x_hist=["pass", "layer", "node", "maximum", "t", "bin"],
            w_hist=["pass", "layer", "node", "maximum", "t", "bin"],
            present=["pass", "layer", "node"],
            nodes=list(NODES),
            maxima=list(MAXIMA),
        ),
        dump=dict(
            **{name: ["pass", "layer", "node", "row", "head", "token", "channel"] for name in DUMP_INPUTS},
            **{f"{name}_float32": ["pass", "layer", "node", "row", "head", "token", "channel"] for name in DUMP_INPUTS},
            bias=["pass", "layer", "node", "head", "query", "key"],
            bias_float32=["pass", "layer", "node", "head", "query", "key"],
            float32_mismatches=["pass", "layer", "node", "input"],
            float32_finer=["pass", "layer", "node", "input"],
            inputs=list(CAPTURED),
            key_mask=["pass", "layer", "node", "row", "key"],
            seq_mask=["token"],
            rows=["node", "row"],
            rerun_max_abs_diff=["pass", "layer", "node"],
            present=["pass", "layer", "node"],
            nodes=list(NODES),
        ),
    )


DEFINITIONS = dict(
    update="after - before in float32 from the two BF16 grids, over the valid pairs; scope layer is the whole block",
    under_half_bf16_step="elements whose |after - before| is below half the BF16 step of before: the in-place BF16 "
                         "add rounded the update away, so the stored change is zero",
    token_margins="the sums of each token's row (side row) and column (side column) of the grid",
    margin="m - s in natural-log units; m is the maximum of the key tiles of running_max_keys keys before the "
           "score's own tile (running; none for the first tile), the final maximum (final, the bound), or the maximum "
           "of the key chunks of running_chunk_max_keys keys before the score's own chunk (running_chunk)",
    chunk="chunk_queries consecutive queries by the chunk_keys keys of one key chunk, in one sampled row and one head, "
          "aligned at multiples of both from index 0; the sampled rows hold all their queries, so no rows are "
          "regrouped; a chunk with no valid score does not count",
    x="scores with a margin above t over the valid scores",
    w="the softmax mass of those scores over the softmaxes",
    c="chunks wholly above t over the chunks",
    rows="each sampled row is a grid row (a column for the ending node), "
    "drawn by sample_rows from a CPU generator seeded with row_seed(name, pass, layer, node)",
    dump="the inputs of the production node's flash step for the dump's sampled rows, copied from each band's call: "
         "q, k and v [R, H, N, D] as the kernel reads them (q not scaled), the bias [H, N, N] and the rows' key mask, "
         "in BF16 bits as int16; seq_mask marks the valid tokens of the bucket",
    dump_rows="the dump's rows of a node are drawn once for the fold by sample_rows with row_seed(name, first dump "
              "pass, first dump layer, node), so every pass and layer of the dump reads the same rows",
    rerun_max_abs_diff="the largest difference between the flash step run again on the dumped inputs and the node's "
                       "own output of the same rows",
    float32_capture="q, k, v and the bias of the dump in float32 (<input>_float32): the node's projection calls run "
                    "again on the same input, scales and weights with a float32 output, so the Triton kernel drops "
                    "only its last rounding to BF16; the PyTorch backend rounds before it writes, so there the "
                    "capture is a plain upcast",
    float32_mismatches="the elements of each input's capture whose rounding to BF16 is not the dumped bits",
    float32_finer="the elements of each input's capture that differ from the dumped BF16 value; 0 for a plain upcast",
    dump_float32_cells="each cell's float32_mismatches summed over q, k, v and the bias, and its smallest "
                       "float32_finer; dump_float32_mismatches sums them over the cells, and dump_float32_finer_min "
                       "takes the smallest",
)


def write_record(folder, name, meta, arrays):
    """``<name>_<record>.npz`` for each record of ``arrays`` and ``<name>_record.json`` with ``meta``."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for record, data in arrays.items():
        path = folder / f"{name}_{record}.npz"
        tmp = folder / f"{name}_{record}.tmp.npz"
        (np.savez if record == "dump" else np.savez_compressed)(tmp, **data)
        tmp.replace(path)
        files[record] = path.name
    entry = dict(meta, files=files, axes=axes(), definitions=DEFINITIONS)
    tmp = folder / f"{name}_record.json.tmp"
    tmp.write_text(json.dumps(entry, indent=2) + "\n")
    tmp.replace(folder / f"{name}_record.json")
    return entry


def read_record(path):
    """The JSON of a record and ``{record: {array: numpy}}`` of its files."""
    path = Path(path)
    entry = json.loads(path.read_text())
    arrays = {}
    for record, name in entry.get("files", {}).items():
        with np.load(path.parent / name) as data:
            arrays[record] = {key: data[key] for key in data.files}
    return entry, arrays
