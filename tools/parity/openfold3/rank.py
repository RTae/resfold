"""Rank the OpenFold3 port's samples with native OpenFold3 0.4.3's own summary function (stop rule 2).

Native OpenFold3 ranks a query's samples with ``get_confidence_scores(batch, outputs, config)``
(openfold3/core/metrics/aggregate_confidence_ranking.py:112 in 0.4.3), which its runner calls after the forward
(openfold3/projects/of3_all_atom/runner.py:904-909). This script calls it on the batch that the port folded and on
the port's saved outputs (``benchmarks/run/openfold3_model.py``, ``--out``), with the model config of the native
runner built as ``_common.Session`` builds it. It writes ``ranking.json`` with ``tools/port_accuracy/rank.py``
(``write_ranking``): each sample's ``sample_ranking_score`` with its parts, and the per-atom pLDDT that native's writer
puts in the B-factor column (openfold3/core/runners/writer.py:108-131 in 0.4.3)::

    cd <checkout> && OMP_NUM_THREADS=8 /mnt/fuse4_data/tae/venvs/openfold3-p2-0.4.3/bin/python \\
        tools/parity/openfold3/rank.py --batch <batch/<id>.npz> --outputs <port outputs.npz> --out ranking.json

``--check-native <seed folder>`` is the check of stop rule 2: on a native run written with ``write_features`` and
``write_latent_outputs`` (openfold3/core/runners/writer.py:88-89,288-302 in 0.4.3), the function on the run's own
``<query>_seed_<s>_batch.pt`` and ``_latent_output.pt`` must give each sample's ``sample_ranking_score`` of its
``_confidences_aggregated.json`` within ``1e-5``. The folder is the writer's ``<query>/seed_<s>/`` or any folder above
it that holds one batch file, such as the smoke's ``ACC_ROOT/official/7Z1Q/raw/seed-1`` (the writer nests its files
under the output folder, openfold3/core/runners/writer.py:244 in 0.4.3). ``--rebuild`` adds a second leg: the same
check with the atom array rebuilt from the run's one ``inference_query_set.json``, as the port's ranking rebuilds it.

The summary needs the batch's atom array, a Biotite AtomArray that native's featuriser puts in the batch
(openfold3/core/data/framework/single_datasets/inference.py:291-298 in 0.4.3): when any token is protein, its disorder
writes each sample's coordinates into that array (openfold3/core/metrics/rasa.py:492-507 in 0.4.3). The port's
``batch.npz`` cannot hold it (``_common.flatten`` keeps its type name only), so the ranking rebuilds it with native's
own ``InferenceDataset.get_structure_with_ref_mols`` (inference.py:159-196 in 0.4.3) from the converted query that the
batch's meta records, after a check of the query's SHA-256 and with the approved chemical component file pinned. The
rebuilt array must hold the batch's real atoms in the batch's token order.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != Path(__file__).resolve().parent]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from tools.parity.openfold3 import _common  # noqa: E402
from tools.port_accuracy.rank import write_ranking  # noqa: E402

RELEASE = "0.4.3"
PARTS = ("sample_ranking_score", "iptm", "ptm", "disorder", "has_clash")
NATIVE_TOLERANCE = 1e-5
OUTPUT_KEYS = ("atom_positions_predicted", "plddt_logits", "pde_logits", "pae_logits", "distogram_logits")


def with_sample_axis(batch: dict) -> dict:
    """The batch as the runner holds it after the forward: each tensor with a sample axis after the batch axis, as
    ``_common.sample_axis`` adds it. Every other field, such as the batch's list of atom arrays, stays as it is."""
    import torch

    return {key: value.unsqueeze(1) if torch.is_tensor(value) and value.ndim >= 1 else value
            for key, value in batch.items()}


def scores(batch: dict, outputs: dict, config) -> dict[str, np.ndarray]:
    """``get_confidence_scores`` of one query: the parts of each sample and the pLDDT [S, atoms] of the real atoms."""
    atom_arrays = batch.get("atom_array")
    if not atom_arrays or any(atoms is None for atoms in atom_arrays):
        raise ValueError("the batch holds no atom array, which native's disorder reads (rasa.py:492-507 in 0.4.3)")
    import torch
    from openfold3.core.metrics.aggregate_confidence_ranking import get_confidence_scores

    with torch.no_grad():
        found = get_confidence_scores(batch=with_sample_axis(batch), outputs=outputs, config=config)
    samples = outputs["atom_positions_predicted"].shape[1]
    parts = {key: found[key].detach().float().cpu().numpy().reshape(-1) for key in PARTS}
    wrong = {key: value.size for key, value in parts.items() if value.size != samples}
    if wrong:
        raise RuntimeError(f"the summary gave {wrong} values, not one per sample of {samples}")
    real = batch["atom_mask"][0].bool().cpu().numpy()
    plddt = found["plddt"].detach().float().cpu().numpy().reshape(samples, -1)[:, real]
    return {**parts, "atom_plddt": plddt}


def port_inputs(batch_path: Path, outputs_path: Path) -> tuple[dict, dict, dict]:
    """The batch that the port folded, with its batch axis, the port's outputs with a batch axis added, as the
    port's driver drops it (``benchmarks/run/openfold3_model.py:222-226``), and the batch's meta."""
    import torch

    with np.load(batch_path, allow_pickle=False) as data:
        batch = {key: torch.from_numpy(np.array(data[key])) for key in data.files if key != "meta"}
        meta = json.loads(str(data["meta"]))
    with np.load(outputs_path, allow_pickle=False) as data:
        missing = [key for key in OUTPUT_KEYS if key not in data.files]
        if missing:
            raise KeyError(f"{outputs_path} lacks {missing}; the port saves its pair outputs at 1024 tokens or fewer")
        outputs = {key: torch.from_numpy(np.array(data[key]))[None] for key in OUTPUT_KEYS}
    return batch, outputs, meta


def native_config():
    """The model config of the native runner, the object that its predict step passes (runner.py:904-909)."""
    session = _common.Session("rank")
    return session.runner.lightning_module.config, session


def query_of(meta: dict) -> tuple[Path, str]:
    """The converted query that the port's batch records (``tools/parity/openfold3/target_batch.py:95-99``) and the
    batch's query ID, after a check of the query's SHA-256 against its record."""
    from tools.tier2_reference.inputs import sha256

    record = meta.get("converted_input")
    if not record:
        raise ValueError("the batch's meta records no converted input, so its atom array cannot be rebuilt")
    query = Path(record["input_file"])
    if sha256(query) != record["input_sha256"]:
        raise ValueError(f"{query}: SHA-256 differs from the batch's record")
    return query, meta["batch_fields"]["query_id"][0]


def native_atom_array(query_file: Path, query_id: str):
    """The atom array of one query as native's featuriser builds it (inference.py:291-298 in 0.4.3)."""
    from openfold3.core.data.framework.single_datasets.inference import InferenceDataset
    from openfold3.projects.of3_all_atom.config.inference_query_format import InferenceQuerySet

    queries = InferenceQuerySet.from_json(query_file).queries
    if query_id not in queries:
        raise ValueError(f"{query_file} holds the queries {sorted(queries)}, not {query_id}")
    return InferenceDataset.get_structure_with_ref_mols(queries[query_id]).atom_array


def with_atom_array(batch: dict, atom_array, pinned: dict) -> dict:
    """The batch with a rebuilt atom array, after a check that it holds the batch's real atoms in the batch's token
    order and that Biotite read the pinned chemical component file."""
    from tools.bioir_reference.adapter import ccd_in_use

    real = batch["atom_mask"][0].bool().cpu().numpy()
    if len(atom_array) != int(real.sum()):
        raise ValueError(f"the rebuilt atom array holds {len(atom_array)} atoms, not the batch's {int(real.sum())}")
    tokens = batch["atom_to_token_index"][0].cpu().numpy()[real]
    if not np.array_equal(np.asarray(atom_array.token_id), tokens):
        raise ValueError("the rebuilt atom array's token IDs differ from the batch's atom_to_token_index")
    if ccd_in_use() != pinned:
        raise RuntimeError(f"Biotite read another chemical component file: {ccd_in_use()}")
    return {**batch, "atom_array": [atom_array]}


def native_seed_folder(folder: Path) -> tuple[Path, str]:
    """The writer's seed folder under ``folder`` and the prefix of its files, from its one ``*_batch.pt``."""
    found = sorted(Path(folder).rglob("*_batch.pt"))
    if len(found) != 1:
        raise ValueError(f"{folder} holds {len(found)} batch files, not 1: run the smoke with write_features")
    return found[0].parent, found[0].name.removesuffix("_batch.pt")


def check_native(folder: Path, config, pinned: dict | None = None) -> list[dict]:
    """Stop rule 2 on a native seed folder with its batch and latent outputs. With ``pinned``, a second leg ranks the
    same outputs with the atom array rebuilt from the run's one ``inference_query_set.json`` under ``folder``."""
    import torch

    seed_folder, prefix = native_seed_folder(folder)

    def load() -> tuple[dict, dict]:     # disorder writes into the batch's atom array, so each leg loads its own
        batch = torch.load(seed_folder / f"{prefix}_batch.pt", map_location="cpu", weights_only=False)
        outputs = torch.load(seed_folder / f"{prefix}_latent_output.pt", map_location="cpu", weights_only=False)
        return batch, outputs

    legs = {"recomputed": scores(*load(), config)}
    if pinned is not None:
        query_sets = sorted(Path(folder).rglob("inference_query_set.json"))
        if len(query_sets) != 1:
            raise ValueError(f"{folder} holds {len(query_sets)} inference_query_set.json files, not 1")
        batch, outputs = load()
        atom_array = native_atom_array(query_sets[0], batch["query_id"][0])
        legs["rebuilt"] = scores(with_atom_array(batch, atom_array, pinned), outputs, config)
    rows = []
    for path in sorted(seed_folder.glob(f"{prefix}_sample_*_confidences_aggregated.json")):
        sample = int(re.search(r"_sample_(\d+)_confidences", path.name).group(1))
        native = json.loads(path.read_text())["sample_ranking_score"]
        rows.append({"sample": sample, "native": native,
                     **{leg: float(found["sample_ranking_score"][sample - 1]) for leg, found in legs.items()}})
    worst = max(abs(row["native"] - row[leg]) for row in rows for leg in legs)
    if len(rows) != len(legs["recomputed"]["sample_ranking_score"]) or worst > NATIVE_TOLERANCE:
        raise RuntimeError(f"stop rule 2: the summary function differs from the native run's scores by {worst}: {rows}")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--batch", type=Path)
    parser.add_argument("--outputs", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check-native", type=Path, help="a native seed folder with its batch and latent outputs")
    parser.add_argument("--rebuild", action="store_true",
                        help="with --check-native: also rank with the atom array rebuilt from the run's query set")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.check_native is None and None in (args.batch, args.outputs, args.out):
        parser.error("give --batch, --outputs and --out, or --check-native")
    if args.rebuild and args.check_native is None:
        parser.error("--rebuild needs --check-native")
    _common.select(RELEASE)
    from tools.parity.openfold3 import batch as of3_batch

    pinned = of3_batch.pin_approved_ccd()      # before OpenFold3 reads any residue
    config, session = native_config()
    if args.check_native is not None:
        rows = check_native(args.check_native, config, pinned if args.rebuild else None)
        print(f"stop rule 2 holds on {args.check_native}: {rows}", flush=True)
        return 0
    batch, outputs, meta = port_inputs(args.batch, args.outputs)
    query, query_id = query_of(meta)
    batch = with_atom_array(batch, native_atom_array(query, query_id), pinned)
    found = scores(batch, outputs, config)
    samples = [{"sample": i, "ranking_score": found["sample_ranking_score"][i],
                **{key: found[key][i] for key in PARTS[1:]}} for i in range(found["sample_ranking_score"].size)]
    write_ranking(args.out, "openfold3-p2", samples, found["atom_plddt"],
                  function="openfold3/core/metrics/aggregate_confidence_ranking.py:112 (0.4.3)",
                  native_commit=session.source["commit"], batch=str(args.batch), outputs=str(args.outputs),
                  atom_array=f"rebuilt from {query} ({query_id})")
    print(" ".join(f"{sample['ranking_score']:.6f}" for sample in samples), "->", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
