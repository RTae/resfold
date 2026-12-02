"""The batch checks of the port accuracy test: a featurised batch must match its converted input (stop rule 7).

Each native featuriser writes the batch that the port folds (``tools/parity/<program>/target_batch.py``). The batch's
token count must equal the count that the program's token rule gives from the input (``expected_tokens``), its chain
count the input's, and the alignment rows of each protein chain the rows that the program keeps of its entity's A3M
file. The batch scripts compute the facts in the native
environment, and this module compares them. It needs NumPy only, and only in ``rows_per_chain``.

The depth rule of each program is a constant here, read from the native code. The CPU dry run over the 30 targets
(stop rule 1) confirms the rules, and a refusal names the expected and the found rows. The rows of each entity come
from the converter's record (``tools/port_accuracy/convert.py``, ``write_program``): all rows, and the rows without
repeats by Boltz-2's key and by OpenDDE's key, as the programs drop repeats by different keys.
"""

# The rows of one entity that reach the batch: min(the record's field, cap) + extra. Each field counts the query row.
DEPTH = {
    # --max_msa_seqs 8192 (benchmarks-models/boltz2/src/boltz/main.py:672) caps the rows that parse_a3m keeps after
    # it drops repeats by the row without gaps in capitals, the query row first
    # (benchmarks-models/boltz2/src/boltz/data/parse/a3m.py:57-61). With no taxonomy no row pairs, so each chain keeps
    # its entity's rows.
    "boltz2": {"field": "msa_rows_unique_boltz2", "cap": 8192, "extra": 0},
    # OpenFold3 0.4.3 keeps every row of the colabfold_main file: its A3M parser drops no repeat, and the main rows
    # lose only the rows of the paired alignment, which is off. The main rows stop at max_rows - 1 = 16383 under the
    # pipeline's own query row (the native OpenFold3 0.4.3 environment: create_main in core/data/pipelines/
    # sample_processing/msa.py, n_rows_main_msa_lim, and max_rows 16384 of dataset_config_components.py). So a file of
    # one row gives 2 (tools/parity/openfold3/bench_batch.py:13-14,35).
    "openfold3-p2": {"field": "msa_rows", "cap": 16383, "extra": 1},
    # OpenDDE drops a repeat by the row without its lower-case insertions, gaps kept
    # (benchmarks-models/opendde/opendde/data/msa/msa_featurizer.py:75-84 and
    # benchmarks-models/opendde/opendde/data/msa/msa_utils.py:137-144,162-174). An empty paired alignment still holds
    # the query row (msa_utils.py:143, msa_featurizer.py:85-94), which stacks on top of the unpaired rows
    # (msa_featurizer.py:201-203), and max_msa_size 16384 caps both (msa_featurizer.py:44,145). With two protein
    # sequences or more the chains pair (msa_featurizer.py:66,125-129): the paired block keeps the query row
    # (msa_utils.py:351) and the unpaired rows lose the file's query row as a repeat of it (msa_utils.py:382-396).
    # The parity batches on fuse hold 16 rows for a file of 15 rows without repeats and 9 for 8, both of one sequence.
    "opendde": {"field": "msa_rows_unique_opendde", "cap": 16383, "extra": 1, "pairing_drops_query": True},
}


# The heavy atoms of each standard amino acid as a free component of the CCD, the leaving OXT included: the targets
# CSV gives a ligand one token for each (benchmarks/targets/select_targets.py:33-37).
AMINO_ACID_ATOMS = {"ALA": 6, "ARG": 12, "ASN": 9, "ASP": 9, "CYS": 7, "GLN": 10, "GLU": 10, "GLY": 5, "HIS": 11,
                    "ILE": 9, "LEU": 9, "LYS": 10, "MET": 9, "PHE": 12, "PRO": 8, "SER": 7, "THR": 8, "TRP": 15,
                    "TYR": 13, "VAL": 8}
# The nucleotides and unknown residues that OpenDDE's tokeniser takes as standard residues
# (benchmarks-models/opendde/opendde/data/constants.py:302). No rule here counts such a ligand.
OTHER_STANDARD_RESIDUES = {"UNK", "A", "G", "C", "U", "N", "DA", "DG", "DC", "DT", "DN"}


def expected_tokens(program, record):
    """The token counts that ``program`` may give a converted input, as a sorted list.

    The targets CSV counts the tokens the AF3 way: one for each standard residue, and one for each heavy atom of a
    ligand or a modified residue, with the heavy atoms of the CCD before any leaving atom goes
    (benchmarks/targets/select_targets.py:33-37).
    """
    tokens = record["tokens"]
    polymers = [entity for entity in record["entities"] if entity["kind"] in ("protein", "dna", "rna")]
    if program == "boltz2":
        # Boltz-2 gives a modified residue one token and a ligand one token per heavy atom
        # (benchmarks-models/boltz2/src/boltz/data/tokenize/boltz2.py:309-357), so each residue of the input is one token
        return [sum(entity["length"] * len(entity["ids"]) for entity in polymers) + record["tokens_ligand"]]
    if program == "opendde":
        # OpenDDE gives a ligand a sequence of gaps
        # (benchmarks-models/opendde/opendde/data/inference/json_parser.py:632,669), so its entity enters the table
        # of sequences (benchmarks-models/opendde/opendde/data/inference/json_to_feature.py:66-80) that types each
        # residue by its CCD component (benchmarks-models/opendde/opendde/data/core/parser.py:1264-1272). A ligand
        # of a standard residue, such as a free methionine, then becomes one protein token
        # (benchmarks-models/opendde/opendde/data/tokenizer.py:225-236).
        for entity in record["entities"]:
            if entity["kind"] != "ligand" or entity["ccd"] is None:
                continue
            if entity["ccd"] in AMINO_ACID_ATOMS:
                tokens -= (AMINO_ACID_ATOMS[entity["ccd"]] - 1) * len(entity["ids"])
            elif entity["ccd"] in OTHER_STANDARD_RESIDUES:
                raise ValueError(f"{record['target']} opendde: no token rule for the ligand {entity['ccd']}")
    # A modified residue may count one token fewer than the targets CSV gives it, as AF3 drops a leaving atom of a
    # bonded residue (benchmarks/targets/select_targets.py:35-37). OpenDDE drops the leaving atoms of each bond
    # between residues (benchmarks-models/opendde/opendde/data/inference/json_parser.py:172-228,296-301).
    modified = sum(len(entity["modifications"]) * len(entity["ids"]) for entity in polymers)
    return list(range(tokens - modified, tokens + 1))


def pairs(record):
    """Whether the record holds two protein sequences or more, so that OpenDDE pairs its chains."""
    return len({entity["sequence_sha256"] for entity in record["entities"] if entity["kind"] == "protein"}) > 1


def expected_depth(program, entity, paired=False):
    """The alignment rows that ``program`` keeps for each chain of a protein entity of a converted record.
    ``paired`` is ``pairs(record)``."""
    rule = DEPTH[program]
    rows = entity[rule["field"]] - (1 if paired and rule.get("pairing_drops_query") else 0)
    return min(rows, rule["cap"]) + rule["extra"]


def rows_per_chain(real, asym_id, token_mask):
    """``{asym id: rows}``: the alignment rows that hold a residue on at least one real token of each chain.

    ``real`` is a boolean ``[rows, tokens]`` array that is true where a row holds a residue, not a gap or padding.
    A row of gaps that the featuriser adds to pad a shallow chain counts for no chain, and a block-diagonal or a
    side-by-side stack of the chains' rows gives each chain its own rows.
    """
    import numpy as np

    real, asym_id = np.asarray(real, dtype=bool), np.asarray(asym_id)
    mask = np.asarray(token_mask, dtype=bool)
    return {int(chain): int(real[:, mask & (asym_id == chain)].any(axis=1).sum())
            for chain in np.unique(asym_id[mask])}


def check_target_batch(program, record, tokens, chains, protein_depths):
    """Refuse a batch whose tokens, chains or protein alignment rows differ from the converted record.

    ``protein_depths`` holds the rows of each protein chain of the batch (``rows_per_chain`` on the chains with
    protein tokens). The program may number its chains in another order, so the rows compare as sorted lists, and
    the summary keeps both lists for the batch's record.
    """
    expected = sorted(expected_depth(program, entity, pairs(record)) for entity in record["entities"]
                      if entity["kind"] == "protein" for _ in entity["ids"])
    found = sorted(int(rows) for rows in protein_depths)
    problems = []
    allowed = expected_tokens(program, record)
    if tokens not in allowed:
        rule = str(allowed[0]) if len(allowed) == 1 else f"{allowed[0]} to {allowed[-1]}"
        problems.append(f"{tokens} tokens, the {program} rule gives {rule} from the input "
                        f"(the targets CSV lists {record['tokens']})")
    if chains != record["chains"]:
        problems.append(f"{chains} chains, the input holds {record['chains']}")
    if found != expected:
        problems.append(f"protein alignment rows {found}, the {program} rule gives {expected} from the input")
    if problems:
        raise ValueError(f"{record['target']} {program}: the batch differs from its input (stop rule 7): "
                         + "; ".join(problems))
    return {"tokens": tokens, "expected_tokens": allowed, "chains": chains, "protein_alignment_rows": found,
            "depth_rule": DEPTH[program]}
