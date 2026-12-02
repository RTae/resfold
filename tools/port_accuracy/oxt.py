"""Rebuild the off-bond OXT atoms of the OpenDDE port's samples, as native OpenDDE does before it writes a file.

Native OpenDDE moves each chemically invalid OXT atom of a free protein C terminus onto the reference conformer's
geometry before it writes a sample (``benchmarks-models/opendde/opendde/data/utils.py:528-530``). The port's driver
saves the raw positions of the diffusion samples, so the port writer (``tools/port_accuracy/write_samples.py``) runs
the same repair on them before it writes. Ports, at OpenDDE 1.2.0 (9d0d9c97, Apache-2.0),
``benchmarks-models/opendde/opendde/data/utils.py``: the limits of :28-34, ``_local_coordinate_frame`` (:357-378) and
``_repair_terminal_oxt_coordinates`` (:381-501), over numpy arrays instead of a biotite ``AtomArray``.

Native reads its atom array. This port reads the same values from the batch that both programs folded:

- the chain of an atom is the ``asym_id`` of its token, one per ``label_asym_id`` as native groups (:388-392);
- the residue of an atom is the ``residue_index`` of its token, the ``res_id`` of the token's centre atom
  (``benchmarks-models/opendde/opendde/data/core/featurizer.py:317-319``), and a token lies in one residue;
- the protein atoms are ``is_protein``, the most frequent ``mol_type`` of the chain
  (``benchmarks-models/opendde/opendde/data/core/parser.py:1278-1310``). Native's ``mol_type`` is the CCD type of each
  residue (``parser.py:1262-1274``), so the two differ only at a residue of another type inside a protein chain;
- ``ref_pos`` is the reference conformer of each residue, centred and perhaps rotated as one rigid body
  (``featurizer.py:366-373``). The repair reads it only through a frame of the same residue, so a rigid motion of the
  residue leaves the rebuilt position unchanged;
- the bonds are ``bond_mask``, the bonds between a ligand and a polymer (``featurizer.py:857-866``). Native tests all
  bonds of its atom array, but only a bond that leaves the terminal residue from C, O or OXT stops the repair (:412-425).
  The terminal residue has no peptide bond to a next residue, and an input without covalent bonds holds no other
  such bond than a ligand's.
"""

import numpy as np

# benchmarks-models/opendde/opendde/data/utils.py:28-34
MIN_C_OXT, MAX_C_OXT = 1.0, 1.7
MIN_C_CA, MAX_C_CA = 1.3, 1.7
MIN_C_O, MAX_C_O = 1.0, 1.5
MIN_O_OXT = 1.8
# The batch keys of the repair's inputs, each per atom but asym_id and residue_index, which are per token
BATCH_KEYS = ("feat/atom_to_token_idx", "feat/asym_id", "feat/residue_index", "feat/is_protein", "feat/ref_pos",
              "feat/ref_mask", "feat/bond_mask")


def local_frame(carbon, alpha_carbon, oxygen):
    """An orthonormal frame of one carbonyl group, or None (``utils.py:357-378``)."""
    ca_axis = alpha_carbon - carbon
    ca_norm = np.linalg.norm(ca_axis)
    if not np.isfinite(ca_norm) or ca_norm < 1e-6:
        return None
    ca_axis = ca_axis / ca_norm
    oxygen_axis = oxygen - carbon
    oxygen_axis -= np.dot(oxygen_axis, ca_axis) * ca_axis
    oxygen_norm = np.linalg.norm(oxygen_axis)
    if not np.isfinite(oxygen_norm) or oxygen_norm < 1e-6:
        return None
    oxygen_axis = oxygen_axis / oxygen_norm
    return np.column_stack((ca_axis, oxygen_axis, np.cross(ca_axis, oxygen_axis)))


def inputs_of(batch, names):
    """The repair's inputs from an OpenDDE batch file and the batch's atom names (``write_samples.batch_atoms``).
    A batch without one of :data:`BATCH_KEYS` refuses, so that a missing input never skips the repair."""
    with np.load(batch) as data:
        missing = [key for key in BATCH_KEYS if key not in data.files]
        if missing:
            raise ValueError(f"{batch} holds no {', '.join(missing)}, which the OXT repair reads")
        token = np.asarray(data["feat/atom_to_token_idx"]).reshape(-1)
        bonds = np.argwhere(np.asarray(data["feat/bond_mask"]).reshape(len(token), len(token)) != 0)
        return {"names": np.asarray(names), "chain": np.asarray(data["feat/asym_id"]).reshape(-1)[token],
                "residue": np.asarray(data["feat/residue_index"]).reshape(-1)[token],
                "protein": np.asarray(data["feat/is_protein"]).reshape(-1).astype(bool),
                "ref_pos": np.asarray(data["feat/ref_pos"], dtype=np.float32).reshape(-1, 3),
                "ref_mask": np.asarray(data["feat/ref_mask"]).reshape(-1).astype(bool), "bonds": bonds}


def repair(xyz, names, chain, residue, protein, ref_pos, ref_mask, bonds):
    """Rebuild in ``xyz`` [atoms, 3] the OXT of each protein chain's last residue whose position native rejects, and
    return the count rebuilt (``utils.py:381-501``). Only those OXT rows change. Native computes in float32, the dtype
    of its predicted coordinates, so the tests run in float32 here too."""
    pred_all = np.asarray(xyz, dtype=np.float32)
    repaired = 0
    for chain_id in np.unique(chain[protein]):
        chain_mask = (chain == chain_id) & protein
        terminal_mask = chain_mask & (residue == np.max(residue[chain_mask]))
        matches = {name: np.flatnonzero(terminal_mask & (names == name)) for name in ("CA", "C", "O", "OXT")}
        if any(len(found) != 1 for found in matches.values()):
            continue
        index = {name: found[0] for name, found in matches.items()}
        ends = (index["C"], index["O"], index["OXT"])
        partners = bonds[np.isin(bonds, ends).any(axis=1)].reshape(-1)
        if np.any(~terminal_mask[partners]):   # a bond that leaves the residue from C, O or OXT
            continue
        rows = np.array([index["C"], index["CA"], index["O"], index["OXT"]])
        if not np.all(ref_mask[rows]):
            continue
        pred, ref = pred_all[rows], ref_pos[rows]
        if not np.all(np.isfinite(ref)) or not np.all(np.isfinite(pred[:3])):
            continue
        c_oxt, o_oxt = np.linalg.norm(pred[3] - pred[0]), np.linalg.norm(pred[3] - pred[2])
        if np.isfinite(c_oxt) and MIN_C_OXT <= c_oxt <= MAX_C_OXT and np.isfinite(o_oxt) and o_oxt >= MIN_O_OXT:
            continue   # a valid OXT stays
        c_ca, c_o = np.linalg.norm(pred[1] - pred[0]), np.linalg.norm(pred[2] - pred[0])
        if not (MIN_C_CA <= c_ca <= MAX_C_CA and MIN_C_O <= c_o <= MAX_C_O):
            continue   # native skips a residue whose C-CA or C-O is invalid, and moves no other atom
        pred_frame, ref_frame = local_frame(*pred[:3]), local_frame(*ref[:3])
        if pred_frame is None or ref_frame is None:
            continue
        ref_c_oxt = ref[3] - ref[0]
        ref_c_oxt_distance, ref_o_oxt_distance = np.linalg.norm(ref_c_oxt), np.linalg.norm(ref[3] - ref[2])
        if not (MIN_C_OXT <= ref_c_oxt_distance <= MAX_C_OXT and ref_o_oxt_distance >= MIN_O_OXT):
            continue
        xyz[index["OXT"]] = pred[0] + (pred_frame @ ref_frame.T) @ ref_c_oxt
        repaired += 1
    return repaired
