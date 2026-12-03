"""Native OpenFold3 batches for the parity dumps (upstream OpenFold3, Apache 2.0).

It featurizes each query with the native data pipeline of the selected release, by `run_openfold predict` in this
process (benchmarks-models/openfold3/openfold3/run_openfold.py:99-200 in 0.5.0, benchmarks-models/bioir/3rdparty/openfold-3/openfold3/run_openfold.py:
80-202 in 0.4.3), and saves the batch dict that ``OpenFold3.forward`` receives. Then it stops the run before the
forward. The other groups read these batches (``_common.py`` holds the releases, the paths and the run order)::

    cd <checkout> && OMP_NUM_THREADS=8 nice -n 10 <release env>/bin/python tools/parity/openfold3/batch.py \
        [--release 0.4.3|0.5.0] [case ...]

The data pipeline below behaves the same in both releases: the alignment's name, the padding of a shallow chain and
the unread bonds (benchmarks-models/bioir/3rdparty/openfold-3/openfold3/core/data/io/sequence/msa.py:612-617,
core/data/primitives/featurization/msa.py:256-267 and projects/of3_all_atom/config/inference_query_format.py:120 there
in 0.4.3). The citations below name the 0.5.0 lines.

Cases:

- ``peptide``: 12 residues, under 128 atoms, a synthetic alignment of 8 rows with gaps and deletions.
- ``peptide_deep``: the peptide with 1100 alignment rows, more than the 1024 that the MSA embedder keeps, so the
  embedder draws its row selection with ``randperm``
  (benchmarks-models/openfold3/openfold3/core/model/feature_embedders/input_embedders.py:403-405).
- ``protein``: 40 residues, the same kind of alignment.
- ``complex``: two chains of one protein entity, a second protein entity and ATP. 176 tokens, more than 128 atoms,
  with main and paired alignments. The second entity has fewer main rows, so the pipeline pads its chain with rows
  of gaps up to the deepest chain (benchmarks-models/openfold3/openfold3/core/data/primitives/featurization/msa.py:124-127). The
  pipeline passes no mask for those rows (benchmarks-models/openfold3/openfold3/core/data/primitives/featurization/msa.py:264-268), so
  ``msa_mask`` stays one on every real token. The meta records the masked count. The query format holds
  ``covalent_bonds`` (benchmarks-models/openfold3/openfold3/projects/of3_all_atom/config/inference_query_format.py:147), but no code
  of either release reads it, so no ligand is bonded to a residue.
- ``smoke_n1024``: the input of the native time job, saved for the port's H100 smoke job only.

Biotite reads the approved components.bcif (tools/bioir_reference/adapter.py:289-300). The data loader runs in this
process, so the pin holds. A batch that sets a cyclic chain or pocket sampling is refused, as the port leaves both out.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != Path(__file__).resolve().parent]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.parity.openfold3 import _common  # noqa: E402

GROUP = "batch"
AMINO = "ACDEFGHIKLMNPQRSTVWY"
SMOKE_QUERY = Path("/mnt/fuse4_data/tae/inputs/native/openfold3_inputs_32fd8899/openfold3-p2/n1024/query.json")
SMOKE_SHA256 = "05aab8984295b98864c8307cbedd2ce9fc889b3e2a8aae754b729b53dd82aac2"
PEPTIDE = "GAGSGAGSGAGS"
PROTEIN = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV"
ENTITY_1 = "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTL"
ENTITY_2 = "GSHMLEDPVDAFQLGQKVIAKLRSE"
MAIN_ROWS = 8
PAIRED_ROWS = 4
COMPLEX_MAIN_ROWS = (MAIN_ROWS, 5)     # unequal, so the pipeline pads the second entity's chain with gap rows
DEEP_ROWS = 1100                       # above SAMPLER_ROWS after the pipeline drops repeated rows
# The MSA embedder keeps 1024 rows (benchmarks-models/openfold3/openfold3/projects/of3_all_atom/config/model_config.py:259-261)
SAMPLER_ROWS = 1024


class Captured(BaseException):
    """Stops the predict step after the batch is saved. It is not an Exception, so the predict step's handlers
    (benchmarks-models/openfold3/openfold3/projects/of3_all_atom/runner.py:944-972) let it through."""


def synthetic_a3m(sequence: str, rows: int, seed: int, prefix: str = "hit") -> str:
    """An alignment of ``rows`` rows: the query, then mutated copies with gaps and lowercase insertions.

    Lowercase letters are deletions relative to the query (benchmarks-models/openfold3/openfold3/core/data/io/sequence/msa.py:112-127).
    """
    rng = np.random.default_rng(seed)
    lines = [">query", sequence]
    for row in range(1, rows):
        aligned = []
        for residue in sequence:
            draw = rng.random()
            aligned.append("-" if draw < 0.12 else rng.choice(list(AMINO)) if draw < 0.35 else residue)
            if rng.random() < 0.06:
                aligned.append("".join(rng.choice(list(AMINO.lower()), size=int(rng.integers(1, 4)))))
        lines += [f">{prefix}_{row}", "".join(aligned)]
    return "\n".join(lines) + "\n"


def write_msa(folder: Path, name: str, sequence: str, rows: int, seed: int) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.a3m"       # the basename selects the row limit (benchmarks-models/openfold3/openfold3/core/data/io/sequence/msa.py:278-283)
    path.write_text(synthetic_a3m(sequence, rows, seed, prefix=name))
    return path


def write_query(case: str, folder: Path) -> tuple[Path, list[Path], int | None]:
    """The query JSON of a synthetic case and its alignments, and the MSA rows that must reach the model.

    The pipeline names an entity's alignment by the folder of its .a3m file, and entities with one name share the
    first one's rows (benchmarks-models/openfold3/openfold3/core/data/io/sequence/msa.py:614-622,642-650). So each entity keeps its
    alignments in a folder of its own.
    """
    folder = Path(folder)
    if case in ("peptide", "peptide_deep", "protein"):
        sequence = PROTEIN if case == "protein" else PEPTIDE
        depth = DEEP_ROWS if case == "peptide_deep" else MAIN_ROWS
        main = write_msa(folder / "A", "colabfold_main", sequence, depth, seed=len(sequence))
        chains = [{"molecule_type": "protein", "chain_ids": ["A"], "sequence": sequence,
                   "main_msa_file_paths": [str(main)]}]
        # The pipeline puts the query row on top of the main rows
        # (benchmarks-models/openfold3/openfold3/core/data/pipelines/sample_processing/msa.py:61-80,524-541)
        # The pipeline drops repeated rows, which the 1100 short rows hold, so the deep case has no exact count
        files, rows = [main], None if case == "peptide_deep" else depth + 1
    elif case == "complex":
        files, chains = [], []
        entities = ((["A", "B"], ENTITY_1), (["C"], ENTITY_2))
        for index, ((ids, sequence), depth) in enumerate(zip(entities, COMPLEX_MAIN_ROWS, strict=True)):
            main = write_msa(folder / ids[0], "colabfold_main", sequence, depth, seed=100 + index)
            paired = write_msa(folder / ids[0], "colabfold_paired", sequence, PAIRED_ROWS,
                               seed=200 + index)
            chains.append({"molecule_type": "protein", "chain_ids": ids, "sequence": sequence,
                           "main_msa_file_paths": [str(main)], "paired_msa_file_paths": [str(paired)]})
            files += [main, paired]
        chains.append({"molecule_type": "ligand", "chain_ids": ["D"], "ccd_codes": ["ATP"]})
        # The pipeline merges paired and main rows and drops repeats
        # (benchmarks-models/openfold3/openfold3/core/data/pipelines/sample_processing/msa.py:290-300)
        rows = None
    else:
        raise ValueError(f"No synthetic query named {case}")
    query = folder / "query.json"
    query.write_text(json.dumps({"queries": {case: {"chains": chains}}}, indent=2) + "\n")
    return query, files, rows


def refuse_unsupported(batch: dict[str, Any]) -> None:
    """Refuse a cyclic chain or pocket sampling, which the port leaves out.

    The batch always holds ``cyclic_mask``, and the relative encoding acts on it only when a token is set
    (benchmarks-models/openfold3/openfold3/core/utils/relpos.py:79,125). The sampler reads the pocket features only when
    ``pocket_sampling_enabled`` is set (benchmarks-models/openfold3/openfold3/core/model/structure/pocket_constraints.py:33-35).
    """
    cyclic = batch.get("cyclic_mask")
    pocket = batch.get("pocket_sampling_enabled")
    found = (["cyclic_mask"] if cyclic is not None and bool(cyclic.any()) else []) + (
        ["pocket_sampling_enabled"] if pocket is not None and bool(pocket.flatten()[0]) else [])
    if found:
        raise RuntimeError(f"The batch sets {found}, which the port does not support")


def check_query_rows(case: str, arrays: dict[str, np.ndarray]) -> None:
    """Refuse a batch whose first MSA row differs from the residues of a protein token.

    The first row is each chain's query, so a chain that reads another entity's alignment fails here.
    """
    protein = arrays["is_protein"][0].astype(bool)
    query = arrays["msa_index"][0, 0].astype(np.int64) if "msa_index" in arrays else arrays["msa"][0, 0].argmax(-1)
    wrong = int((query[protein] != arrays["restype"][0].argmax(-1)[protein]).sum())
    if wrong:
        raise RuntimeError(f"{case}: the first MSA row differs from the residues on {wrong} protein tokens, "
                           "so a chain reads another entity's alignment")


def masked_msa_entries(arrays: dict[str, np.ndarray]) -> int:
    """The MSA entries that the mask hides on real tokens."""
    real = arrays["token_mask"].astype(bool)[..., None, :]
    return int(((arrays["msa_mask"] == 0) & real).sum())


def split_batch(batch: dict[str, Any], *, copy: bool = True) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """The tensors of a batch as arrays, and its other top-level fields for the meta."""
    arrays: dict[str, np.ndarray] = {}
    fields: dict[str, Any] = {}
    _common.flatten(batch, "", arrays, fields, copy=copy)
    nested = [key for key in fields if "/" in key]
    if nested:
        raise RuntimeError(f"The batch holds nested fields that are not tensors: {nested}")
    return arrays, fields


def pin_approved_ccd() -> dict[str, Any]:
    """Point Biotite at the approved components.bcif, which both releases read, and return the file it reads."""
    pinned = _common.pin_ccd(_common.CCD)
    if pinned["sha256"] != _common.OPENFOLD3_P2_SHA256["ccd"]:
        raise RuntimeError(f"Biotite reads {pinned}, not the approved components.bcif")
    return pinned


@contextlib.contextmanager
def patch_compact_openfold3():
    """Patch OpenFold3 featurizers to omit all-zero template pair grids, sparse token_bonds, and store uint8 msa_index."""
    import torch
    from openfold3.core.data.framework.single_datasets import inference as of3_inf
    from openfold3.core.data.pipelines.featurization import msa as of3_msa_pipe
    from openfold3.core.data.pipelines.featurization import structure as of3_struct_pipe
    from openfold3.core.data.pipelines.featurization import template as of3_tmpl_pipe
    from openfold3.core.data.primitives.featurization.template import create_template_restype

    orig_tmpl = of3_tmpl_pipe.featurize_template_structures_of3
    orig_struct = of3_struct_pipe.featurize_structure_of3

    def compact_templates(atom_array, template_slice_collection, n_templates, n_tokens, min_bin, max_bin, n_bins):
        if any(template_slice_collection.template_slices.values()):
            return orig_tmpl(atom_array, template_slice_collection, n_templates, n_tokens, min_bin, max_bin, n_bins)
        res_names = np.full((n_templates, n_tokens), "GAP", dtype=np.dtype("U3"))
        mask = torch.zeros((n_templates, n_tokens), dtype=torch.float32)
        return {
            "template_pseudo_beta_mask": mask,
            "template_backbone_frame_mask": mask.clone(),
            "template_restype": create_template_restype(res_names, mask),
            # 1-D so openfold_batch_collator's pad_sequence -> squeeze(-1) yields shape (1,) before unbatch.
            "template_pair_zero": torch.tensor([True], dtype=torch.bool),
        }

    def compact_msa_create_features(self, msa_feature_precursor):
        if self.subsample_with_bands:
            raise NotImplementedError("Subsampling with bands is not implemented yet.")
        msa_idx = np.asarray(msa_feature_precursor.msa_index)
        if msa_idx.size and (int(msa_idx.min()) < 0 or int(msa_idx.max()) >= 256):
            raise ValueError(f"MSA index out of uint8 range: min={msa_idx.min()}, max={msa_idx.max()}")
        deletion_matrix = torch.tensor(msa_feature_precursor.deletion_matrix, dtype=torch.int64)
        return {
            "msa_index": torch.tensor(msa_idx, dtype=torch.uint8),
            "has_deletion": (deletion_matrix != 0).to(torch.float32),
            "deletion_value": torch.atan(deletion_matrix / 3.0)
            * (2.0 / torch.acos(torch.zeros(1, device=deletion_matrix.device)) * 2).to(torch.float32),
            "deletion_mean": torch.tensor(msa_feature_precursor.deletion_mean, dtype=torch.float32),
            "profile": torch.tensor(msa_feature_precursor.msa_profile, dtype=torch.float32),
            "num_paired_seqs": torch.tensor([msa_feature_precursor.n_rows_paired], dtype=torch.int32),
            "msa_mask": torch.tensor(msa_feature_precursor.msa_mask, dtype=torch.float32),
        }

    def compact_structure(atom_array, n_tokens, is_gt, add_perm_features=True):
        feats = orig_struct(atom_array, n_tokens, is_gt, add_perm_features=add_perm_features)
        if "token_bonds" in feats:
            bonds = feats.pop("token_bonds")
            nz = bonds.nonzero(as_tuple=False)
            feats["token_bond_edges"] = nz.to(torch.int32)
            feats["token_bond_values"] = (
                bonds[nz[:, 0], nz[:, 1]].to(torch.float32) if nz.numel() > 0 else torch.zeros((0,), dtype=torch.float32)
            )
        return feats

    with ExitStack() as stack:
        stack.enter_context(patch.object(of3_tmpl_pipe, "featurize_template_structures_of3", compact_templates))
        stack.enter_context(patch.object(of3_inf, "featurize_template_structures_of3", compact_templates))
        stack.enter_context(patch.object(of3_msa_pipe.MsaFeaturizerOF3, "create_features", compact_msa_create_features))
        stack.enter_context(patch.object(of3_struct_pipe, "featurize_structure_of3", compact_structure))
        stack.enter_context(patch.object(of3_inf, "featurize_structure_of3", compact_structure))
        yield


def featurize(query: Path, output: Path, settings: dict[str, Any], *, compact: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the native predict command in this process up to the forward, and return a CPU copy of the batch."""
    import torch
    import yaml

    pinned = pin_approved_ccd()      # before OpenFold3 reads any residue
    from openfold3.projects.of3_all_atom.model import OpenFold3
    from openfold3.projects.of3_all_atom.runner import OpenFold3AllAtom
    from openfold3.run_openfold import cli

    seen: list[dict[str, Any]] = []

    def forward(self: Any, batch: dict) -> Any:
        seen.append(_common.snapshot(batch, {}, copy=False))   # aborts immediately via Captured below
        raise Captured

    def log_exception(self: Any, error: BaseException, query_id: Any) -> None:
        raise RuntimeError(f"The native predict step failed for {query_id}") from error

    output.mkdir(parents=True, exist_ok=True)
    runner_yaml = output / "runner.yml"
    runner_yaml.write_text(yaml.safe_dump(settings, sort_keys=False))
    argv = predict_argv(query, runner_yaml, output / "predict")
    feat_ctx = patch_compact_openfold3() if compact else contextlib.nullcontext()
    with feat_ctx, patch.object(OpenFold3, "forward", forward), \
            patch.object(OpenFold3AllAtom, "_log_predict_exception", log_exception):
        try:
            cli.main(args=argv, prog_name="run_openfold", standalone_mode=False)
        except Captured:
            pass
    if len(seen) != 1:
        raise RuntimeError(f"The native predict command reached the forward {len(seen)} times, not once")
    if _common.ccd_in_use() != pinned:
        raise RuntimeError(f"Biotite read another chemical component file: {_common.ccd_in_use()}")
    precision = torch.get_float32_matmul_precision()     # 0.4.3's command sets "high" for the whole process
    _common.cpu_settings()
    return seen[0], {"argv": argv, "ccd": pinned, "cli_float32_matmul_precision": precision, "compact": compact}


def predict_argv(query: Path, runner_yaml: Path, output: Path) -> list[str]:
    """The predict command line. 0.4.3's command has no --use_tf32, and 0.5.0's turns TF32 on by default
    (benchmarks-models/openfold3/openfold3/run_openfold.py:175-190), so 0.5.0 gets --use_tf32 false."""
    tf32 = ["--use_tf32", "false"] if _common.RELEASE.tf32_option else []
    return ["predict", "--query-json", str(query), "--inference-ckpt-path", str(_common.CHECKPOINT),
            "--runner-yaml", str(runner_yaml), "--use-msa-server", "false", "--use-templates", "false", *tf32,
            "--output-dir", str(output)]


def main(argv: list[str] | None = None) -> int:
    cases = _common.cases_from_argv(
        {"peptide": 0, "peptide_deep": 0, "protein": 0, "complex": 0, "smoke_n1024": 0}, argv)
    # The native command sets no thread count (benchmarks-models/openfold3/openfold3/entry_points/import_utils.py:36-43)
    threads = _common.cpu_settings()
    folders = _common.local_folders(_common.CACHE)
    tools = _common.tools_identity()
    asset = _common.checkpoint_identity()
    source, openfold3 = _common.import_native()
    root = _common.output_root()
    for case in cases:
        settings = _common.runner_settings()
        work = root / GROUP / "inputs" / case
        if case == "smoke_n1024":
            if hashlib.sha256(SMOKE_QUERY.read_bytes()).hexdigest() != SMOKE_SHA256:
                raise RuntimeError(f"{SMOKE_QUERY} differs from the native time job's input")
            query, files, rows = SMOKE_QUERY, [SMOKE_QUERY.parent / "colabfold_main.a3m"], None
        else:
            query, files, rows = write_query(case, work)
        batch, record = featurize(query, Path(folders["TMPDIR"]) / f"parity_batch_{case}", settings)
        refuse_unsupported(batch)
        arrays, fields = split_batch(batch)
        depth = int(arrays["msa_mask"].shape[-2])
        if rows is not None and depth != rows:
            raise RuntimeError(f"{case}: the alignment reached the model with {depth} rows, not {rows}")
        check_query_rows(case, arrays)
        if case == "peptide_deep" and depth <= SAMPLER_ROWS:
            raise RuntimeError(f"{case}: {depth} rows reach the model, so the MSA embedder draws no randperm")
        masked = masked_msa_entries(arrays)
        meta = {"native_release": source["release"], "native_tag": source["tag"], "native_commit": source["commit"],
                "native_version": _common.RELEASE.version, "native_api": _common.api(),
                "openfold3_file": openfold3.__file__, "checkpoint": asset["path"],
                "checkpoint_sha256": asset["sha256"],
                "input_sha256": _common.array_digest({}, (query, *files)),
                "input_files": [str(path) for path in (query, *files)],
                "settings": {"runner": settings, "dtype": "float32", "device": "cpu", "threads": threads},
                "batch_fields": fields, "msa_rows": depth, "msa_masked_real": masked,
                "token_count": int(arrays["token_mask"].sum()), "atom_count": int(arrays["atom_mask"].sum()),
                **record, **tools}
        _common.savez(GROUP, case, arrays, meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
