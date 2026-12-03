# Benchmark inputs

Prepare target tables, sequences, MSAs, cropped fold inputs, featurized batches, and post-processed mmCIF structures on the CPU. Run commands from the repository root, and run all cluster featurization and preparation inside approved Slurm CPU jobs.

## Install

Build the ResFold environment as described in [../../README.md](../../README.md#install).

For AlphaFold 3 featurization (`prep_target.py`) and structure writing (`write_mmcif.py`), build the official AlphaFold 3 virtual environment under `benchmarks-models/alphafold3/.venv` or pass `--af3-repo DIR` to a pinned checkout. For OpenFold3 and Boltz-2 batch preparation via `prepare_inputs.sh`, defaults target `fuse` paths under `/mnt/fuse4_data/tae`, and can be overridden with `OF3_PY`, `OF3_WEIGHTS_DIR`, `B2_PY`, and `B2_WEIGHTS_DIR`.

## How to run

### Fetch a single mega-assembly and prepare multi-model length crops

Fetch a clean protein-only experimental assembly from RCSB, attach ColabFold MSAs, crop exact token lengths, and build AF3, OpenFold3, and Boltz-2 batches into one organized root with [prepare_inputs.sh](prepare_inputs.sh):

```bash
bash benchmarks/inputs/prepare_inputs.sh --pdb-id 8TU1 --crops 2048,4096,8192,12288,16384,20480,24576,28672,32768 --models af3,openfold3,boltz2 --layout flat --out OUT_DIR --dry-run
```

On `fuse`, submit [../cluster/prep_real_inputs_job.sh](../cluster/prep_real_inputs_job.sh) after owner approval to populate `/home/tae/protein-sequence-input-data` on a CPU allocation without touching any GPU.

### Select stratified PDB targets and query MSAs

Select experimental targets across protein-complex, protein-ligand, and protein-nucleic-acid strata, then attach ColabFold MSAs to AlphaFold 3 JSON inputs:

```bash
uv run python benchmarks/inputs/select_targets.py run --out OUT_DIR
uv run python benchmarks/inputs/select_targets.py draw --candidates OUT_DIR/candidates.csv
uv run python benchmarks/inputs/colabfold_msa.py --out-dir OUT_MSA FOLD_INPUTS_DIR
```

Both scripts support `--dry-run` or `--only PDB_ID` for small checks before bulk queries.

### Stage, crop, featurize, and export directly

Use the underlying tools directly for custom token lengths or mmCIF output post-processing:

```bash
uv run python benchmarks/inputs/fetch_pdb_assembly.py --pdb-id 8TU1 --out SOURCE_DIR
uv run python benchmarks/inputs/crop_input.py crop --fold-input FOLD_INPUT.json --tokens 2048 --out CROP_2048.json
uv run python benchmarks/inputs/prep_target.py stage --fold-input FOLD_INPUT.json --out STAGED.json
uv run python benchmarks/inputs/prep_target.py featurise --fold-input STAGED.json --out-dir FEAT_DIR
uv run python benchmarks/inputs/prep_target.py describe --batch FEAT_DIR/BATCH.pkl.zst
uv run python benchmarks/inputs/crop_input.py manifest --folder CASE_DIR --fold-input STAGED.json --af3-describe DESCRIBE.json
uv run python benchmarks/inputs/write_mmcif.py --fold-input STAGED.json --features FEAT_DIR --results NPZ_DIR --output-dir MMCIF_OUT
```

Use `prep_target.py pad` and `prep_target.py check` to zero-pad an existing featurized batch to a larger bucket while preserving exact shapes on the original token prefix.

## Scripts

| File | Role |
| --- | --- |
| [fetch_pdb_assembly.py](fetch_pdb_assembly.py) | Fetch a protein-only PDB biological assembly 1 into an AF3 fold input |
| [select_targets.py](select_targets.py) | Query RCSB PDB, screen assemblies, and draw stratified benchmark targets |
| [colabfold_msa.py](colabfold_msa.py) | Populate AlphaFold 3 JSON inputs with ColabFold MMseqs2 alignments |
| [prepare_inputs.sh](prepare_inputs.sh) | End-to-end CPU wrapper for cropping and featurizing AF3, OpenFold3, and Boltz-2 |
| [crop_input.py](crop_input.py) | Cut protein-only fold inputs to exact token counts and write manifests |
| [prep_target.py](prep_target.py) | Stage, featurize, pad, inspect, and check AlphaFold 3 CPU feature batches |
| [write_mmcif.py](write_mmcif.py) | Convert raw coordinate outputs into post-processed mmCIF structures |

## Test

Run syntax checks and input-preparation unit tests locally from the repository root:

```bash
bash -n benchmarks/inputs/prepare_inputs.sh benchmarks/cluster/prep_real_inputs_job.sh
uv run pytest tests/accuracy/test_input_prep.py tests/core/models/af3/test_buckets.py tests/accuracy/
```

See [../README.md](../README.md) for top-level benchmark and scoring workflows.
