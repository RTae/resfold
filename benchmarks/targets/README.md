# Target selection and MSAs

`select_targets.py` selects experimental structures and writes AF3 fold inputs.
`colabfold_msa.py` adds shared ColabFold MMseqs2 alignments so compared programs consume identical MSA files.
The selection rules and chain/MSA conventions stay beside their implementations.

## Install

Use Python 3.11 or later. Selection also needs NumPy; the MSA client uses only the standard library.
Both tools run on CPUs and contact public services. On a cluster, use an approved CPU job, not the login node.
Run the following commands from the repository root.

## How to run

### Preprocess data

1. Select targets from RCSB, keeping cached responses and downloaded assembly-1 structures:

   ```bash
   uv run python benchmarks/targets/select_targets.py run --out run/targets --cache-dir run/targets/cache
   ```

   The output includes `candidates.csv`, `targets_v2.csv`, `draw_log.csv`, `novelty.csv`, `screened.csv`,
   `fold_inputs/`, `structures/`, `chain_maps.json`, `selection_log.json` and `sources/`.
   `--only 7TSF 8AQL 8WET` screens only those entries; it does not bypass selection rules or guarantee a pick.
   `--per-category` and `--n-large` change the requested draw. Preserve their values when reproducing a set.

2. Reproduce a draw from frozen candidates and compare it with its saved target list:

   ```bash
   uv run python benchmarks/targets/select_targets.py draw --candidates run/targets/candidates.csv \
     --check run/targets/targets_v2.csv
   ```

   A later online selection may differ because RCSB changes. The frozen candidates retain novelty decisions
   needed for the seeded offline draw. Do not replace frozen files with a new query during an accuracy comparison.

3. Inspect the MSA request plan without submitting requests:

   ```bash
   python3 benchmarks/targets/colabfold_msa.py run/targets/fold_inputs --out-dir run/msa \
     --cache-dir run/msa-cache --dry-run
   ```

### Run

Remove `--dry-run` from the MSA command to fetch alignments. Inputs may be individual AF3 JSON files or folders
of `*.json` files, scanned non-recursively. Supply an optional `--contact` for the server's User-Agent.

The default searches UniRef30 plus environmental databases and greedily pairs distinct protein sequences.
Templates stay empty. RNA receives a query-only alignment; DNA and ligands are preserved.
Existing MSA/template fields are replaced and listed in metadata. Use the same output JSON for all compared programs.

Outputs are the updated fold JSON, chain alignments in `msas/`, per-target `.msa.json` metadata and `manifest.csv`
with hashes. The cache retains submitted tickets, response archives and `requests.jsonl`.
Rerun the same command after interruption: unchanged completed targets and cached searches are reused.
The client serializes requests and honors service backoff. Exit 1 means at least one target failed; other outputs remain.

## Test

The two `--help` commands need no network or input data. `draw --check` needs the real frozen files named above.
Before folding, use [input preparation](../README.md#set-up-once) to stage and featurize an MSA-bearing JSON
with official AF3 on the CPU. Preserve the pinned chemical component file and share the prepared batch.
