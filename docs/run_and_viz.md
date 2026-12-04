# Running ResFold and Visualizing Structures

This guide covers folding single real inputs (`resfold run`) across `af3`, `boltz2`, and `openfold3`, and inspecting predicted structures (`resfold viz`).

## Install

Install ResFold and check your local hardware and Python environment:

```bash
uv sync --locked --extra dev --extra cuda --extra official   # omit --extra cuda on macOS
uv run resfold doctor
```

For real inference, export your checkpoint paths (on `fuse`, [../benchmarks/cluster/gpu_env.sh](../benchmarks/cluster/gpu_env.sh) sets these automatically inside Slurm jobs):

```bash
export STREAMFOLD_AF3_WEIGHTS=/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst
export STREAMFOLD_BOLTZ2_WEIGHTS=/mnt/fuse4_data/tae/weights/bench_v2/boltz2/boltz2_conf.state_dict.pt
export STREAMFOLD_OF3_WEIGHTS=/mnt/fuse4_data/tae/weights/bench_v2/openfold3/of3-p2-155k.pt
```

## Quick offline CPU test

Run a fast end-to-end synthetic check plus visualization on CPU (`backend=torch`) without checkpoints:

```bash
MPLCONFIGDIR=/tmp/mpl-cache uv run resfold run --synthetic --tokens 32 --model af3 --arm resfold_mxfp8_head_mixed --recycles 0 --steps 2 --samples 1 --band-rows 16 --trimul-band 16 --device cpu --backend torch --viz --out /tmp/resfold_smoke_run
```

## Folding real inputs (`resfold run`)

`resfold run` reads [../benchmarks/run/resfold_run.py](../benchmarks/run/resfold_run.py) and auto-detects the input format:

- **FASTA file (single chain or multimer):**
  ```bash
  uv run resfold run --input target.fasta --msa-mode colabfold --model af3 --viz --out runs/target_af3
  ```
- **Inline sequence (`:` separates multimer chains):**
  ```bash
  uv run resfold run --sequence MKTLLVLLA:ACDEFGHIK --name heterodimer --msa-mode query-only --model af3 --viz --out runs/heterodimer
  ```
- **AF3 v4 JSON (`fold_input.json`) or protein-only RCSB PDB assembly ID:**
  ```bash
  uv run resfold run --input fold_input.json --model boltz2 --viz --out runs/boltz2_fold
  uv run resfold run --pdb-id 30GD --msa-mode colabfold --model af3 --viz --out runs/30gd
  ```
- **Pre-featurized batch or prepared folder (`--reference` enables reference alignment in plots):**
  ```bash
  uv run resfold run --input /home/tae/protein-sequence-input-data/2k_30gd --model af3 --arm resfold_mxfp8_head_mixed --viz --out runs/2k_30gd
  ```

Options and input rules:
- `--msa-mode query-only` (offline fast query sequence only) vs. `--msa-mode colabfold` (fetches unpaired + paired MSAs using `benchmarks/inputs/colabfold_msa.py`). On Slurm, prefer `--prep-only` in a CPU job first so GPUs stay free during ColabFold queries, then fold with `--input runs/target_prep`.
- `--pdb-id` fetches biological assembly 1 for protein-only standard-residue RCSB entries.
- When starting from raw FASTA/sequence/JSON, `boltz2` and `openfold3` currently support polymer chains with inline MSAs (no standalone ligands or external `*MsaPath`), and build one shared featurized `batch.npz` reused across `--seeds` (`af3` featurizes each seed).
- `--featurizer-python PATH` overrides the Python executable used for model-specific input featurization (`AF3_PY`, `B2_PY`, `OF3_PY`).
- `--prep-only` stops after building `fold_input.json` and feature batches inside `prep/` without loading model weights.

## Cluster Slurm submission

Submit single-target GPU folds on `fuse3` (RTX PRO 6000) via [../benchmarks/cluster/resfold_run_job.sh](../benchmarks/cluster/resfold_run_job.sh) after owner approval (pass `--open-mode=append` so `pro6000-one` requeue logs stay intact, and set comma-separated `RUN_SEEDS` before `sbatch`):

```bash
ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
  'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:2 --cpus-per-task=16 --mem=180G -t 02:00:00 -J resfold-run -o /mnt/fuse4_data/tae/measure/logs/resfold-run-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000,RUN_INPUT=/home/tae/protein-sequence-input-data/2k_30gd,RUN_MODEL=af3,RUN_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/resfold-run-2k_30gd /home/tae/resfold/benchmarks/cluster/resfold_run_job.sh'
```

## Visualizing results (`resfold viz`)

Run standalone visualization on any `resfold run` folder or any predicted `.cif` file via [../benchmarks/figures/viz_folding_result.py](../benchmarks/figures/viz_folding_result.py):

```bash
MPLCONFIGDIR=/tmp/mpl-cache uv run resfold viz --run-dir runs/2k_30gd
MPLCONFIGDIR=/tmp/mpl-cache uv run resfold viz --cif runs/2k_30gd/top_model.cif --reference ref/30gd-assembly1.cif --out-dir runs/2k_30gd/viz
```

Generated artifacts in `OUT_DIR/`:
- `top_model.cif`: highest-ranked predicted heavy-atom structure with pLDDT stored in `B_iso_or_equiv` (`0` to `100`; `boltz2` broadcasts token-level pLDDT to each token's atoms).
- `run_summary.json` and `viz_data.npz`: telemetry (`tokens` real token count and `ranking_metric`), scalar pTM/ipTM/pLDDT confidence, downsampled PAE/distance matrices, and per-residue C-alpha coordinates.
- `viz/fig-fold-overview.png` (300 dpi, with title/telemetry header) and header-free `viz/fig-fold-overview.pdf`: 4-panel overview showing PCA 3D backbone colored by pLDDT, reference superposition (or orthogonal chain/spectrum view), per-residue pLDDT profile, and PAE (or C-alpha distance) heatmap.
- `viz/structure_3d.html`: interactive 3D browser viewer with `Color: pLDDT`, `Chain`, and `Spectrum` controls, `Cartoon` / `Stick` modes online via 3Dmol.js, and a built-in zero-dependency 3D canvas viewer offline.
- External desktop viewers: open `top_model.cif` directly in ChimeraX (`color bfactor palette alphafold`) or PyMOL (`spectrum b, rainbow_rev, minimum=50, maximum=100`).
