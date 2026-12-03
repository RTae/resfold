# ResFold

Physics- and geometry-guided 2D pair memory, CPU-GPU split-precision residual quantization, and native kernels for the AlphaFold 3 family (`af3`, `boltz2`, `openfold3`). Branched from the frozen `streamfold` baseline at `/Users/rtae/workspace/thu/lab/streamfold`.

See [benchmarks/README.md](benchmarks/README.md) for measurement workflows and [benchmarks/cluster/README.md](benchmarks/cluster/README.md) for cluster hardware and paths. Cite the [AF3 paper](https://doi.org/10.1038/s41586-024-07487-w) when publishing work that uses AF3 weights or outputs; `boltz2` (MIT) and `openfold3` (Apache 2.0) provide open-weight targets.

## Repository layout

| path | holds |
| --- | --- |
| `src/kernels/` | Note 17 Hopper SM90 CUTLASS CuTe FP16-accumulator triangle attention champion (`triattn_cute.py`), residual-pair and packed-bias Triton kernels with `cute` dispatch hooks, FlashAttention, TriMul, and PyTorch references |
| `src/ops/` | Model-independent banded operations taking typed weights |
| `src/runtime/` | `ResFoldConfig`, `BandStream`, `ResidualPairStream`, `PackedLogitSession`, CUDA graphs, and isolated `src/runtime/legacy/` offload planners |
| `src/stacks/` | Shared Pairformer and MSA trunk blocks composed from `ops/` and `runtime/` |
| `src/models/` | Config, weight binding, and `resfold_fold` entrypoints for `af3`, `boltz2`, and `openfold3` |
| `benchmarks/` | Single-input runner (`resfold run`), multi-length verifier (`resfold e2e`), ceiling/speed/accuracy benchmark (`resfold bench`), cluster scripts, and visualizer (`resfold viz`) |
| `docs/` | End-user guides including [docs/run_and_viz.md](docs/run_and_viz.md) |
| `tools/` | `parity/` writers (`af3`, `boltz2`, `openfold3`), `port_accuracy/`, and native helpers |
| `tests/` | `tests/core/` mirroring `src/`, `tests/ports/models/openfold3/`, and `tests/accuracy/` |
| `autoresearch/` | Local scratchpads and raw JSON outputs carried forward from `split-mantissa` gates |

## Install

```bash
uv sync --locked --extra dev --extra cuda --extra official   # omit --extra cuda on macOS
uv run resfold doctor
```

## How to run

Follow [docs/run_and_viz.md](docs/run_and_viz.md) for folding real inputs (FASTA, inline sequence, AF3 JSON, PDB ID, or prepared folder) across `af3`, `boltz2`, and `openfold3`, and generating plots plus interactive 3D HTML views.

### Preprocess data

Prepare shared real-protein batches (FASTA/JSON/PDB assemblies with optional ColabFold MSAs) on CPU before folding with `resfold run --prep-only`, then fold the prepared directory directly:

```bash
uv run resfold run --input target.fasta --msa-mode colabfold --model af3 --prep-only --out runs/target_prep
```

### Run

Fold a prepared real input (or synthetic CPU check) and generate `top_model.cif`, `viz/fig-fold-overview.{png,pdf}`, and `viz/structure_3d.html`:

```bash
MPLCONFIGDIR=/tmp/mpl-cache uv run resfold run --synthetic --tokens 32 --model af3 --arm resfold_mxfp8_tiered --band-rows 16 --trimul-band 16 --recycles 0 --steps 2 --samples 1 --device cpu --backend torch --viz --out runs/smoke_run
uv run resfold viz --run-dir runs/smoke_run
```

## Benchmark

Run multi-length E2E verification (`resfold e2e`), benchmark sweeps (`resfold bench`), structure scoring, and `figures4papers` plotting by following [benchmarks/README.md](benchmarks/README.md#benchmark):

```bash
uv run resfold e2e --model af3 --synthetic --tokens 16,24 --arms control_bf16,resfold_mxfp8_res,resfold_mxfp8_tiered --band-rows 16 --trimul-band 16 --device cpu --backend torch --out runs/smoke_af3.json
```

## Test

```bash
uv run pytest
uv run pytest tests/ports/models/openfold3/ tests/accuracy/
uv run ruff check src/ tests/core/ tests/ports/
```
