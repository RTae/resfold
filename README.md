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
| `benchmarks/` | Multi-length `resfold e2e` driver, cluster card guards, accuracy scorers, offload copy bench, and figure scripts |
| `tools/` | `parity/` writers (`af3`, `boltz2`, `openfold3`), `port_accuracy/`, and native helpers |
| `tests/` | `tests/core/` mirroring `src/`, `tests/ports/models/openfold3/`, and `tests/accuracy/` |
| `autoresearch/` | Local scratchpads and raw JSON outputs carried forward from `split-mantissa` gates |

## Install

```bash
uv sync --locked --extra dev --extra cuda --extra official   # omit --extra cuda on macOS
uv run resfold doctor
```

## How to run

Run a local CPU smoke verification with synthetic inputs, or see [benchmarks/README.md](benchmarks/README.md#how-to-run) for cluster multi-length verification on real batches:

```bash
uv run resfold e2e --model af3 --synthetic --tokens 16,24 --arms control_bf16,resfold_mxfp8_res,resfold_mxfp8_tiered --band-rows 16 --trimul-band 16 --device cpu --backend torch --out runs/smoke_af3.json
```

## Benchmark

Prepare real benchmark inputs, score predicted structures, run kernel copy timings, and compare outputs by following [benchmarks/README.md](benchmarks/README.md#benchmark).

## Test

```bash
uv run pytest
uv run pytest tests/ports/models/openfold3/ tests/accuracy/
uv run ruff check src/ tests/core/ tests/ports/
```
