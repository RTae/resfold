# ResFold

Physics- and geometry-guided 2D pair memory, two-stage GPU–CPU residual quantization, and native Triton kernels for the AlphaFold 3 family (`af3`, `boltz2`, `openfold3`). Branched cleanly from the frozen `streamfold` baseline at `/Users/rtae/workspace/thu/lab/streamfold`.

See [benchmarks/README.md](benchmarks/README.md) for measurement rules and [benchmarks/cluster/README.md](benchmarks/cluster/README.md) for cluster hardware and paths. Cite the [AF3 paper](https://doi.org/10.1038/s41586-024-07487-w) when publishing work that uses AF3 weights or outputs; `boltz2` (MIT) and `openfold3` (Apache 2.0) provide open-weight targets.

## Repository layout

| path | holds |
| --- | --- |
| `src/kernels/` | Triton kernels (residual-quantization attention, `u2_max`, Triton `FlashAttention`, `TriMul`), Hopper SM90 CuTe kernels, and PyTorch references |
| `src/ops/` | Model-independent banded operations taking typed weights |
| `src/runtime/` | Execution policy, pinned host-memory grids/streams, packed diffusion logits, and CUDA graphs |
| `src/stacks/` | Shared Pairformer and MSA trunk blocks composed from `ops/` and `runtime/` |
| `src/models/` | Config, weight binding, and wiring for `af3`, `boltz2`, and `openfold3` |
| `benchmarks/` | Cluster card guards, accuracy/scaling probes, kernel benches, and figure scripts |
| `tools/` | `parity/` writers (`af3`, `boltz2`, `openfold3`), `port_accuracy/`, and native helpers |
| `tests/` | `tests/core/` mirroring `src/`, `tests/ports/models/openfold3/`, and `tests/accuracy/` |
| `autoresearch/` | Local scratchpads and raw JSON outputs carried forward from `split-mantissa` gates |

## Install

```bash
uv sync --locked --extra dev --extra cuda --extra official   # omit --extra cuda on macOS
uv run resfold doctor
```

## Test and lint

```bash
uv run pytest
uv run pytest tests/ports/models/openfold3/ tests/accuracy/
uv run ruff check src/ tests/core/ tests/ports/
```
