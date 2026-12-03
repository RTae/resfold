# Kernel and offload copy benchmarks

Measure host-device pair-grid band transfers inside approved Slurm GPU jobs. Do not treat microbenchmarks alone as whole-model speedups.

## Install

Build the environment as described in [../../README.md](../../README.md#install). Inside a Slurm job on `fuse`, source [../cluster/gpu_env.sh](../cluster/gpu_env.sh) so `TRITON_CACHE_DIR` points off `/home` and the card guard enforces the requested PCI bus.

## Benchmark

Run every CUDA transfer benchmark inside an approved Slurm job on the matching card role (`fuse1` `h100` Gen5 for HBM and PCIe timing).

### Host-device band copy timing

[offload_copy_bench.py](offload_copy_bench.py) times pageable vs pinned whole-grid and row/column band transfers (alone and overlapped with spin kernels) using shared CUDA events from [cuda_timing.py](cuda_timing.py):

```bash
uv run python benchmarks/kernels/offload_copy_bench.py --tokens 2048 4096 --rounds 5 --out runs/offload_copy.csv
```

Note 17's kept Hopper SM90 CUTLASS CuTe FP16-accumulator triangle-attention champion lives in `src/kernels/triattn_cute.py`.

## Test

Run kernel accuracy, SM90 CuTe contract, and offload tests locally or inside a GPU Slurm job:

```bash
uv run pytest tests/core/kernels/
```
